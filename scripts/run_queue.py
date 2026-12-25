"""Sequential experiment runner with a lock, so two queues can never overlap.

Nested `nohup bash` loops proved unreliable here: killing the python child left
the shell alive and it moved on to the next model, so two trainings ran at once
and exhausted the Windows commit limit. This runner holds a PID lock file, runs
one job at a time as a direct subprocess, and tears the child down cleanly on
interrupt.

    python scripts/run_queue.py --config configs/us8k_gpu.yaml \
        --models cnn hybrid hybrid_noattn --folds 1 --epochs 50
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "results" / ".queue.lock"

# Windows sleep suppression. An overnight queue was killed at 01:45 when the
# laptop suspended mid-epoch, losing the run and every job queued behind it.
# SetThreadExecutionState is a per-process request that lapses automatically
# when this process exits -- it does NOT change the machine's power settings,
# so the user's normal sleep behaviour is untouched once the queue finishes.
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040


def keep_awake(enable: bool) -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if enable else 0)
        ok = ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return bool(ok)
    except Exception as exc:
        print("could not change sleep state: %s" % exc)
        return False


def acquire_lock() -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            old = int(LOCK.read_text().split()[0])
        except (ValueError, IndexError):
            old = -1
        if old > 0 and _alive(old):
            raise SystemExit(
                "another queue is running (pid %d). Stop it first, or delete %s "
                "if you are sure it is dead." % (old, LOCK)
            )
        print("clearing stale lock from pid %s" % old)
    LOCK.write_text("%d %s\n" % (os.getpid(), time.strftime("%Y-%m-%d %H:%M:%S")))


def _alive(pid: int) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid],
                             capture_output=True, text=True, timeout=20).stdout
        return str(pid) in out
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--folds", nargs="*", type=int, default=[None])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="passed to src.train: run every epoch of the schedule")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    acquire_lock()
    if keep_awake(True):
        print("sleep suppressed for the duration of this queue", flush=True)
    else:
        print("WARNING: could not suppress sleep; the machine may suspend mid-run", flush=True)
    jobs = []
    for model in args.models:
        for seed in args.seeds:
            for fold in args.folds:
                cmd = [sys.executable, "-m", "src.train", "--config", args.config,
                       "--model", model, "--seed", str(seed), "--out", args.out]
                if fold is not None:
                    cmd += ["--test-fold", str(fold)]
                if args.epochs:
                    cmd += ["--epochs", str(args.epochs)]
                if args.lr:
                    cmd += ["--lr", str(args.lr)]
                if args.tag_suffix:
                    cmd += ["--tag-suffix", args.tag_suffix]
                if args.no_early_stop:
                    cmd += ["--no-early-stop"]
                jobs.append((model, seed, fold, cmd))

    print("queue: %d job(s)" % len(jobs), flush=True)
    status = []
    child: subprocess.Popen | None = None

    def _terminate(signum, frame):
        if child and child.poll() is None:
            child.terminate()
        LOCK.unlink(missing_ok=True)
        keep_awake(False)
        raise SystemExit("queue interrupted")

    signal.signal(signal.SIGINT, _terminate)
    signal.signal(signal.SIGTERM, _terminate)

    try:
        for i, (model, seed, fold, cmd) in enumerate(jobs, 1):
            tag = "%s seed%d%s" % (model, seed, "" if fold is None else " fold%d" % fold)
            run_dir = Path(args.out) / _run_name(args.config, model + args.tag_suffix, seed, fold)
            if args.skip_existing and (ROOT / run_dir / "metrics.json").exists():
                print("[%d/%d] %s -- already done, skipping" % (i, len(jobs), tag), flush=True)
                status.append((tag, "skipped"))
                continue
            print("[%d/%d] %s -- starting %s" % (i, len(jobs), tag,
                                                 time.strftime("%H:%M:%S")), flush=True)
            t0 = time.time()
            # Keep the child's stderr: a crash inside training used to vanish
            # into DEVNULL, leaving only a bare "exit 1" in the queue log.
            err_path = ROOT / args.out / ("%s.stderr" % run_dir.name)
            err_path.parent.mkdir(parents=True, exist_ok=True)
            with open(err_path, "wb") as errf:
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                                         stderr=errf)
                rc = child.wait()
            if rc == 0 and err_path.stat().st_size == 0:
                err_path.unlink(missing_ok=True)
            mins = (time.time() - t0) / 60
            print("[%d/%d] %s -- exit %d after %.1f min" % (i, len(jobs), tag, rc, mins),
                  flush=True)
            status.append((tag, "ok" if rc == 0 else "FAILED (exit %d)" % rc))
    finally:
        LOCK.unlink(missing_ok=True)
        keep_awake(False)

    print("\nsummary:")
    for tag, st in status:
        print("  %-30s %s" % (tag, st))
    return 0 if all(s in ("ok", "skipped") for _, s in status) else 1


def _run_name(config: str, model: str, seed: int, fold) -> str:
    import yaml
    with open(ROOT / config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tag = cfg.get("tag") or Path(config).stem
    name = "%s_%s_seed%d" % (tag, model, seed)
    if fold is not None:
        name += "_fold%d" % fold
    return name


if __name__ == "__main__":
    sys.exit(main())
