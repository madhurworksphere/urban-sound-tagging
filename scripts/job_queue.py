"""Long-running experiment queue driven by an editable job file.

Each non-blank, non-comment line of the job file is one `run_queue.py` call:

    name | ENV=VALUE,ENV2=VALUE | --config ... --models ... --out ...

The environment field may be empty. The file is re-read before every job, so
jobs can be appended or reordered while the queue runs; a job whose name is
already recorded as done is skipped. A job that fails is retried (run_queue
skips the runs that did finish), and after three failed attempts it is recorded
as failed and the queue moves on rather than stopping.

    python scripts/job_queue.py jobs/revision_queue.txt

Progress goes to stdout with timestamps, including one `JOB_DONE <name>` or
`JOB_FAILED <name>` line per job and a final `QUEUE_EMPTY` line.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTEMPTS = 3


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str) -> None:
    print("[%s] %s" % (stamp(), msg), flush=True)


def keep_awake() -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)


def parse(path: Path):
    jobs = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, env, args = (part.strip() for part in line.split("|", 2))
        envd = dict(kv.split("=", 1) for kv in env.split(",") if kv.strip())
        jobs.append((name, envd, shlex.split(args)))
    return jobs


def main() -> int:
    job_file = ROOT / sys.argv[1]
    state = job_file.with_suffix(".state")
    keep_awake()
    while True:
        finished = set(state.read_text(encoding="utf-8").split()) if state.exists() else set()
        pending = [j for j in parse(job_file) if j[0] not in finished]
        if not pending:
            say("QUEUE_EMPTY")
            return 0
        name, envd, args = pending[0]
        ok = False
        for attempt in range(1, ATTEMPTS + 1):
            say("JOB_START %s (attempt %d)" % (name, attempt))
            env = dict(os.environ, **envd)
            rc = subprocess.run([sys.executable, "scripts/run_queue.py", *args],
                                cwd=ROOT, env=env).returncode
            if rc == 0:
                ok = True
                break
            say("job %s exited %d" % (name, rc))
            time.sleep(60)
        say(("JOB_DONE %s" if ok else "JOB_FAILED %s") % name)
        with open(state, "a", encoding="utf-8") as fh:
            fh.write(name + "\n")


if __name__ == "__main__":
    sys.exit(main())
