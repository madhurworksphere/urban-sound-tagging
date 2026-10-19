"""Live demo for the Review-2 walkthrough.

    python demo/app.py --checkpoint results_5fold/<run>/best.pt
    then open http://127.0.0.1:8000

Deliberately built on the Python standard library plus matplotlib -- no Gradio,
no Streamlit, no CDN. It runs on a lab machine with no internet and cannot break
on demo day because a package updated.

Three panels, because a demo that only prints a label proves nothing:
  1. the log-mel spectrogram the model actually consumes;
  2. per-class scores with the operating threshold drawn on;
  3. the attention-pooling weights over time -- which frames drove the decision.
"""
from __future__ import annotations

import argparse
import base64
import email.parser
import email.policy
import html
import io
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import Classifier, Prediction, find_checkpoint  # noqa: E402

CLASSIFIER: Classifier | None = None


# --------------------------------------------------------------------- figures
def render_figure(pred: Prediction) -> str:
    """Return the three-panel figure as a base64 PNG data URI."""
    has_attn = pred.attention is not None
    fig, axes = plt.subplots(
        3 if has_attn else 2, 1, figsize=(8.2, 7.4 if has_attn else 5.4),
        gridspec_kw={"height_ratios": [3, 3, 1.4] if has_attn else [3, 3]},
        constrained_layout=True,
    )

    # 1. spectrogram
    ax = axes[0]
    im = ax.imshow(pred.spectrogram, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, pred.clip_seconds, 0, pred.spectrogram.shape[0]])
    ax.set_ylabel("Mel band")
    ax.set_xlabel("Time (s)")
    ax.set_title("Log-mel spectrogram (what the model sees)", fontsize=10)
    fig.colorbar(im, ax=ax, label="Normalised dB")

    # 2. class scores
    ax = axes[1]
    ranked = pred.ranked()
    names = [r[0] for r in ranked][::-1]
    vals = [r[1] for r in ranked][::-1]
    fires = [r[2] for r in ranked][::-1]
    colors = ["#c1553b" if f else "#9ab8d4" for f in fires]
    ax.barh(range(len(names)), vals, color=colors)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability" if pred.multi_label else "Softmax probability")
    if pred.multi_label:
        thr = 0.5 if pred.thresholds is None else float(np.mean(pred.thresholds))
        ax.axvline(thr, ls="--", lw=1, color="black")
        ax.text(thr, len(names) - 0.5, " mean threshold", fontsize=7, va="top")
    ax.set_title("Per-class score (red = fires at the operating point)", fontsize=10)

    # 3. attention over time
    if has_attn:
        ax = axes[2]
        t = np.linspace(0, pred.clip_seconds, len(pred.attention))
        ax.fill_between(t, pred.attention, color="#3b6ea5", alpha=0.65)
        ax.set_xlim(0, pred.clip_seconds)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Weight")
        ax.set_title("Attention pooling: which frames drove the decision", fontsize=10)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ----------------------------------------------------------------------- pages
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Urban Sound Tagger - live demo</title>
<style>
 body{{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f7f7f9;color:#1c1c1e}}
 header{{background:#22303f;color:#fff;padding:14px 22px}}
 header h1{{margin:0;font-size:17px;font-weight:600}}
 header p{{margin:3px 0 0;font-size:12px;opacity:.75}}
 main{{max-width:900px;margin:22px auto;padding:0 18px}}
 .card{{background:#fff;border:1px solid #e2e2e7;border-radius:8px;padding:16px 18px;margin-bottom:16px}}
 .verdict{{font-size:19px;font-weight:600;margin:0 0 4px}}
 .muted{{color:#6b6b70;font-size:12px}}
 input[type=file]{{font-size:13px}}
 button{{background:#22303f;color:#fff;border:0;border-radius:5px;padding:8px 16px;font-size:13px;cursor:pointer}}
 button:hover{{background:#33475e}}
 img{{width:100%;border-radius:5px}}
 table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}}
 th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid #ededf0}}
 th{{font-weight:600;color:#4a4a4f}}
 .fires{{color:#c1553b;font-weight:600}}
 .err{{color:#b3261e;white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:12px}}
</style></head><body>
<header>
  <h1>Urban Sound Event Tagger</h1>
  <p>{subtitle}</p>
</header>
<main>
  <div class="card">
    <form method="post" enctype="multipart/form-data" action="/">
      <input type="file" name="audio" accept=".wav,.flac,.ogg,.mp3" required>
      <button type="submit">Classify</button>
      <span class="muted">&nbsp;WAV or FLAC, any length &mdash; centre-cropped to {clip:.0f}s</span>
    </form>
  </div>
  {result}
</main></body></html>"""


def result_card(pred: Prediction, figure: str) -> str:
    rows = "".join(
        '<tr><td class="%s">%s</td><td>%.3f</td><td>%s</td></tr>'
        % ("fires" if f else "", html.escape(c), s, "yes" if f else "")
        for c, s, f in pred.ranked()
    )
    return """
  <div class="card">
    <p class="verdict">{verdict}</p>
    <p class="muted">{file} &mdash; model {model} on {device}</p>
    <img src="{fig}" alt="analysis">
    <table><tr><th>Class</th><th>Score</th><th>Fires</th></tr>{rows}</table>
  </div>""".format(
        verdict=html.escape(pred.summary()),
        file=html.escape(str(pred.meta.get("file", "clip"))),
        model=html.escape(str(pred.meta.get("model", "?"))),
        device=html.escape(str(pred.meta.get("device", "?"))),
        fig=figure, rows=rows,
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass                                   # keep the demo console clean

    def _page(self, result: str = "", code: int = 200) -> None:
        assert CLASSIFIER is not None
        task = ("multi-label, %d coarse SONYC classes" % len(CLASSIFIER.classes)
                if CLASSIFIER.multi_label
                else "single-label, %d UrbanSound8K classes" % len(CLASSIFIER.classes))
        body = PAGE.format(
            subtitle="%s &middot; %s &middot; %s" % (CLASSIFIER.model_name, task,
                                                     CLASSIFIER.device),
            clip=CLASSIFIER.feat.clip_seconds, result=result,
        )
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_upload(self):
        """Extract (filename, bytes) from a multipart/form-data POST.

        `cgi.FieldStorage` was the obvious tool but the cgi module was removed in
        Python 3.13, so the body is parsed with the email package instead, which
        is what multipart is built on and is still in the standard library.
        """
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            return "", None
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return "", None
        body = self.rfile.read(length)
        raw = b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw)
        for part in msg.iter_parts():
            disp = part.get_content_disposition()
            if disp != "form-data":
                continue
            if part.get_param("name", header="content-disposition") != "audio":
                continue
            name = part.get_filename() or "clip.wav"
            data = part.get_payload(decode=True)
            if data:
                return name, data
        return "", None

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._page()
        if self.path == "/health":
            payload = json.dumps({"ok": True, "classes": CLASSIFIER.classes,
                                  "model": CLASSIFIER.model_name}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            return self.wfile.write(payload)
        self.send_error(404)

    def do_POST(self):
        try:
            filename, payload = self._read_upload()
            if payload is None:
                return self._page('<div class="card err">No file selected.</div>', 400)
            tmp = ROOT / "demo" / ("_upload%s" % (Path(filename).suffix or ".wav"))
            tmp.write_bytes(payload)
            try:
                pred = CLASSIFIER.predict_file(tmp)
                pred.meta["file"] = filename
                self._page(result_card(pred, render_figure(pred)))
            finally:
                tmp.unlink(missing_ok=True)
        except Exception:
            self._page('<div class="card"><b>Could not process that file.</b>'
                       '<p class="err">%s</p></div>' % html.escape(traceback.format_exc()), 500)


def main() -> int:
    global CLASSIFIER
    ap = argparse.ArgumentParser(description="Live demo server")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--results", default="results_5fold")
    ap.add_argument("--device", default="cpu",
                    help="cpu keeps the GPU free for training during a demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else find_checkpoint(args.results)
    if ckpt is None or not Path(ckpt).exists():
        print("No checkpoint found. Train a model first, or pass --checkpoint.")
        return 1
    print("loading %s" % ckpt)
    CLASSIFIER = Classifier(ckpt, device=args.device)
    print("model=%s  classes=%d  multi_label=%s"
          % (CLASSIFIER.model_name, len(CLASSIFIER.classes), CLASSIFIER.multi_label))
    print("\n  demo ready at http://%s:%d\n" % (args.host, args.port))
    HTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
