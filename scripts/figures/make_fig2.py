"""Figure 2: UrbanSound8K macro-F1 by test fold, and the paired differences.

Upper panel: macro-F1 of every arm on each held-out fold (seed 42).
Lower panel: the hybrid minus each other arm on each fold, in points. The
upper panel shows that fold difficulty is shared by all arms, so it cancels
in a paired comparison; the lower panel shows what remains, the fold-to-fold
variation of the differences, which is what the paired tests divide by.

    python scripts/figures/make_fig2.py REPO_DIR        (writes report/figures/paper/fig_us8k_folds.{tex,pdf}
                                         and report/figures/paper/fig_us8k_folds-1.png)
"""
import json
import math
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..")
FIGS = os.path.join(REPO, "report", "figures", "paper")

ARMS = [  # (model, label, pgfplots style)
    ("cnn", "CNN baseline", "mark=*,thick"),
    ("hybrid_noattn", "Attention ablated", "mark=square*,thick,dashed"),
    ("hybrid_ffn", "Depth-matched", "mark=diamond*,thick,dashdotted"),
    ("hybrid_ffn512", "Narrow control", "mark=pentagon,thick,densely dashed,mark options={solid,fill=white}"),
    ("hybrid", "CNN--Transformer", "mark=triangle*,thick,dotted"),
]


def f1(model, fold):
    p = os.path.join(REPO, "results_5fold", "us8k_%s_seed42_fold%d" % (model, fold), "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["test"]["macro_f1"]


data = {}
for m, _, _ in ARMS:
    vals = [f1(m, k) for k in range(1, 11)]
    if all(v is not None for v in vals):
        data[m] = vals
    else:
        print("skipping %s: %d of 10 folds present" % (m, sum(v is not None for v in vals)))
arms = [a for a in ARMS if a[0] in data]
assert "hybrid" in data


def coords(vals):
    return "".join("(%d,%.4f)" % (k, v) for k, v in enumerate(vals, 1))


lo = min(min(v) for v in data.values())
hi = max(max(v) for v in data.values())
upper = []
for m, label, style in arms:
    upper.append("\\addplot[%s] coordinates {%s};\n\\addlegendentry{%s}" % (style, coords(data[m]), label))

diffs = {m: [100 * (h - o) for h, o in zip(data["hybrid"], data[m])]
         for m, _, _ in arms if m != "hybrid"}
dlo = min(min(v) for v in diffs.values())
dhi = max(max(v) for v in diffs.values())
lower = ["\\addplot[black!60,semithick,forget plot] coordinates {(0.6,0)(10.4,0)};"]
for m, label, style in arms:
    if m == "hybrid":
        continue
    lower.append("\\addplot[%s,forget plot] coordinates {%s};" % (style, coords(diffs[m])))

tex = r"""\documentclass[11pt,border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=1 by 2, vertical sep=0.45cm, xlabels at=edge bottom,
               xticklabels at=edge bottom},
  width=13.5cm, xtick={1,2,3,4,5,6,7,8,9,10}, xmin=0.6, xmax=10.4,
  grid=major, grid style={gray!25}, tick label style={font=\small},
  label style={font=\small}, xlabel={UrbanSound8K test fold}]
\nextgroupplot[height=5.6cm, ylabel={Macro-F1}, ymin=%.2f, ymax=%.2f,
  legend to name=figtwolegend, legend columns=5,
  legend style={font=\scriptsize, draw=none, column sep=6pt}]
%s
\nextgroupplot[height=4.6cm, ylabel={Hybrid $-$ arm (points)}, ymin=%d, ymax=%d, ytick distance=2]
%s
\end{groupplot}
\node[anchor=north] at ([yshift=-0.9cm]group c1r2.south) {\pgfplotslegendfromname{figtwolegend}};
\end{tikzpicture}
\end{document}
""" % (lo - 0.01, hi + 0.01, "\n".join(upper), math.floor(dlo) - 1, math.ceil(dhi) + 1, "\n".join(lower))

os.makedirs(FIGS, exist_ok=True)
path = os.path.join(FIGS, "fig_us8k_folds.tex")
open(path, "w", encoding="utf-8", newline="\n").write(tex)
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_us8k_folds.tex"],
                   cwd=FIGS, stdout=subprocess.DEVNULL, check=True)
subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "fig_us8k_folds.pdf", "fig_us8k_folds-1"],
               cwd=FIGS, check=True)

# numbers the text and caption quote
print("arms:", [a[0] for a in arms])
for m, v in diffs.items():
    print("hybrid - %-14s mean %+.2f  sd %.2f  range [%+.2f, %+.2f]  folds hybrid ahead %d/10"
          % (m, st.mean(v), st.stdev(v), min(v), max(v), sum(x > 0 for x in v)))
first = [max(data, key=lambda m: data[m][k]) for k in range(10)]
print("arm ranked first per fold:", first)
fm = [st.mean(data[m][k] for m in data) for k in range(10)]
print("fold means: min %.3f (fold %d), max %.3f (fold %d)"
      % (min(fm), fm.index(min(fm)) + 1, max(fm), fm.index(max(fm)) + 1))
