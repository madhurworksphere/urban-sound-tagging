"""Figure 5: margins on US8K-Poly by maximum polyphony, at 30 and 60 epochs.

Bars are means over seeds 1, 2 and 42 of the per-seed macro-AUPRC difference
on the test clips grouped by the largest number of events active at one
instant (computed by scripts/poly_overlap_budget.py --by peak). Panel (a):
hybrid minus the convolutional baseline. Panel (b), drawn once the narrow
control has every seed at both budgets: hybrid minus the narrow control,
which differ only by self-attention.

    python scripts/figures/make_fig5.py REPO_DIR [RESULTS_ROOT]   (writes report/figures/paper/fig_poly.{tex,pdf}
                                                   and report/figures/paper/fig_poly-1.png)
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", ".."))
FIGS = os.path.join(REPO, "report", "figures", "paper")
X = ["1 (no overlap)", "2", "3", "4"]

with tempfile.TemporaryDirectory() as t:
    j = os.path.join(t, "poly.json")
    subprocess.run([sys.executable, "-X", "utf8", os.path.join("scripts", "poly_overlap_budget.py"),
                    "--by", "peak", "--n", "50", "--json", j], cwd=REPO, check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, G2_ROOT=os.path.abspath(sys.argv[2])) if len(sys.argv) > 2 else None)
    res = json.load(open(j))


def margin(group, a, b):
    if a not in res[group] or b not in res[group]:
        return None
    return [100 * sum(x - y for x, y in zip(res[group][a][k], res[group][b][k])) / len(res[group][a][k])
            for k in ("1", "2", "3", "4")]


panels = [("Hybrid minus baseline (points)", "cnn")]
if all(margin(g, "hybrid", "hybrid_ffn512") for g in ("results_poly", "results_poly_e60")):
    panels = [("Hybrid $-$ baseline (points)", "cnn"), ("Hybrid $-$ narrow control (points)", "hybrid_ffn512")]
TWO = len(panels) > 1
vals = {other: {g: margin(g, "hybrid", other) for g in ("results_poly", "results_poly_e60")} for _, other in panels}
lo = min(min(v) for d in vals.values() for v in d.values())
hi = max(max(v) for d in vals.values() for v in d.values())
ymin, ymax = min(-1.0, lo - 1.0), max(1.0, hi + 1.0)


def axis(i, ylabel, other):
    pos = "" if i == 0 else "at={(p0.south east)}, anchor=south west, xshift=1.6cm, "
    lab = "(%s) " % "ab"[i] if len(panels) > 1 else ""
    bars = ""
    for g, fill, name in (("results_poly", "gray!35", "30 epochs"), ("results_poly_e60", "gray!75", "60 epochs")):
        bars += "\\addplot[fill=%s] coordinates {%s};\n" % (
            fill, " ".join("(%s,%.2f)" % (x, v) for x, v in zip(X, vals[other][g])))
        if i == 0:   # one legend: below a single panel, inside the top right of panel (a) when there are two
            bars += "\\addlegendentry{%s}\n" % name
    where = ("at={(0.97,0.97)},anchor=north east,fill=white,legend columns=1" if TWO
             else "at={(0.5,-0.26)},anchor=north,legend columns=2")
    return ("\\begin{axis}[name=p%d, %swidth=%scm, height=6.2cm, ybar=%s, bar width=%dpt, enlarge x limits=0.18,\n"
            "  symbolic x coords={%s}, xtick=data, ymin=%.1f, ymax=%.1f, title={%s}, title style={font=\\small},\n"
            "  ylabel={%s}, xlabel={%s},\n"
            "  extra y ticks={0}, extra y tick labels={}, extra y tick style={grid=major, major grid style={black, thick}},\n"
            "  legend style={font=\\scriptsize,draw=none,%s},\n"
            "  legend image code/.code={\\draw[#1] (0cm,-0.08cm) rectangle (0.22cm,0.12cm);},\n"
            "  legend style={column sep=8pt},\n"
            "  grid=major, grid style={gray!25}, tick label style={font=\\small}, label style={font=\\small},\n"
            "  nodes near coords={\\pgfmathprintnumber[print sign,fixed,fixed zerofill,precision=1]{\\pgfplotspointmeta}},\n"
            "  nodes near coords style={font=\\tiny}]\n%s\\end{axis}\n"
            % (i, pos, "8.2" if TWO else "11.5", "4pt" if TWO else "2pt", 10 if TWO else 14, ", ".join(X),
               ymin, ymax, lab.strip() if lab else "", ylabel,
               "Maximum polyphony" if TWO else "Maximum polyphony (events active at one instant)", where, bars))


tex = ("\\documentclass[11pt,border=4pt]{standalone}\n\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n"
       "\\usepackage{tikz}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n\\begin{document}\n"
       "\\begin{tikzpicture}\n" + "".join(axis(i, yl, o) for i, (yl, o) in enumerate(panels))
       + "\\end{tikzpicture}\n\\end{document}\n")
os.makedirs(FIGS, exist_ok=True)
open(os.path.join(FIGS, "fig_poly.tex"), "w", encoding="utf-8", newline="\n").write(tex)
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_poly.tex"],
                   cwd=FIGS, stdout=subprocess.DEVNULL, check=True)
subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "fig_poly.pdf", "fig_poly-1"], cwd=FIGS, check=True)
for _, o in panels:
    for g in ("results_poly", "results_poly_e60"):
        print("hybrid - %s, %s: %s" % (o, g, " ".join("%+.2f" % v for v in vals[o][g])))
print("wrote report/figures/paper/fig_poly.tex, .pdf and -1.png (%d panel%s)" % (len(panels), "s" if len(panels) > 1 else ""))
