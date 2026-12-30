"""Figure 3: ESC-50 at two training budgets.

Upper panels: test macro-F1 on each fold, mean of seeds 1, 2 and 42, at 30
and 60 epochs. Lower panels: mean validation macro-F1 by epoch over the
fifteen fold x seed runs. Each arm is at its selected learning rate (3e-4;
1e-3 for the ablated arm, from results_esc50_lr and results_esc50_e60_lr).
The narrow control appears once all fifteen of its runs exist at both budgets.

    python scripts/figures/make_fig3.py REPO_DIR        (writes report/figures/paper/fig_esc50.{tex,pdf}
                                         and report/figures/paper/fig_esc50-1.png)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..")
FIGS = os.path.join(REPO, "report", "figures", "paper")
SEEDS = (42, 1, 2)

ARMS = [  # (model, label, style, {budget: result directories})
    ("cnn", "CNN baseline", "mark=*,thick",
     {30: ["results_esc50", "results_esc50_seeds"], 60: ["results_esc50_e60"]}),
    ("hybrid_noattn", "Attention ablated", "mark=square*,thick,dashed",
     {30: ["results_esc50_lr"], 60: ["results_esc50_e60_lr"]}),
    ("hybrid_ffn", "Depth-matched", "mark=diamond*,thick,dashdotted",
     {30: ["results_esc50", "results_esc50_seeds"], 60: ["results_esc50_e60"]}),
    ("hybrid_ffn512", "Narrow control", "mark=pentagon,thick,densely dashed,mark options={solid,fill=white}",
     {30: ["results_esc50", "results_esc50_seeds"], 60: ["results_esc50_e60"]}),
    ("hybrid", "CNN--Transformer", "mark=triangle*,thick,dotted",
     {30: ["results_esc50", "results_esc50_seeds"], 60: ["results_esc50_e60"]}),
]


def load(model, budget, dirs):
    """{(seed, fold): metrics} for one arm and budget, or None if incomplete."""
    out = {}
    for d in dirs:
        for s in SEEDS:
            for k in range(1, 6):
                p = os.path.join(REPO, d, "esc50_%s_seed%d_fold%d" % (model, s, k), "metrics.json")
                if os.path.exists(p):
                    m = json.load(open(p))
                    assert m["config"]["train"]["epochs"] == budget, p
                    assert len(m["history"]) == budget, ("run stopped short", p)
                    out[(s, k)] = m
    return out if len(out) == 15 else None


data = {}
for model, label, style, dirs in ARMS:
    runs = {b: load(model, b, dirs[b]) for b in (30, 60)}
    if all(runs.values()):
        data[model] = runs
    else:
        print("%s incomplete, left out" % model)
arms = [a for a in ARMS if a[0] in data]


def fold_means(model, budget):
    r = data[model][budget]
    return [sum(r[(s, k)]["test"]["macro_f1"] for s in SEEDS) / 3 for k in range(1, 6)]


def curve(model, budget):
    r = data[model][budget]
    return [sum(r[key]["history"][e]["val_macro_f1"] for key in r) / 15 for e in range(budget)]


def axis(name, opts, plots):
    return "\\begin{axis}[name=%s, %s]\n%s\\end{axis}\n" % (name, opts, "".join(plots))


common = ("width=7.4cm, height=6.0cm, grid=major, grid style={gray!25}, tick label style={font=\\small}, "
          "label style={font=\\small}, title style={font=\\small}")
top = {}
for b in (30, 60):
    top[b] = ["\\addplot[%s] coordinates {%s};\n" % (st, "".join("(%d,%.4f)" % (k + 1, v)
              for k, v in enumerate(fold_means(m, b)))) for m, _, st, _ in arms]
bottom = {}
for b in (30, 60):
    bottom[b] = ["\\addplot[%s,mark repeat=5,mark phase=5,mark size=1.8pt] coordinates {%s};\n" % (
        st, "".join("(%d,%.4f)" % (e + 1, v) for e, v in enumerate(curve(m, b)))) for m, _, st, _ in arms]
legend = "".join("\\addlegendentry{%s}\n" % lab for _, lab, _, _ in arms)

tex = ("\\documentclass[11pt,border=4pt]{standalone}\n\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n"
       "\\usepackage{tikz}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n\\begin{document}\n"
       "\\begin{tikzpicture}\n"
       + axis("tl", "title={30 epochs}, xlabel={ESC-50 test fold}, ylabel={Test macro-F1}, xtick={1,2,3,4,5}, "
              "ymin=0.50, ymax=0.82, " + common, top[30])
       + axis("tr", "at={(tl.south east)}, anchor=south west, xshift=0.9cm, title={60 epochs}, "
              "xlabel={ESC-50 test fold}, xtick={1,2,3,4,5}, ymin=0.50, ymax=0.82, " + common, top[60])
       + axis("bl", "at={(tl.outer south)}, anchor=outer north, yshift=-0.1cm, xlabel={Epoch}, "
              "ylabel={Validation macro-F1}, xmin=1, xmax=30, xtick={10,20,30}, ymin=0, ymax=0.80, "
              "ytick={0,0.2,0.4,0.6,0.8}, " + common, bottom[30])
       + axis("br", "at={(bl.south east)}, anchor=south west, xshift=0.9cm, xlabel={Epoch}, xmin=1, xmax=60, "
              "xtick={20,40,60}, ymin=0, ymax=0.80, ytick={0,0.2,0.4,0.6,0.8}, "
              "legend style={font=\\scriptsize,draw=none,legend columns=%d,column sep=6pt,"
              "at={(-0.08,-0.24)},anchor=north}, "
              % (len(arms) if len(arms) <= 4 else 3) + common, bottom[60] + [legend])
       + "\\end{tikzpicture}\n\\end{document}\n")

os.makedirs(FIGS, exist_ok=True)
open(os.path.join(FIGS, "fig_esc50.tex"), "w", encoding="utf-8", newline="\n").write(tex)
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_esc50.tex"],
                   cwd=FIGS, stdout=subprocess.DEVNULL, check=True)
subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "fig_esc50.pdf", "fig_esc50-1"], cwd=FIGS, check=True)
for b in (30, 60):
    means = {m: sum(fold_means(m, b)) / 5 for m, _, _, _ in arms}
    first = [max(arms, key=lambda a: fold_means(a[0], b)[k])[0] for k in range(5)]
    print("%d epochs: means %s; first on each fold: %s" % (
        b, ", ".join("%s %.3f" % (m, v) for m, v in means.items()), ", ".join(first)))
print("wrote report/figures/paper/fig_esc50.tex, .pdf and -1.png")
