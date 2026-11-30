"""Generate report figures from the preprocessed data and run logs.

Run from the project root:  python report/make_figures.py
Missing runs are skipped, so this can be re-run as ablations finish.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 200})
TOP, QCD = "#c2410c", "#1d4ed8"


def load_jsonl(path):
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    return rows[1:]  # first line is config


# ------------------------------------------------ 1. a top jet vs a QCD jet
def fig_jets(data="data_full/r0.1/val.npz"):
    a = np.load(data)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
    for ax, label, colour, name in ((axes[0], 1, TOP, "Top jet"), (axes[1], 0, QCD, "QCD jet")):
        # a typical jet: closest to the class-median number of constituents
        idx = np.where(a["y"] == label)[0]
        n = np.diff(a["x0_ptr"])[idx]
        j = idx[np.argmin(np.abs(n - np.median(n)))]
        s0 = slice(a["x0_ptr"][j], a["x0_ptr"][j + 1])
        s1 = slice(a["x1_ptr"][j], a["x1_ptr"][j + 1])
        s2 = slice(a["x2_ptr"][j], a["x2_ptr"][j + 1])
        x = a["x0"][s0]
        deta, dphi, ptrel = x[:, 4], x[:, 5], np.exp(x[:, 2])
        pts = np.stack([deta, dphi], 1)
        faces, edges = a["faces"][s2], a["edges"][s1]
        ax.add_collection(PolyCollection(pts[faces], facecolor=colour, alpha=0.35, edgecolor="none"))
        ax.add_collection(LineCollection(pts[edges], colors=colour, linewidths=0.6, alpha=0.7))
        ax.scatter(deta, dphi, s=8 + 400 * ptrel, color=colour, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_title(f"{name}: {len(x)} particles, {len(edges)} edges, {len(faces)} triangles", fontsize=8.5)
        ax.set_xlabel(r"$\Delta\eta$"); ax.set_ylabel(r"$\Delta\phi$")
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal")
    fig.savefig(f"{OUT}/jets_complex.pdf"); fig.savefig(f"{OUT}/jets_complex.png")
    plt.close(fig)


# ------------------------------------------------ 2. learning curves (20k smoke runs)
def fig_curves():
    runs = [("runs/smoke/logreg_physics.jsonl", "Jet-level logistic reg.", "#9ca3af", "-"),
            ("runs/smoke/deepsets_physics.jsonl", "DeepSets (no complex)", "#6b7280", "-"),
            ("runs/smoke/scnn_random_r012.jsonl", "SCNN, random features", QCD, "--"),
            ("runs/smoke/scnn_physics_r012.jsonl", "SCNN, physics features", QCD, "-"),
            ("runs/smoke/sccnn_physics_r012.jsonl", "SCCNN, physics features", TOP, "-")]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for path, name, c, ls in runs:
        if not os.path.exists(path):
            continue
        h = load_jsonl(path)
        ax.plot([r["epoch"] for r in h], [r["val_auc"] for r in h], ls, color=c, marker="o", ms=3, label=name)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.text(1, 0.515, "original pipeline (AUC $\\approx$ 0.5)", ha="left", fontsize=7)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation AUC"); ax.set_ylim(0.45, 1.0)
    ax.legend(fontsize=6.5, frameon=False, loc="center right")
    fig.savefig(f"{OUT}/learning_curves.pdf"); fig.savefig(f"{OUT}/learning_curves.png")
    plt.close(fig)


# ------------------------------------------------ 3. radius x rank ablation
def ablation_table():
    rows = []
    for r in ("0.1", "0.2"):
        for rk in ("0", "01", "012"):
            p = f"runs/ablation/r{r}/sccnn_physics_r{rk}_summary.json"
            if os.path.exists(p):
                s = json.load(open(p))
                h = load_jsonl(f"runs/ablation/r{r}/sccnn_physics_r{rk}.jsonl")
                rows.append(dict(radius=r, ranks=rk, sec=np.mean([e["sec"] for e in h]), **s["test"],
                                 params=s["params"]))
    return rows


def fig_ablation(rows):
    if not rows:
        return
    names = {"0": "no links", "01": "+ edges", "012": "+ triangles"}
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2))
    w = 0.38
    for k, (r, c) in enumerate((("0.1", QCD), ("0.2", TOP))):
        sub = {x["ranks"]: x for x in rows if x["radius"] == r}
        xs = np.arange(3) + (k - 0.5) * w
        for ax, key in zip(axes, ("auc", "rej30")):
            vals = [sub[rk][key] if rk in sub else np.nan for rk in ("0", "01", "012")]
            bars = ax.bar(xs, vals, w, color=c, alpha=0.85, label=f"$r={r}$")
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + w / 2, v, f"{v:.3f}" if key == "auc" else f"{v:.0f}",
                            ha="center", va="bottom", fontsize=6.5)
    for ax, lab in zip(axes, ("test AUC", r"test $1/\epsilon_B$ at $\epsilon_S=0.3$")):
        ax.set_xticks(range(3)); ax.set_xticklabels([names[k].replace("+ edges + triangles", "+ triangles") for k in ("0", "01", "012")])
        ax.set_ylabel(lab)
    axes[0].set_ylim(0.96, 0.985); axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(f"{OUT}/ablation.pdf"); fig.savefig(f"{OUT}/ablation.png")
    plt.close(fig)


def table_ablation(rows):
    names = {"0": "particles, no links", "01": "+ edges", "012": "+ edges, triangles"}
    lines = []
    for r in ("0.1", "0.2"):
        for rk in ("0", "01", "012"):
            x = next((x for x in rows if x["radius"] == r and x["ranks"] == rk), None)
            if x is None:
                lines.append(f"{r} & {names[rk]} & \\multicolumn{{4}}{{c}}{{\\emph{{running}}}} \\\\")
            else:
                lines.append(f"{r} & {names[rk]} & {x['params']/1e3:.0f}k & {x['acc']:.3f} & "
                             f"{x['auc']:.4f} & {x['rej30']:.0f} \\\\")
        if r == "0.1":
            lines.append("\\midrule")
    open(f"{OUT}/ablation_table.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig_jets(); fig_curves()
    rows = ablation_table(); fig_ablation(rows); table_ablation(rows)
    json.dump(rows, open(f"{OUT}/ablation_rows.json", "w"), indent=1)
    for r in rows:
        print(r)
