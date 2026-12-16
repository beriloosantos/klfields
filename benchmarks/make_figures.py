"""Paper figures from the benchmark JSON files.

  python benchmarks/make_figures.py [--packages outputs/packages/results.json]
                                    [--scaling outputs/scaling/results.json] [--out paper/figures]

Writes fig_packages.{pdf,png} (time, memory, eigenvalue and eigenfunction error vs
nodes for every package) and, when the scaling results exist, fig_scaling.{pdf,png}
(3D cube/LV time vs nodes per backend, and CPU strong scaling).
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

# colour follows the entity (fixed slot), marker/line style as secondary encoding for print and CVD
STYLE = {
    ("klfields", "dense"): dict(color="#2a78d6", marker="o", ls="-", label="klfields, stored Q"),
    ("klfields", "matrix_free"): dict(color="#1baf7a", marker="s", ls="-", label="klfields, matrix-free"),
    ("klfields", "lanczos_mf"): dict(color="#eda100", marker="v", ls=":", label="klfields, matrix-free (ARPACK)"),
    ("klfields", "gpu_mixed"): dict(color="#6250d6", marker="D", ls="-", label="klfields, GPU mixed"),
    ("klfields", "gpu_double"): dict(color="#e87ba4", marker="d", ls="-", label="klfields, GPU FP64"),
    ("openturns", "spectra"): dict(color="#eb6834", marker="^", ls="--", label="OpenTURNS, SPECTRA"),
    ("openturns", "lapack"): dict(color="#e34948", marker="x", ls="--", label="OpenTURNS, LAPACK (default)"),
    ("uqpy", "discrete"): dict(color="#008300", marker="P", ls="-.", label="UQpy"),
}
SCALING = {
    "cpu_mf": STYLE[("klfields", "matrix_free")] | dict(label="CPU, matrix-free"),
    "cpu_dense": STYLE[("klfields", "dense")] | dict(label="CPU, stored Q"),
    "gpu_double": STYLE[("klfields", "gpu_double")] | dict(label="GPU FP64"),
    "gpu_mixed": STYLE[("klfields", "gpu_mixed")] | dict(label="GPU mixed"),
}
INK, MUTED, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"


def _style_axes(ax, xlabel, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    for axis in (ax.xaxis, ax.yaxis):  # major ticks only, plain labels (no overlapping minor labels)
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)


def _plot(ax, x, y, st):
    line_marker = st["marker"] in ("x", "+", "P")  # unfilled markers need a coloured edge
    ax.plot(x, y, color=st["color"], ls=st["ls"], lw=1.6, marker=st["marker"], ms=5,
            mec=st["color"] if line_marker else "white", mew=1.2 if line_marker else 0.8, label=st["label"])


def fig_packages(path, out):
    with open(path) as fh:
        data = json.load(fh)
    rows = [r for r in data["rows"] if "error" not in r]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
    panels = [("time_s", "wall time [s]"), ("peak_mb", "peak memory [MB]"),
              ("eig_err_max", "max eigenvalue error"), ("fun_err_max", "max eigenfunction error")]
    for ax, (key, label) in zip(axs.ravel(), panels):
        for k, st in STYLE.items():
            rr = sorted((r for r in rows if (r["package"], r["variant"]) == k), key=lambda r: r["nodes"])
            if rr:
                _plot(ax, [r["nodes"] for r in rr], [max(float(r[key]), 1e-16) for r in rr], st)
        _style_axes(ax, "nodes", label)
    for ax in axs[1]:  # klfields (all modes) and OpenTURNS overlap: say so on the plot
        ax.annotate("klfields (all modes) and OpenTURNS\n(identical to round-off)", xy=(0.03, 0.06),
                    xycoords="axes fraction", fontsize=7.5, color=MUTED)
        ax.annotate("UQpy", xy=(0.62, 0.93), xycoords="axes fraction", fontsize=7.5, color=MUTED)
    for ax, tag in zip(axs.ravel(), "abcd"):
        ax.set_title(f"({tag})", loc="left", fontsize=9, color=INK)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_packages.{ext}"), dpi=200)
    plt.close(fig)


def fig_scaling(path, out):
    with open(path) as fh:
        data = json.load(fh)
    rows = [r for r in data["rows"] if "error" not in r]
    strong = [r for r in rows if r.get("threads")]
    cases = [c for c in ("cube", "lv") if any(r["case"] == c and not r.get("threads") for r in rows)]
    ncol = len(cases) + (1 if strong else 0)
    fig, axs = plt.subplots(1, ncol, figsize=(3.6 * ncol, 3.2), constrained_layout=True, squeeze=False)
    axs = axs[0]
    for ax, case in zip(axs, cases):
        for v, st in SCALING.items():
            rr = sorted((r for r in rows if r["case"] == case and r["variant"] == v and not r.get("threads")),
                        key=lambda r: r["nodes"])
            if rr:
                _plot(ax, [r["nodes"] for r in rr], [r["time"] for r in rr], st)
        # O(n^2) guide
        xs = np.array(sorted({r["nodes"] for r in rows if r["case"] == case}), float)
        if xs.size > 1:
            y0 = min(r["time"] for r in rows if r["case"] == case and r["nodes"] == xs[0])
            ax.plot(xs, y0 * (xs / xs[0]) ** 2, color=MUTED, lw=0.8, ls=(0, (2, 2)), label=r"$\propto n^2$")
        _style_axes(ax, "nodes", "wall time [s]")
        ax.set_title({"cube": "unit cube (SE, l = 0.5)", "lv": "LV wall (SE, l = 10 mm)"}[case], fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=7)
    if strong:
        ax = axs[-1]
        styles = {"cpu_mf": SCALING["cpu_mf"] | dict(label="klfields, matrix-free"),
                  "cpu_dense": SCALING["cpu_dense"] | dict(label="klfields, stored Q"),
                  "ot_spectra": STYLE[("openturns", "spectra")] | dict(label="OpenTURNS, Spectra (stored Q)")}
        th = np.array(sorted({r["threads"] for r in strong}))
        for v, st in styles.items():
            rr = sorted((r for r in strong if r["variant"] == v), key=lambda r: r["threads"])
            if rr:  # speedup relative to the run with the fewest threads, scaled to it
                t1 = rr[0]["time"] * rr[0]["threads"]
                _plot(ax, [r["threads"] for r in rr], [t1 / r["time"] for r in rr], st)
        ax.plot(th, th, color=MUTED, lw=0.8, ls=(0, (2, 2)), label="ideal")
        rr = sorted(strong, key=lambda r: r["threads"])
        _style_axes(ax, "threads", "speedup")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator(th))
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"CPU strong scaling, {rr[0]['nodes']:,} nodes", fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_scaling.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", default="outputs/packages/results.json")
    ap.add_argument("--scaling", default="outputs/scaling/results.json")
    ap.add_argument("--out", default="paper/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "normal"})
    if os.path.exists(args.packages):
        fig_packages(args.packages, args.out)
        print("wrote", os.path.join(args.out, "fig_packages.pdf"))
    if os.path.exists(args.scaling):
        fig_scaling(args.scaling, args.out)
        print("wrote", os.path.join(args.out, "fig_scaling.pdf"))


if __name__ == "__main__":
    main()
