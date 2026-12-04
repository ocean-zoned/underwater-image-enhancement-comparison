"""Make every report figure from the results of tune / enhance / evaluate.

    python scripts/figures.py --uieb /path/to/UIEB

Figures (results/figures/):
  fig1_comparison_grid.png   raw | methods | reference, one row per category
  fig2_weight_maps.png       Ancuti inputs and fusion weights (+ Water-Net
                             confidence maps if provided, see below)
  fig3_metrics.png           mean metrics per method, one panel per metric
  fig4_by_category.png       SSIM per category per method
  fig5_tuning_A.png          SSIM over the CLAHE clip-limit x gamma grid
  fig6_ssim_scatter.png      per-image SSIM, method A vs method B
  fig7_failures.png          worst images for each method
  fig8_challenging.png       Challenging-60 examples (no reference)

Water-Net confidence maps (optional, for fig2): save them as grayscale PNGs
  results/waternet_maps/<stem>_wb.png, <stem>_he.png, <stem>_gc.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import parser, get_split, best_params  # noqa: E402
from uie.data import list_images, load_rgb  # noqa: E402
from uie.methods import method_b  # noqa: E402
from evaluate import find_output, method_folders  # noqa: E402

# Fixed colour per method (identity follows the method, never its rank).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100",
          "#e87ba4", "#008300", "#e34948"]
RAW_COLOR = "#8a897f"
INK, MUTED, GRID = "#1f1f1c", "#6b6a62", "#e1e0d9"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})

PRETTY = {"Raw input": "Raw input", "A_proposed": "A: sequential (proposed)",
          "A_tuned": "A: sequential (tuned)",
          "A_plus": "A+: extended pipeline", "B_ancuti": "B: Ancuti fusion"}


def colors_for(methods):
    out, k = {}, 0
    for m in methods:
        if m == "Raw input":
            out[m] = RAW_COLOR
        else:
            out[m] = SERIES[k % len(SERIES)]
            k += 1
    return out


def label(m):
    return PRETTY.get(m, m)


def show(ax, img, title=None, cmap=None):
    if cmap:   # weight / confidence maps: 2-98 percentile stretch for display
        lo, hi = np.percentile(img, [2, 98])
        ax.imshow(img, cmap=cmap, vmin=lo, vmax=max(hi, lo + 1e-6))
    else:
        ax.imshow(img)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK)


def load_out(work, m, sset, name, ref_shape=None):
    if m == "Raw input":
        return None
    p = find_output(work / "outputs" / m / sset, name)
    if p is None:
        return None
    img = load_rgb(p)
    if ref_shape is not None and img.shape[:2] != ref_shape[:2]:
        import cv2
        img = cv2.resize(img, (ref_shape[1], ref_shape[0]))
    return img


def image_grid(args, names, methods, path, row_labels=None, sset="test"):
    has_ref = sset == "test"
    src = args.uieb / ("raw-890" if has_ref else "challenging-60")
    cols = ["Raw input"] + [m for m in methods if m != "Raw input"]
    ncol = len(cols) + (1 if has_ref else 0)
    fig, axes = plt.subplots(len(names), ncol,
                             figsize=(1.9 * ncol, 1.5 * len(names) + 0.3),
                             squeeze=False)
    for r, n in enumerate(names):
        raw = load_rgb(src / n, args.max_side)
        for c, m in enumerate(cols):
            img = raw if m == "Raw input" else load_out(args.work, m, sset, n, raw.shape)
            show(axes[r, c], img if img is not None else np.ones_like(raw),
                 label(m) if r == 0 else None)
        if has_ref:
            show(axes[r, -1], load_rgb(args.uieb / "reference-890" / n, args.max_side),
                 "Reference" if r == 0 else None)
        if row_labels:
            axes[r, 0].set_ylabel(row_labels[r], fontsize=8, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
def fig_comparison(args, df, methods):
    raw = df[df.method == "Raw input"]
    picks, labels = [], []
    ref_m = "B_ancuti" if "B_ancuti" in methods else methods[-1]
    sub = df[df.method == ref_m]
    for cat in raw.category.value_counts().index:
        s = sub[sub.category == cat]
        if len(s):          # the median-SSIM image = a typical example
            row = s.iloc[(s.SSIM - s.SSIM.median()).abs().argsort().iloc[0]]
            picks.append(row.image), labels.append(cat)
    image_grid(args, picks[:6], methods, args.work / "figures/fig1_comparison_grid.png",
               labels[:6])


def fig_weight_maps(args, df):
    bp = best_params(args.work).get("B", {})
    s = df[df.method == "Raw input"].sort_values("UIQM")
    names = [s.iloc[len(s) // 4].image, s.iloc[3 * len(s) // 4].image]
    wn_dir = args.work / "waternet_maps"
    has_wn = wn_dir.exists()
    ncol = 6 + (3 if has_wn else 0)
    fig, axes = plt.subplots(len(names), ncol, figsize=(1.8 * ncol, 3.4),
                             squeeze=False)
    for r, n in enumerate(names):
        raw = load_rgb(args.uieb / "raw-890" / n, args.max_side)
        out, d = method_b(raw, return_details=True, **bp)
        panels = [(raw, "Raw", None), (d["inputs"][0], "Input 1: gamma", None),
                  (d["inputs"][1], "Input 2: sharpened", None),
                  (d["weights"][0], "Weight 1 (hand-crafted)", "gray"),
                  (d["weights"][1], "Weight 2 (hand-crafted)", "gray"),
                  (out, "Fused output", None)]
        if has_wn:
            stem = Path(n).stem
            for key, t in (("wb", "Water-Net conf: WB"), ("he", "Water-Net conf: HE"),
                           ("gc", "Water-Net conf: GC")):
                p = wn_dir / f"{stem}_{key}.png"
                m = load_rgb(p, args.max_side).mean(-1) if p.exists() else np.zeros(raw.shape[:2])
                panels.append((m, t, "gray"))
        for c, (img, t, cm) in enumerate(panels):
            show(axes[r, c], img, t if r == 0 else None, cm)
    fig.suptitle("Where each input is trusted: bright = high weight (contrast-stretched per map)",
                 fontsize=9, color=MUTED, y=1.0)
    fig.savefig(args.work / "figures/fig2_weight_maps.png")
    plt.close(fig)


def fig_metrics(args, df, methods, cmap):
    metrics = [("PSNR", "dB, higher is better"), ("SSIM", "higher is better"),
               ("UIQM", "no-reference, higher is better"),
               ("UCIQE", "no-reference, higher is better")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    g = df.groupby("method", sort=False)
    for ax, (m, sub) in zip(axes, metrics):
        mean, std = g[m].mean()[methods], g[m].std()[methods]
        x = np.arange(len(methods))
        ax.bar(x, mean, 0.7, yerr=std, color=[cmap[k] for k in methods],
               error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2), edgecolor="white",
               linewidth=2)
        for xi, v in zip(x, mean):
            ax.text(xi, v * 0.04, f"{v:.2f}" if m != "SSIM" else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, color="white",
                    fontweight="bold")
        ax.set_xticks(x, [label(k) for k in methods], rotation=35, ha="right",
                      fontsize=7)
        ax.set_title(m, fontsize=10, color=INK, loc="left")
        ax.set_ylabel(sub, fontsize=7, color=MUTED)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(args.work / "figures/fig3_metrics.png")
    plt.close(fig)


def fig_by_category(args, df, methods, cmap):
    cats = df[df.method == "Raw input"].category.value_counts()
    cats = list(cats.index)
    piv = df.pivot_table(index="category", columns="method", values="SSIM")
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(cats)), 3.4))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        x = np.arange(len(cats)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, piv.loc[cats, m], w * 0.92, color=cmap[m], label=label(m))
    ax.set_xticks(np.arange(len(cats)),
                  [f"{c}\n(n={df[(df.method == 'Raw input') & (df.category == c)].shape[0]})"
                   for c in cats], fontsize=8)
    ax.set_ylabel("mean SSIM vs reference")
    ax.set_ylim(bottom=max(0, piv.values.min() - 0.1))
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=min(5, len(methods)), loc="upper center",
              bbox_to_anchor=(0.5, 1.15))
    fig.savefig(args.work / "figures/fig4_by_category.png")
    plt.close(fig)


def fig_tuning(args):
    f = args.work / "tuning_A.csv"
    if not f.exists():
        return
    t = pd.read_csv(f).pivot_table(index="gamma", columns="clip_limit", values="SSIM")
    fig, ax = plt.subplots(figsize=(5, 3.6))
    im = ax.imshow(t.values, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(t.shape[1]), t.columns), ax.set_yticks(range(t.shape[0]), t.index)
    ax.set_xlabel("CLAHE clip limit"), ax.set_ylabel("gamma (out = in^gamma)")
    ax.grid(False)
    best = np.unravel_index(np.nanargmax(t.values), t.shape)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            dark = v > np.nanpercentile(t.values, 60)
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if dark else INK,
                    fontweight="bold" if (i, j) == best else "normal")
    fig.colorbar(im, ax=ax, label="mean SSIM (validation)")
    ax.set_title("Method A: parameter search on validation split", fontsize=9,
                 loc="left", color=INK)
    fig.savefig(args.work / "figures/fig5_tuning_A.png")
    plt.close(fig)


def fig_scatter(args, df):
    """Per-image SSIM: proposed pipeline (tuned) vs the best other method."""
    x = "A_tuned"
    y = "A_plus" if "A_plus" in set(df.method) else "B_ancuti"
    if not {x, y} <= set(df.method):
        return
    p = df.pivot_table(index="image", columns="method", values="SSIM")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(p[x], p[y], s=22, color=SERIES[0], edgecolor="white", linewidth=1)
    lo, hi = p[[x, y]].min().min(), p[[x, y]].max().max()
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    wins = int((p[y] > p[x]).sum())
    ax.text(0.03, 0.97, f"{label(y)} better on {wins}/{len(p)} images",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_xlabel(f"SSIM, {label(x)}"), ax.set_ylabel(f"SSIM, {label(y)}")
    fig.savefig(args.work / "figures/fig6_ssim_scatter.png")
    plt.close(fig)


def fig_failures(args, df, methods):
    picks, labels = [], []
    for m in [m for m in methods if m != "Raw input"]:
        s = df[df.method == m].nsmallest(2, "SSIM")
        for _, r in s.iterrows():
            if r.image not in picks:
                picks.append(r.image), labels.append("worst for\n" + label(m).replace(": ", ":\n", 1))
    image_grid(args, picks[:6], methods, args.work / "figures/fig7_failures.png",
               labels[:6])


def fig_challenging(args, methods):
    ch = args.uieb / "challenging-60"
    if not ch.exists():
        return
    names = list_images(ch)
    idx = np.linspace(0, len(names) - 1, min(5, len(names))).astype(int)
    image_grid(args, [names[i] for i in idx], methods,
               args.work / "figures/fig8_challenging.png", sset="challenging")


def main():
    args = parser(__doc__).parse_args()
    get_split(args)
    (args.work / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.work / "per_image_test.csv")
    methods = ["Raw input"] + [m for m in method_folders(args.work)
                               if m in set(df.method)]
    order = ["Raw input", "A_proposed", "A_tuned", "A_plus", "B_ancuti"]
    methods = sorted(methods, key=lambda m: order.index(m) if m in order else 99)
    cmap = colors_for(methods)

    fig_comparison(args, df, methods)
    fig_weight_maps(args, df)
    fig_metrics(args, df, methods, cmap)
    fig_by_category(args, df, methods, cmap)
    fig_tuning(args)
    fig_scatter(args, df)
    fig_failures(args, df, methods)
    fig_challenging(args, methods)
    print("figures written to", args.work / "figures")


if __name__ == "__main__":
    main()
