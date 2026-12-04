"""Evaluate every method folder in results/outputs/ (plus the raw input as a
baseline) on the test split and on Challenging-60.

Writes:
  per_image_test.csv        one row per (method, image) with all metrics
  per_image_challenging.csv no-reference metrics only
  categories.csv            category + stats of each raw test image
  summary_test.csv / .md    mean +- std per method
  summary_by_category.csv   mean SSIM / UIQM per method per category
  summary_challenging.csv

    python scripts/evaluate.py --uieb /path/to/UIEB
"""
from pathlib import Path

import cv2
import pandas as pd


from common import tqdm, parser, get_split
from uie.data import categorize, list_images, load_rgb
from uie.metrics import all_metrics


def find_output(folder: Path, name: str):
    stem = Path(name).stem
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif"):
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def match_size(img, ref):
    if img.shape[:2] != ref.shape[:2]:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]),
                         interpolation=cv2.INTER_AREA)
    return img


def method_folders(work: Path):
    root = work / "outputs"
    if not root.exists():
        return []
    order = ["A_proposed", "A_tuned", "A_plus", "B_ancuti"]
    names = [p.name for p in root.iterdir() if p.is_dir()]
    return sorted(names, key=lambda m: (order.index(m) if m in order else 99, m))


def fmt_table(df, cols):
    g = df.groupby("method", sort=False)[cols]
    mean, std = g.mean(), g.std()
    out = mean.copy().astype(object)
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" if c != "PSNR" else f"{m:.2f} ± {s:.2f}"
                  for m, s in zip(mean[c], std[c])]
    return mean, out


def main():
    args = parser(__doc__).parse_args()
    split = get_split(args)
    w = args.work
    methods = ["Raw input"] + method_folders(w)

    # ---------------- test split (full + no reference) -------------------
    rows, cats = [], []
    for n in tqdm(split["test"], desc="test"):
        raw = load_rgb(args.uieb / "raw-890" / n, args.max_side)
        ref = load_rgb(args.uieb / "reference-890" / n, args.max_side)
        cat, stats = categorize(raw)
        cats.append(dict(image=n, category=cat, **stats))
        for m in methods:
            if m == "Raw input":
                out = raw
            else:
                p = find_output(w / "outputs" / m / "test", n)
                if p is None:
                    continue
                out = match_size(load_rgb(p), ref)
            rows.append(dict(method=m, image=n, category=cat,
                             **all_metrics(out, ref)))
    df = pd.DataFrame(rows)
    df.to_csv(w / "per_image_test.csv", index=False)
    pd.DataFrame(cats).to_csv(w / "categories.csv", index=False)

    cols = ["PSNR", "SSIM", "UIQM", "UCIQE"]
    mean, pretty = fmt_table(df, cols)
    mean.to_csv(w / "summary_test.csv")
    counts = df.groupby("method", sort=False).size().rename("n")
    (w / "summary_test.md").write_text(
        pretty.join(counts).to_markdown() + "\n")
    print("\nTEST SET (mean ± std)\n" + pretty.join(counts).to_string())

    bycat = (df.groupby(["category", "method"], sort=False)[["SSIM", "PSNR", "UIQM"]]
             .mean().unstack("method"))
    bycat.to_csv(w / "summary_by_category.csv")
    ncat = df[df.method == "Raw input"].category.value_counts()
    print("\nimages per category:\n" + ncat.to_string())

    # ---------------- Challenging-60 (no reference) ----------------------
    ch = args.uieb / "challenging-60"
    if ch.exists():
        rows = []
        for n in tqdm(list_images(ch), desc="challenging-60"):
            raw = load_rgb(ch / n, args.max_side)
            for m in methods:
                if m == "Raw input":
                    out = raw
                else:
                    p = find_output(w / "outputs" / m / "challenging", n)
                    if p is None:
                        continue
                    out = load_rgb(p)
                rows.append(dict(method=m, image=n, **all_metrics(out, None)))
        dc = pd.DataFrame(rows)
        dc.to_csv(w / "per_image_challenging.csv", index=False)
        cm, cp = fmt_table(dc, ["UIQM", "UCIQE"])
        cm.to_csv(w / "summary_challenging.csv")
        print("\nCHALLENGING-60 (mean ± std)\n" + cp.to_string())


if __name__ == "__main__":
    main()
