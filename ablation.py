"""Ablation study on the test split: what does each stage contribute?

Method A variants: remove one stage at a time, single stages, and swapping
plain gray-world for red-compensated white balance.
Method A+ variants: remove each stage of the extended pipeline in turn.
Method B variants: no red compensation, one fusion input only, and
single-scale (naive) fusion instead of the multiscale pyramid.

    python scripts/ablation.py --uieb /path/to/UIEB
"""
import pandas as pd


from common import tqdm, parser, get_split, best_params
from uie.data import load_rgb
from uie.methods import STAGES_FULL, method_a, method_b
from uie.metrics import all_metrics


def plus_variants(bp):
    p = {"stages": list(STAGES_FULL), **bp.get("A_plus", {})}
    out = [("full A+: " + " → ".join(p["stages"]), p)]
    for st in p["stages"]:
        out.append((f"A+ without {st}",
                    {**p, "stages": [s for s in p["stages"] if s != st]}))
    return out


def variants(bp):
    a, b = bp.get("A", {}), bp.get("B", {})
    return [
        ("A", "full (WB + CLAHE + gamma)", method_a, a),
        ("A", "without WB", method_a, {**a, "use_wb": False}),
        ("A", "without CLAHE", method_a, {**a, "use_clahe": False}),
        ("A", "without gamma", method_a, {**a, "use_gamma": False}),
        ("A", "WB only", method_a, {**a, "use_clahe": False, "use_gamma": False}),
        ("A", "CLAHE only", method_a, {**a, "use_wb": False, "use_gamma": False}),
        ("A", "full, red-compensated WB", method_a, {**a, "wb": "compensated"}),
        *[("A+", name, method_a, prm) for name, prm in plus_variants(bp)],
        ("B", "full (Ancuti 2018)", method_b, b),
        ("B", "without red compensation", method_b, {**b, "red_comp": False}),
        ("B", "gamma input only", method_b, {**b, "inputs": "gamma"}),
        ("B", "sharpened input only", method_b, {**b, "inputs": "sharp"}),
        ("B", "single-scale fusion", method_b, {**b, "levels": 1}),
    ]


def main():
    ap = parser(__doc__)
    ap.set_defaults(max_side=512)
    args = ap.parse_args()
    split = get_split(args)
    vs = variants(best_params(args.work))
    rows = []
    for n in tqdm(split["test"], desc="ablation"):
        raw = load_rgb(args.uieb / "raw-890" / n, args.max_side)
        ref = load_rgb(args.uieb / "reference-890" / n, args.max_side)
        for fam, name, fn, params in vs:
            rows.append(dict(family=fam, variant=name,
                             **all_metrics(fn(raw, **params), ref)))
    df = pd.DataFrame(rows)
    summ = df.groupby(["family", "variant"], sort=False).mean(numeric_only=True)
    summ.to_csv(args.work / "ablation.csv")
    (args.work / "ablation.md").write_text(
        summ.round(3).reset_index().to_markdown(index=False) + "\n")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
