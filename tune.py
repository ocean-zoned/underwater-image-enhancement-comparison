"""Grid-search the classical methods' parameters on the VALIDATION split.

Selection criterion: mean SSIM against references (PSNR reported too).
The test split is never touched here, so the final comparison stays fair.

    python scripts/tune.py --uieb /path/to/UIEB
"""
import itertools
import json

import numpy as np
import pandas as pd


from common import tqdm, parser, get_split
from uie.data import load_rgb
from uie.methods import method_a, method_b
from uie.metrics import psnr, ssim

GRID_A = dict(clip_limit=[1.0, 1.5, 2.0, 3.0, 4.0],
              gamma=[0.7, 0.85, 1.0, 1.15, 1.3],
              wb=["grayworld"])
GRID_B = dict(gamma=[0.8, 1.0, 1.3, 1.6, 2.0],
              sigma=[2.0, 3.0, 5.0])


def search(fn, grid, pairs, tag):
    keys = list(grid)
    rows = []
    for combo in tqdm(list(itertools.product(*grid.values())), desc=tag):
        params = dict(zip(keys, combo))
        s, p = [], []
        for raw, ref in pairs:
            out = fn(raw, **params)
            s.append(ssim(out, ref))
            p.append(psnr(out, ref))
        rows.append({**params, "SSIM": np.mean(s), "PSNR": np.mean(p)})
    df = pd.DataFrame(rows).sort_values("SSIM", ascending=False)
    best = {k: (v.item() if hasattr(v, "item") else v)
            for k, v in df.iloc[0][keys].items()}
    return df, best


def main():
    ap = parser(__doc__)
    ap.set_defaults(max_side=512)       # speed; parameters transfer to full res
    args = ap.parse_args()
    split = get_split(args)
    pairs = [(load_rgb(args.uieb / "raw-890" / n, args.max_side),
              load_rgb(args.uieb / "reference-890" / n, args.max_side))
             for n in split["val"]]
    print(f"tuning on {len(pairs)} validation images")

    df_a, best_a = search(method_a, GRID_A, pairs, "method A")
    df_b, best_b = search(method_b, GRID_B, pairs, "method B")

    args.work.mkdir(parents=True, exist_ok=True)
    df_a.to_csv(args.work / "tuning_A.csv", index=False)
    df_b.to_csv(args.work / "tuning_B.csv", index=False)
    (args.work / "best_params.json").write_text(
        json.dumps({"A": best_a, "B": best_b}, indent=1))
    print("best A:", best_a, "\nbest B:", best_b)


if __name__ == "__main__":
    main()
