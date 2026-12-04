"""Run every classical method on the test split (and Challenging-60 if present)
and save the enhanced images.

    results/outputs/<method>/test/<name>.png
    results/outputs/<method>/challenging/<name>.png

To include Water-Net (or any other method) in the evaluation, put its
outputs in the same layout, e.g. results/outputs/WaterNet/test/<name>.png.
File names must match the raw images (extension may differ).

    python scripts/enhance.py --uieb /path/to/UIEB
"""
import time
from pathlib import Path

import pandas as pd


from common import tqdm, parser, get_split, method_configs
from uie import methods as M
from uie.data import list_images, load_rgb, save_rgb


def main():
    args = parser(__doc__).parse_args()
    split = get_split(args)
    sets = {"test": (args.uieb / "raw-890", split["test"])}
    ch = args.uieb / "challenging-60"
    if ch.exists():
        sets["challenging"] = (ch, list_images(ch))

    timing = []
    for mname, (fname, params) in method_configs(args.work).items():
        fn = getattr(M, fname)
        for sname, (folder, names) in sets.items():
            out_dir = args.work / "outputs" / mname / sname
            total = 0.0
            for n in tqdm(names, desc=f"{mname}/{sname}"):
                img = load_rgb(folder / n, args.max_side)
                t0 = time.perf_counter()
                out = fn(img, **params)
                total += time.perf_counter() - t0
                save_rgb(out_dir / (Path(n).stem + ".png"), out)
            timing.append(dict(method=mname, set=sname,
                               sec_per_image=total / max(1, len(names))))
    pd.DataFrame(timing).to_csv(args.work / "runtime.csv", index=False)
    print(pd.DataFrame(timing).to_string(index=False))


if __name__ == "__main__":
    main()
