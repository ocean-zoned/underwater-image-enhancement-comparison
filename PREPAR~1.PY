"""Convert the Water-Net style UIEB layout into the layout the scripts use.

Source layout (already split):
    UIEB/input_train/  UIEB/gt_train/     raw + reference, training images
    UIEB/input_test/   UIEB/gt_test/      raw + reference, test images
    (input_wb_*, input_ce_*, input_gc_* are Water-Net's inputs; not needed here)

Creates (with symlinks, so no image is copied):
    <dst>/raw-890/        all raw images
    <dst>/reference-890/  matching references, under the raw image's name
    <dst>/test_list.txt   the names from input_test

In the Water-Net layout train and test reuse the same names (1_img_.jpg ...),
so train images get a "train_" prefix. Test images keep their own names, so
Water-Net's test outputs match them without renaming.

Then run the other scripts with:
    --uieb <dst> --test-list <dst>/test_list.txt

    python scripts/prepare_data.py --src ../data/UIEB_112 --dst ../data/UIEB_112_flat
"""
import argparse
import os
import shutil
from pathlib import Path

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def by_stem(folder: Path) -> dict:
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in EXT}


def link(src: Path, dst: Path, copy: bool):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--copy", action="store_true",
                    help="copy files instead of symlinking (e.g. on Windows)")
    args = ap.parse_args()

    raw_dir, ref_dir = args.dst / "raw-890", args.dst / "reference-890"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    seen, test_names = set(), []
    for split in ("train", "test"):
        inputs = by_stem(args.src / f"input_{split}")
        gts = by_stem(args.src / f"gt_{split}")
        missing = sorted(set(inputs) - set(gts))
        if missing:
            print(f"! {len(missing)} {split} images have no reference, skipped "
                  f"(e.g. {missing[:3]})")
        prefix = "train_" if split == "train" else ""
        for stem, p in sorted(inputs.items()):
            if stem not in gts:
                continue
            name = prefix + p.name
            if name in seen:
                raise SystemExit(f"duplicate image name: {name}")
            seen.add(name)
            link(p, raw_dir / name, args.copy)
            link(gts[stem], ref_dir / name, args.copy)   # same name as raw
            if split == "test":
                test_names.append(name)
        print(f"{split}: {sum(1 for s in inputs if s in gts)} pairs")

    (args.dst / "test_list.txt").write_text("\n".join(test_names) + "\n")
    print(f"\nwrote {args.dst}  ({len(seen)} images, {len(test_names)} test)")
    print(f"next: bash run_all.sh {args.dst} {args.dst / 'test_list.txt'}")


if __name__ == "__main__":
    main()
