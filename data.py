"""UIEB loading, splits and image categorisation.

Expected layout (as downloaded from the UIEB project page):

    UIEB/
      raw-890/          890 raw underwater images
      reference-890/    matching reference images (same file names)
      challenging-60/   60 images without references (optional)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from .methods import to_float

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[str]:
    return sorted(p.name for p in Path(folder).iterdir()
                  if p.suffix.lower() in IMG_EXT)


def load_rgb(path: Path, max_side: int | None = None) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if max_side:
        h, w = bgr.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (round(w * s), round(h * s)),
                             interpolation=cv2.INTER_AREA)
    return to_float(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def save_rgb(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))


def make_split(root: Path, n_test: int = 90, n_val: int = 50,
               seed: int = 0, test_list: Path | None = None) -> dict:
    """Train / val / test split over raw-890.

    If test_list is given (one file name per line, e.g. the test set the
    Water-Net weights were evaluated on), it is used as the test set so the
    classical and CNN numbers are on exactly the same images.
    """
    names = list_images(Path(root) / "raw-890")
    if test_list:
        test = [l.strip() for l in Path(test_list).read_text().splitlines()
                if l.strip()]
        missing = set(test) - set(names)
        if missing:
            raise ValueError(f"{len(missing)} test names not in raw-890, "
                             f"e.g. {sorted(missing)[:3]}")
        rest = [n for n in names if n not in set(test)]
        rng = random.Random(seed)
        rng.shuffle(rest)
    else:
        rng = random.Random(seed)
        shuffled = names[:]
        rng.shuffle(shuffled)
        test, rest = sorted(shuffled[:n_test]), shuffled[n_test:]
    val = sorted(rest[:n_val])
    train = sorted(rest[n_val:])
    return dict(train=train, val=val, test=sorted(test))


def load_or_make_split(root: Path, out: Path, **kw) -> dict:
    out = Path(out)
    if out.exists():
        return json.loads(out.read_text())
    split = make_split(root, **kw)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    return split


# --------------------------------------------------------------------------
# Categorisation of raw images by dominant degradation
# --------------------------------------------------------------------------
CATEGORIES = ["low-light", "hazy", "greenish", "bluish", "blue-green", "mild"]


def image_stats(img: np.ndarray) -> dict:
    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32) / 255.0
    r, g, b = (img[..., c].mean() for c in range(3))
    return dict(mean_r=float(r), mean_g=float(g), mean_b=float(b),
                lum_mean=float(L.mean()), lum_std=float(L.std()))


def categorize(img: np.ndarray, thr: dict | None = None) -> tuple[str, dict]:
    """Assign one primary category with simple, explainable rules.

    Priority: low-light > hazy > colour cast (greenish / bluish) > mild.
    Thresholds are deliberately simple; inspect results/categories.csv and
    adjust if a few images look mis-labelled.
    """
    t = dict(dark=0.25, haze_std=0.10, cast=0.05)
    if thr:
        t.update(thr)
    s = image_stats(img)
    if s["lum_mean"] < t["dark"]:
        cat = "low-light"
    elif s["lum_std"] < t["haze_std"]:
        cat = "hazy"
    elif s["mean_g"] - s["mean_b"] > t["cast"] and s["mean_g"] > s["mean_r"]:
        cat = "greenish"
    elif s["mean_b"] - s["mean_g"] > t["cast"] and s["mean_b"] > s["mean_r"]:
        cat = "bluish"
    elif max(s["mean_g"], s["mean_b"]) - s["mean_r"] > t["cast"]:
        cat = "blue-green"
    else:
        cat = "mild"
    return cat, s
