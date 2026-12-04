"""Image quality metrics.

Full-reference : PSNR, SSIM (against the UIEB reference images).
No-reference   : UIQM (Panetta et al., IEEE JOE 2016)
                 UCIQE (Yang & Sowmya, IEEE TIP 2015)

Why both: UIEB references were picked by volunteers from the outputs of
existing enhancement methods, so they are not true ground truth. The
no-reference metrics give an independent view and work on Challenging-60,
which has no references.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .methods import to_u8


def psnr(out: np.ndarray, ref: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(ref, out, data_range=1.0))


def ssim(out: np.ndarray, ref: np.ndarray) -> float:
    return float(structural_similarity(ref, out, channel_axis=-1,
                                       data_range=1.0))


# --------------------------------------------------------------------------
# UIQM = c1*UICM + c2*UISM + c3*UIConM
# --------------------------------------------------------------------------
def _trimmed_mean_var(x, a_l=0.1, a_r=0.1):
    x = np.sort(x.ravel())
    n = x.size
    lo, hi = int(np.ceil(a_l * n)), int(np.floor((1 - a_r) * n))
    t = x[lo:hi]
    mu = t.mean()
    return mu, ((t - mu) ** 2).mean()


def uicm(img255):
    r, g, b = img255[..., 0], img255[..., 1], img255[..., 2]
    rg = r - g
    yb = (r + g) / 2.0 - b
    mu_rg, var_rg = _trimmed_mean_var(rg)
    mu_yb, var_yb = _trimmed_mean_var(yb)
    return (-0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2)
            + 0.1586 * np.sqrt(var_rg + var_yb))


def _blocks(x, w):
    h, wd = x.shape
    k1, k2 = h // w, wd // w
    x = x[:k1 * w, :k2 * w]
    return x.reshape(k1, w, k2, w).swapaxes(1, 2).reshape(k1 * k2, w * w)


def _eme(x, w=8):
    blk = _blocks(x, w)
    mx, mn = blk.max(axis=1), blk.min(axis=1)
    valid = (mn > 0) & (mx > 0)
    ratio = np.ones_like(mx)
    ratio[valid] = mx[valid] / mn[valid]
    return 2.0 / blk.shape[0] * np.log(ratio).sum()


def uism(img255):
    total = 0.0
    for c, wgt in zip(range(3), (0.299, 0.587, 0.114)):
        ch = img255[..., c]
        sx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.hypot(sx, sy)
        edge = edge / (edge.max() + 1e-12)       # edge map in [0,1]
        total += wgt * _eme(edge * ch)
    return total


def uiconm(img255, w=8):
    gray = cv2.cvtColor(img255.astype(np.float32), cv2.COLOR_RGB2GRAY)
    blk = _blocks(gray, w)
    mx, mn = blk.max(axis=1), blk.min(axis=1)
    top, bot = mx - mn, mx + mn
    valid = (top > 0) & (bot > 0)
    r = top[valid] / bot[valid]
    return -1.0 / blk.shape[0] * np.sum(r * np.log(r))


def uiqm(img: np.ndarray) -> float:
    x = img.astype(np.float64) * 255.0
    return float(0.0282 * uicm(x) + 0.2953 * uism(x) + 3.5753 * uiconm(x))


# --------------------------------------------------------------------------
# UCIQE = c1*sigma_c + c2*con_l + c3*mu_s
# --------------------------------------------------------------------------
def uciqe(img: np.ndarray) -> float:
    lab = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2LAB).astype(np.float64)
    L = lab[..., 0] / 255.0
    a = (lab[..., 1] - 128.0) / 255.0
    b = (lab[..., 2] - 128.0) / 255.0
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    l_sorted = np.sort(L.ravel())
    n = l_sorted.size
    k = max(1, int(0.01 * n))
    con_l = l_sorted[-k:].mean() - l_sorted[:k].mean()
    sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + 1e-12)
    mu_s = sat.mean()
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def all_metrics(out: np.ndarray, ref: np.ndarray | None) -> dict:
    # Quantise to 8 bits first, exactly as if the image had been saved to
    # PNG. UIQM's block min/max terms are sensitive to tiny float values, so
    # this keeps in-memory (ablation) and on-disk (evaluate) numbers identical.
    out = np.round(np.clip(out, 0, 1) * 255.0) / 255.0
    m = dict(UIQM=uiqm(out), UCIQE=uciqe(out))
    if ref is not None:
        m["PSNR"] = psnr(out, ref)
        m["SSIM"] = ssim(out, ref)
    return m
