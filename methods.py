"""Classical underwater image enhancement methods.

All functions take and return float32 RGB images in [0, 1], shape (H, W, 3).

Method A  - the sequential pipeline from the proposal:
            white balance -> CLAHE (on V of HSV) -> gamma correction.
Method A+ - extended pipeline covering every row of the problem table:
            red compensation -> white balance -> dehazing (DCP) ->
            denoising (NLM) -> CLAHE (V of HSV) -> gamma -> unsharp mask.
Method B  - Ancuti et al., "Color Balance and Fusion for Underwater Image
            Enhancement", IEEE TIP 27(1), 2018:
            red-channel compensation + gray-world WB, then multiscale fusion
            of a gamma-corrected and a sharpened version using Laplacian
            contrast, saliency and saturation weight maps.
"""
from __future__ import annotations

import cv2
import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------
def to_float(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.astype(np.float32) / 255.0


def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale each channel so its mean matches the
    mean of all channels."""
    means = img.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    return np.clip(img * (gray / (means + EPS)), 0.0, 1.0)


def compensate_red(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Red-channel compensation (Ancuti 2018, Eq. 4).

    I_rc = I_r + alpha * (mean(I_g) - mean(I_r)) * (1 - I_r) * I_g

    The green channel is relatively well preserved underwater, so a fraction
    of it is transferred to the red channel, mostly where red is weak.
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    r_c = r + alpha * (g.mean() - r.mean()) * (1.0 - r) * g
    out = np.stack([r_c, g, b], axis=-1)
    return np.clip(out, 0.0, 1.0)


def compensate_blue(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Optional blue compensation (Ancuti 2018, Eq. 5) for turbid / greenish
    water where blue is also strongly attenuated."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    b_c = b + alpha * (g.mean() - b.mean()) * (1.0 - b) * g
    return np.clip(np.stack([r, g, b_c], axis=-1), 0.0, 1.0)


def white_balance(img: np.ndarray, mode: str = "grayworld",
                  alpha: float = 1.0) -> np.ndarray:
    """mode: 'none' | 'grayworld' | 'compensated' (red comp. + gray world)."""
    if mode == "none":
        return img
    if mode == "grayworld":
        return gray_world(img)
    if mode == "compensated":
        return gray_world(compensate_red(img, alpha))
    raise ValueError(f"unknown white-balance mode: {mode}")


def clahe_lab(img: np.ndarray, clip_limit: float = 2.0,
              tile: int = 8) -> np.ndarray:
    """CLAHE on the L channel of CIELAB only, so colours are not shifted."""
    lab = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return to_float(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def gamma_correct(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """out = in ** gamma. gamma < 1 brightens, gamma > 1 darkens."""
    return np.power(np.clip(img, 0.0, 1.0), gamma).astype(np.float32)


def normalized_unsharp(img: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Normalized unsharp masking (Ancuti 2018, Eq. 6):
    S = (I + N{I - G*I}) / 2, with N a per-channel linear stretch."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    detail = img - blur
    lo = detail.reshape(-1, 3).min(axis=0)
    hi = detail.reshape(-1, 3).max(axis=0)
    detail_n = (detail - lo) / (hi - lo + EPS)
    return np.clip((img + detail_n) / 2.0, 0.0, 1.0)


# --------------------------------------------------------------------------
# Extra stages (from the proposal's problem table)
# --------------------------------------------------------------------------
def clahe_hsv(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8,
              saturation: bool = False) -> np.ndarray:
    """CLAHE on the V (value) channel of HSV; optionally also on S.

    Hitam et al. (ICCAT 2013) apply CLAHE to the V and S components of HSV
    for underwater images. Working on V only changes brightness/contrast
    and leaves hue untouched, so the colour correction done earlier in the
    pipeline is not undone.
    """
    hsv = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2HSV)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    hsv[..., 2] = clahe.apply(hsv[..., 2])
    if saturation:
        hsv[..., 1] = clahe.apply(hsv[..., 1])
    return to_float(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def clahe_rgb(img: np.ndarray, clip_limit: float = 2.0,
              tile: int = 8) -> np.ndarray:
    """CLAHE on R, G and B separately. Included only as a baseline to show
    why a luminance/value channel is preferred: per-channel equalisation
    changes channel ratios and therefore hue."""
    u8 = to_u8(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return to_float(np.stack([clahe.apply(u8[..., c]) for c in range(3)], -1))


def apply_clahe(img, space="hsv", clip_limit=2.0, tile=8, saturation=False):
    if space == "hsv":
        return clahe_hsv(img, clip_limit, tile, saturation)
    if space == "lab":
        return clahe_lab(img, clip_limit, tile)
    if space == "rgb":
        return clahe_rgb(img, clip_limit, tile)
    raise ValueError(f"unknown CLAHE space: {space}")


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 40,
                  eps: float = 1e-3) -> np.ndarray:
    """Grey-guide guided filter (He, Sun & Tang, TPAMI 2013)."""
    mg, ms = _box(guide, r), _box(src, r)
    cov = _box(guide * src, r) - mg * ms
    var = _box(guide * guide, r) - mg * mg
    a = cov / (var + eps)
    b = ms - a * mg
    return _box(a, r) * guide + _box(b, r)


def dehaze_dcp(img: np.ndarray, omega: float = 0.8, patch: int = 15,
               t0: float = 0.1) -> np.ndarray:
    """Dark Channel Prior dehazing (He, Sun & Tang, CVPR 2009 / TPAMI 2011),
    with guided-filter refinement of the transmission map.

    Underwater, the raw red channel is strongly attenuated, so the dark
    channel is low everywhere (near 0 in strongly tinted images) and DCP
    underestimates the haze. This is why the
    underwater variant UDCP (Drews et al., ICCV-W 2013) drops the red
    channel. Here DCP is applied AFTER red compensation and white balance,
    where the red channel has been restored, so plain DCP can be used.
    omega < 1 keeps a little haze for a natural look (He et al. use 0.95).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(img.min(axis=2), kernel)
    # atmospheric (background) light: brightest pixels among the top 0.1 %
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = img.reshape(-1, 3)[idx].max(axis=0)
    A = np.maximum(A, 0.05)
    norm_dark = cv2.erode((img / A).min(axis=2), kernel)
    t = 1.0 - omega * norm_dark
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    t = guided_filter(gray, t.astype(np.float32), r=max(8, patch * 2), eps=1e-3)
    t = np.maximum(t, t0)[..., None]
    return np.clip((img - A) / t + A, 0.0, 1.0).astype(np.float32)


def denoise_nlm(img: np.ndarray, h: float = 3.0) -> np.ndarray:
    """Non-local means denoising (Buades, Coll & Morel, CVPR 2005),
    OpenCV fast colour implementation. Small h = gentle."""
    if h <= 0:
        return img
    out = cv2.fastNlMeansDenoisingColored(to_u8(img), None, h, h, 5, 15)
    return to_float(out)


def unsharp_mask(img: np.ndarray, amount: float = 0.5,
                 sigma: float = 2.0) -> np.ndarray:
    """Classic unsharp masking: I + amount * (I - Gaussian(I)).
    Recovers edges softened by forward scattering."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# Method A: sequential pipeline
# --------------------------------------------------------------------------
# Order of the extended pipeline (A+) and the reason for each position:
#   redcomp  before WB   - gray-world fails when red is nearly empty
#                          (Ancuti et al. 2018)
#   wb                   - colour correction first, then contrast
#                          (Ancuti 2012/2018; Iqbal et al. 2007/2010;
#                          Ghani & Isa 2014)
#   dehaze   after WB    - DCP needs a non-empty red channel (He 2011,
#                          Drews 2013)
#   denoise  before CLAHE/sharpen - both amplify noise (Zuiderveld 1994
#                          introduced the clip limit for exactly this)
#   clahe    on V of HSV - Hitam et al. 2013
#   gamma                - global brightness after local contrast
#   sharpen  last        - restores detail without sharpening noise
STAGES_PROPOSED = ("wb", "clahe", "gamma")
STAGES_FULL = ("redcomp", "wb", "dehaze", "denoise", "clahe", "gamma",
               "sharpen")

DEFAULT_A = dict(stages=STAGES_PROPOSED, wb="grayworld", alpha=1.0,
                 clahe_space="hsv", clahe_sat=False, clip_limit=2.0, tile=8,
                 gamma=1.0, omega=0.8, patch=15, nlm_h=3.0,
                 sharp_amount=0.5, sharp_sigma=2.0,
                 use_wb=True, use_clahe=True, use_gamma=True)


def run_stage(name: str, img: np.ndarray, p: dict) -> np.ndarray:
    if name == "redcomp":
        return compensate_red(img, p["alpha"])
    if name == "wb":
        return white_balance(img, p["wb"], p["alpha"])
    if name == "dehaze":
        return dehaze_dcp(img, p["omega"], p["patch"])
    if name == "denoise":
        return denoise_nlm(img, p["nlm_h"])
    if name == "clahe":
        return apply_clahe(img, p["clahe_space"], p["clip_limit"], p["tile"],
                           p["clahe_sat"])
    if name == "gamma":
        return gamma_correct(img, p["gamma"])
    if name == "sharpen":
        return unsharp_mask(img, p["sharp_amount"], p["sharp_sigma"])
    raise ValueError(f"unknown stage: {name}")


def method_a(img: np.ndarray, **params) -> np.ndarray:
    """Sequential pipeline. `stages` gives the order; the use_* flags are
    kept so older ablation configs still work."""
    p = {**DEFAULT_A, **params}
    stages = list(p["stages"])
    for flag, st in (("use_wb", "wb"), ("use_clahe", "clahe"),
                     ("use_gamma", "gamma")):
        if not p[flag] and st in stages:
            stages.remove(st)
    out = img
    for st in stages:
        out = run_stage(st, out, p)
    return out


def method_a_plus(img: np.ndarray, **params) -> np.ndarray:
    """Extended pipeline A+: all stages from the problem table."""
    return method_a(img, **{"stages": STAGES_FULL, **params})


# --------------------------------------------------------------------------
# Method B: Ancuti et al. 2018 colour balance + multiscale fusion
# --------------------------------------------------------------------------
DEFAULT_B = dict(alpha=1.0, red_comp=True, blue_comp=False, gamma=1.3,
                 sigma=3.0, levels=None, delta=0.1, inputs="both")


def _luminance(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[..., 0] + 0.587 * img[..., 1]
            + 0.114 * img[..., 2]).astype(np.float32)


def weight_laplacian(img: np.ndarray) -> np.ndarray:
    """Global contrast: absolute Laplacian of luminance."""
    return np.abs(cv2.Laplacian(_luminance(img), cv2.CV_32F, ksize=3))


def weight_saliency(img: np.ndarray) -> np.ndarray:
    """Frequency-tuned saliency (Achanta et al. 2009), as used by Ancuti."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur.astype(np.float32), cv2.COLOR_RGB2LAB)
    mean = lab.reshape(-1, 3).mean(axis=0)
    return np.linalg.norm(lab - mean, axis=-1).astype(np.float32)


def weight_saturation(img: np.ndarray) -> np.ndarray:
    """Deviation of R, G, B from luminance at each pixel."""
    lum = _luminance(img)[..., None]
    return np.sqrt(((img - lum) ** 2).mean(axis=-1)).astype(np.float32)


def _gaussian_pyramid(x, levels):
    pyr = [x]
    for _ in range(levels - 1):
        x = cv2.pyrDown(x)
        pyr.append(x)
    return pyr


def _laplacian_pyramid(x, levels):
    g = _gaussian_pyramid(x, levels)
    pyr = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        pyr.append(g[i] - up)
    pyr.append(g[-1])
    return pyr


def _collapse(pyr):
    x = pyr[-1]
    for lev in reversed(pyr[:-1]):
        x = cv2.pyrUp(x, dstsize=(lev.shape[1], lev.shape[0])) + lev
    return x


def ancuti_inputs_and_weights(img: np.ndarray, **params):
    """Returns (wb_image, [input1, input2], [norm_w1, norm_w2], raw_weights).

    raw_weights is a dict per input with the three individual maps, useful
    for visualising how the method decides what to keep.
    """
    p = {**DEFAULT_B, **params}
    wb = compensate_red(img, p["alpha"]) if p["red_comp"] else img
    if p["blue_comp"]:
        wb = compensate_blue(wb, p["alpha"])
    wb = gray_world(wb)

    in1 = gamma_correct(wb, p["gamma"])           # contrast / brightness
    in2 = normalized_unsharp(wb, p["sigma"])      # detail / edges
    inputs = {"both": [in1, in2], "gamma": [in1], "sharp": [in2]}[p["inputs"]]

    raw, aggregated = [], []
    for x in inputs:
        maps = dict(laplacian=weight_laplacian(x),
                    saliency=weight_saliency(x),
                    saturation=weight_saturation(x))
        # Normalise each map to [0,1] so no single cue dominates by scale.
        maps = {k: v / (v.max() + EPS) for k, v in maps.items()}
        raw.append(maps)
        aggregated.append(maps["laplacian"] + maps["saliency"]
                          + maps["saturation"])

    k, delta = len(inputs), p["delta"]
    total = sum(aggregated)
    norm = [(w + delta) / (total + k * delta) for w in aggregated]
    return wb, inputs, norm, raw


def method_b(img: np.ndarray, return_details: bool = False, **params):
    p = {**DEFAULT_B, **params}
    wb, inputs, weights, raw = ancuti_inputs_and_weights(img, **p)

    levels = p["levels"]
    if levels is None:
        levels = max(1, int(np.floor(np.log2(min(img.shape[:2]) / 8))))
        levels = min(levels, 7)

    fused = None
    for x, w in zip(inputs, weights):
        lp = _laplacian_pyramid(x.astype(np.float32), levels)
        gp = _gaussian_pyramid(w.astype(np.float32), levels)
        contrib = [l * g[..., None] for l, g in zip(lp, gp)]
        fused = contrib if fused is None else [a + b for a, b in zip(fused, contrib)]
    out = np.clip(_collapse(fused), 0.0, 1.0).astype(np.float32)

    if return_details:
        return out, dict(wb=wb, inputs=inputs, weights=weights, raw=raw)
    return out


METHODS = {"A_sequential": method_a, "A_plus": method_a_plus,
           "B_ancuti_fusion": method_b}
