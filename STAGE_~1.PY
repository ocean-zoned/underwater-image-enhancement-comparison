"""Decide which extra stages help, in which order, and tune the extended
pipeline A+. Uses the VALIDATION split only (never the test set).

Run after tune.py:
    python scripts/stage_study.py --uieb /path/to/UIEB [--test-list ...]

Part 1  CLAHE colour space: RGB per-channel vs L of LAB vs V of HSV vs
        V+S of HSV, inside the proposed pipeline. Also reports how much the
        CLAHE step alone shifts hue (degrees, chroma-weighted).
Part 2  Stage contribution: add stages one at a time to the proposed
        pipeline (default strengths), then tune all strengths of the full
        pipeline and remove stages one at a time.
Part 3  Order: the default order against reasonable alternatives.
Part 4  Coordinate-descent tuning of A+ (kept stages, chosen order).

Decision rule (written down before seeing results):
  * a stage is KEPT if removing it from the full pipeline lowers mean
    validation SSIM, or lowers mean UIQM while SSIM moves by < 0.005;
  * an alternative order replaces the default only if (a) a published
    method uses that order, (b) it raises mean validation SSIM, and (c) the
    per-image improvement is significant (paired Wilcoxon test, p < 0.05).

Writes results/stage_study.md, results/stage_study_*.csv and adds
"A_plus" (stages + parameters) to results/best_params.json.
"""
import json

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import tqdm, parser, get_split, best_params
from uie.data import load_rgb
from uie.methods import (STAGES_FULL, STAGES_PROPOSED, apply_clahe,
                         method_a, white_balance)
from uie.metrics import all_metrics

SSIM_TOL = 0.005


def score(pairs, **params):
    rows = [all_metrics(method_a(raw, **params), ref) for raw, ref in pairs]
    return pd.DataFrame(rows).mean()


def hue_shift(before, after):
    """Chroma-weighted mean absolute hue change in degrees (CIELAB)."""
    def hue_chroma(x):
        lab = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2LAB)
        return np.arctan2(lab[..., 2], lab[..., 1]), np.hypot(lab[..., 1], lab[..., 2])
    h0, c0 = hue_chroma(before)
    h1, _ = hue_chroma(after)
    d = np.abs(np.angle(np.exp(1j * (h1 - h0))))
    return float(np.degrees((d * c0).sum() / (c0.sum() + 1e-9)))


def make_grid(stages):
    grid = {"clip_limit": [1.0, 1.5, 2.0, 3.0], "gamma": [0.8, 0.9, 1.0, 1.15]}
    if "dehaze" in stages:
        grid["omega"] = [0.3, 0.5, 0.65, 0.8, 0.95]
    if "denoise" in stages:
        grid["nlm_h"] = [1.0, 2.0, 3.0, 5.0]
    if "sharpen" in stages:
        grid["sharp_amount"] = [0.15, 0.3, 0.5, 0.8, 1.2]
    return grid


def coord_descent(pairs, params, sweeps, log, tag):
    """Tune one parameter at a time (others fixed), keep improvements."""
    best = score(pairs, **params).SSIM
    for rnd in range(sweeps):
        for k, values in make_grid(params["stages"]).items():
            for v in values:
                trial = {**params, k: v}
                s = score(pairs, **trial).SSIM
                log.append(dict(phase=tag, round=rnd, param=k, value=v, SSIM=s))
                if s > best + 1e-4:
                    best, params = s, trial
    return params, best


def table(rows):
    return pd.DataFrame(rows).set_index("variant")


def main():
    ap = parser(__doc__)
    ap.set_defaults(max_side=512)
    args = ap.parse_args()
    split = get_split(args)
    bp = best_params(args.work)
    base = {k: v for k, v in bp.get("A", {}).items() if k != "wb"}
    pairs = [(load_rgb(args.uieb / "raw-890" / n, args.max_side),
              load_rgb(args.uieb / "reference-890" / n, args.max_side))
             for n in tqdm(split["val"], desc="loading validation")]
    md = ["# Stage study (validation split, "
          f"{len(pairs)} images, long side {args.max_side}px)\n"]

    # ---------------- Part 1: CLAHE colour space -------------------------
    rows = []
    for name, kw in [("RGB, per channel", dict(clahe_space="rgb")),
                     ("L of CIELAB", dict(clahe_space="lab")),
                     ("V of HSV", dict(clahe_space="hsv")),
                     ("V and S of HSV", dict(clahe_space="hsv", clahe_sat=True))]:
        params = {**base, "stages": STAGES_PROPOSED, **kw}
        m = score(pairs, **params)
        hs = np.mean([hue_shift(wb, apply_clahe(wb, kw["clahe_space"],
                                                params.get("clip_limit", 2.0), 8,
                                                kw.get("clahe_sat", False)))
                      for wb in (white_balance(r) for r, _ in pairs)])
        rows.append(dict(variant=name, **m, hue_shift_deg=hs))
    t1 = table(rows)
    t1.to_csv(args.work / "stage_study_clahe_space.csv")
    md += ["## 1. CLAHE colour space (inside WB → CLAHE → gamma)\n",
           t1.round(3).to_markdown(), "\n"]
    print(t1.round(3).to_string())

    # ---------------- Part 2: stage contribution -------------------------
    rows = []
    cur = list(STAGES_PROPOSED)
    rows.append(dict(variant="proposed: " + " → ".join(cur),
                     **score(pairs, **base, stages=cur)))
    for st in ["redcomp", "dehaze", "denoise", "sharpen"]:
        cur = [s for s in STAGES_FULL if s in cur or s == st]
        rows.append(dict(variant=f"+ {st}", **score(pairs, **base, stages=cur)))
    t2a = table(rows)

    # Tune every stage's strength first, so a stage is not rejected just
    # because its default setting was too strong.
    log = []
    full_params, _ = coord_descent(
        pairs, {**base, "stages": list(STAGES_FULL)}, 1, log, "full")
    full = score(pairs, **full_params)
    rows, keep = [dict(variant="full A+ (strengths tuned)", **full)], []
    for st in STAGES_FULL:
        stages = [s for s in STAGES_FULL if s != st]
        m = score(pairs, **{**full_params, "stages": stages})
        d_ssim, d_uiqm = full.SSIM - m.SSIM, full.UIQM - m.UIQM
        helps = d_ssim > 0 or (d_uiqm > 0 and abs(d_ssim) < SSIM_TOL)
        if helps or st in STAGES_PROPOSED:     # proposed stages always stay
            keep.append(st)
        rows.append(dict(variant=f"without {st}", **m,
                         dSSIM_if_removed=-d_ssim, dUIQM_if_removed=-d_uiqm,
                         keep="yes" if helps else "no"))
    t2b = table(rows)
    pd.concat([t2a, t2b]).to_csv(args.work / "stage_study_stages.csv")
    md += ["## 2a. Adding stages one at a time\n", t2a.round(3).to_markdown(), "\n",
           "## 2b. Removing stages one at a time from the full pipeline "
           "(each stage's strength tuned first)\n",
           t2b.round(4).to_markdown(), "\n",
           f"**Kept stages:** {' → '.join(keep)}\n"]
    print(t2a.round(3).to_string(), "\n", t2b.round(4).to_string())

    # ---------------- Part 3: order ---------------------------------------
    def move(seq, st, before=None, after=None):
        if st not in seq:
            return None
        s = [x for x in seq if x != st]
        anchor = before or after
        if anchor not in s:
            return None
        i = s.index(anchor) + (0 if before else 1)
        return s[:i] + [st] + s[i:]

    # Each candidate order carries the reference that uses it (None = tested
    # for completeness only; such an order can never be chosen).
    first_cc = "redcomp" if "redcomp" in keep else "wb"
    candidates = {
        "default": (keep, "Ancuti et al. 2018 (colour first); He et al. 2011 / "
                          "Drews et al. 2013 (DCP needs red); Zuiderveld 1994 "
                          "(denoise before CLAHE); Hitam et al. 2013 (CLAHE on V)"),
        "dehaze before colour correction": (
            move(keep, "dehaze", before=first_cc),
            "Chiang & Chen 2012 (dehaze, then wavelength compensation)"),
        "CLAHE before colour correction": (
            move(keep, "clahe", before=keep[0]),
            "Hitam et al. 2013 (CLAHE on the raw image)"),
        "denoise at the end": (move(keep, "denoise", after=keep[-1]), None),
        "gamma before CLAHE": (move(keep, "gamma", before="clahe"), None),
        "sharpen before CLAHE": (move(keep, "sharpen", before="clahe"), None),
    }
    rows, orders, per_img = [], {}, {}
    for name, (seq, ref) in candidates.items():
        if not seq or (name != "default" and seq == keep):
            continue
        orders[name] = seq
        outs = [method_a(raw, **{**full_params, "stages": seq}) for raw, _ in pairs]
        per = pd.DataFrame([all_metrics(o, r) for o, (_, r) in zip(outs, pairs)])
        per_img[name] = per.SSIM.values
        rows.append(dict(variant=name, order=" → ".join(seq), **per.mean(),
                         reference=ref or "none (not eligible)"))
    t3 = table(rows)
    # Significance against the default: paired Wilcoxon signed-rank test.
    pvals = {}
    for name in orders:
        if name == "default":
            continue
        d = per_img[name] - per_img["default"]
        pvals[name] = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    t3["p_vs_default"] = [pvals.get(n, np.nan) for n in t3.index]
    t3.to_csv(args.work / "stage_study_order.csv")
    chosen, why = keep, "default kept: no referenced alternative is significantly better"
    eligible = [n for n in orders if n != "default" and candidates[n][1]
                and t3.SSIM[n] > t3.SSIM["default"] and pvals[n] < 0.05]
    if eligible:
        best_name = max(eligible, key=lambda n: t3.SSIM[n])
        chosen = orders[best_name]
        why = (f"'{best_name}' is better (SSIM +"
               f"{t3.SSIM[best_name] - t3.SSIM['default']:.4f}, "
               f"p = {pvals[best_name]:.3g}) and is backed by "
               f"{candidates[best_name][1]}")
    md += ["## 3. Order of operations\n", t3.round(3).to_markdown(), "\n",
           f"**Chosen order:** {' → '.join(chosen)}  \n_{why}_\n"]
    print(t3.round(3).to_string())

    # ---------------- Part 4: tune A+ -------------------------------------
    start = {k: v for k, v in full_params.items()}
    start["stages"] = list(chosen)
    params, best = coord_descent(pairs, start, 2, log, "final")
    pd.DataFrame(log).to_csv(args.work / "stage_study_tuning.csv", index=False)
    params = {k: v for k, v in params.items()
              if k in ("stages", *make_grid(chosen).keys())}
    params["stages"] = list(params["stages"])
    md += ["## 4. Tuned A+ parameters (coordinate descent on validation SSIM)\n",
           "```\n" + json.dumps(params, indent=1) + "\n```\n",
           f"validation SSIM: {best:.4f}\n"]

    allbp = json.loads((args.work / "best_params.json").read_text()) \
        if (args.work / "best_params.json").exists() else {}
    allbp["A_plus"] = params
    (args.work / "best_params.json").write_text(json.dumps(allbp, indent=1))
    (args.work / "stage_study.md").write_text("\n".join(md))
    print("\nA+ :", params)


if __name__ == "__main__":
    main()
