# Underwater Image Enhancement: Classical Pipeline vs Fusion vs Water-Net

Classical side of the project on the UIEB dataset. Everything runs on a
laptop CPU; no training.

| Method | What it is | Code |
|---|---|---|
| **A: sequential** | White balance → CLAHE (on V of HSV) → gamma. Exactly the pipeline in the proposal. Run with default parameters (`A_proposed`) and with parameters tuned on a validation split (`A_tuned`). | `uie/methods.py: method_a` |
| **A+: extended** | Red compensation → white balance → dehazing (DCP) → denoising (NLM) → CLAHE (V of HSV) → gamma → unsharp masking: one stage per row of the proposal's problem table. Which stages stay and their order are decided by `stage_study.py` on the validation split. | `uie/methods.py: method_a_plus` |
| **B: Ancuti fusion** | Ancuti et al., *Color Balance and Fusion for Underwater Image Enhancement*, IEEE TIP 2018. Red-channel compensation + gray-world WB, then multiscale (Laplacian pyramid) fusion of a gamma-corrected and a sharpened version, weighted by Laplacian contrast, saliency and saturation maps. | `uie/methods.py: method_b` |
| **C: Water-Net** | CNN (Li et al., TIP 2019). Not trained here: drop its outputs in `results/outputs/WaterNet/` and it is evaluated alongside A and B automatically. | — |

The story: **A** applies WB, contrast and gamma one after another with fixed
settings. **B** builds similar inputs but fuses them with *hand-crafted*
per-pixel weights. **C** fuses WB, histogram-equalised and gamma-corrected
inputs with *learned* per-pixel confidence maps. So the comparison is
sequential vs hand-crafted fusion vs learned fusion.

## Setup

```bash
pip install -r requirements.txt
```

Download UIEB (raw-890, reference-890, and challenging-60) from the
[UIEB project page](https://li-chongyi.github.io/proj_benchmark.html) and
arrange it as:

```
UIEB/
  raw-890/
  reference-890/
  challenging-60/     # optional but recommended
```

### If your UIEB is the Water-Net layout (input_train / gt_train / input_test / gt_test)

Convert it once (symlinks only, nothing is copied), then run with the
generated test list so the test set is exactly `input_test`:

```bash
# from classical/, with the dataset in ../data/UIEB_112
python scripts/prepare_data.py --src ../data/UIEB_112 --dst ../data/UIEB_112_flat
bash run_all.sh ../data/UIEB_112_flat ../data/UIEB_112_flat/test_list.txt
```

## Run everything

```bash
bash run_all.sh /path/to/UIEB
```

or step by step:

```bash
python scripts/tune.py     --uieb /path/to/UIEB   # grid search on validation split
python scripts/stage_study.py --uieb /path/to/UIEB # which extra stages help, order, tune A+
python scripts/enhance.py  --uieb /path/to/UIEB   # save enhanced images
python scripts/evaluate.py --uieb /path/to/UIEB   # metrics tables
python scripts/ablation.py --uieb /path/to/UIEB   # what each stage contributes
python scripts/figures.py  --uieb /path/to/UIEB   # all report figures
```

**Split.** The first script writes `results/split.json`: 90 test, 50
validation, the rest train (unused, since nothing is trained). Tuning only
sees validation images, so the test numbers are fair.
If you use pretrained Water-Net weights, pass the exact test images they
were *not* trained on with `--test-list test.txt` (one file name per line)
**on the first run**, so all methods are scored on the same images. To
change the split later, delete `results/split.json`.

## Adding Water-Net

1. Run Water-Net on the test images (and Challenging-60 if possible).
2. Save outputs with the same file stems as the raw images:
   `results/outputs/WaterNet/test/<name>.png`
   `results/outputs/WaterNet/challenging/<name>.png`
3. Optional, for the weight-map figure: save its three confidence maps as
   grayscale PNGs in `results/waternet_maps/<stem>_wb.png`, `_he.png`, `_gc.png`.
4. Re-run `evaluate.py` and `figures.py`. Any folder in `results/outputs/`
   is treated as a method.

## What you get (`results/`)

| File | Contents |
|---|---|
| `summary_test.md` / `.csv` | PSNR, SSIM, UIQM, UCIQE (mean ± std) per method on the test set |
| `summary_challenging.csv` | UIQM, UCIQE on Challenging-60 |
| `summary_by_category.csv` | SSIM / PSNR / UIQM per image category per method |
| `stage_study.md` | **which extra stages help, CLAHE colour space, order of operations, tuned A+** (validation split) |
| `ablation.md` / `.csv` | stage-removal ablations for A, A+ and B (test split) |
| `tuning_A.csv`, `tuning_B.csv`, `best_params.json` | parameter search |
| `categories.csv` | category and colour statistics of each test image |
| `runtime.csv` | seconds per image per method |
| `per_image_*.csv` | every metric for every image |
| `figures/fig1…fig8` | comparison grid, weight maps, metrics, per-category, tuning heatmap, A-vs-B scatter, failure cases, Challenging-60 |

## Notes for the report

**See `METHODS_AND_REFERENCES.md`** for why each stage exists, why it sits
where it does, the decision rules, report-ready wording, and full references.


- **References are not ground truth.** UIEB references were chosen by
  volunteers from the outputs of existing methods. PSNR/SSIM therefore
  measure agreement with those choices; UIQM/UCIQE (no-reference) are
  reported as an independent view, and are the only option on
  Challenging-60. Say this in the report.
- **Metric conventions.** All metrics are computed on 8-bit images.
  UIQM/UCIQE implementations differ slightly between papers, so compare
  numbers within your own table, not against values quoted elsewhere.
- **Categories** (`low-light`, `hazy`, `greenish`, `bluish`, `blue-green`,
  `mild`) come from simple rules on channel means and luminance
  (`uie/data.py: categorize`). Skim `categories.csv`; adjust thresholds if
  some labels look wrong.
- **Ablation** runs at a 512-pixel long side for speed, so its absolute
  numbers differ slightly from `summary_test`; compare rows within it.

### Suggested report structure

1. Problem (your proposal's table of degradations).
2. Methods A, B, C, with the weight-map figure (fig2) as the centrepiece:
   hand-crafted weights vs Water-Net's learned confidence maps.
3. Setup: split, tuning protocol (fig5), metrics and the reference caveat.
4. Results: summary table + fig3, Challenging-60, runtime.
5. Analysis: per-category (fig4), A vs B per image (fig6), ablation table,
   failure cases (fig7).
6. Conclusion: where classical methods are enough, and where learning helps.
