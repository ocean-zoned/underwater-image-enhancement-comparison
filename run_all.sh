#!/usr/bin/env bash
# Usage: bash run_all.sh /path/to/UIEB [path/to/test_list.txt]
set -e
UIEB="$1"; EXTRA=""
[ -n "$2" ] && EXTRA="--test-list $2"
python scripts/tune.py     --uieb "$UIEB" $EXTRA
python scripts/stage_study.py --uieb "$UIEB" $EXTRA
python scripts/enhance.py  --uieb "$UIEB" $EXTRA
python scripts/evaluate.py --uieb "$UIEB" $EXTRA
python scripts/ablation.py --uieb "$UIEB" $EXTRA
python scripts/figures.py  --uieb "$UIEB" $EXTRA
echo "Done. Tables and figures are in results/"
