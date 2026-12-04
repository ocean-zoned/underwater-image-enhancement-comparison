"""Shared CLI arguments and paths for all scripts."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uie.data import load_or_make_split  # noqa: E402
from uie.methods import STAGES_FULL  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--uieb", type=Path, required=True,
                   help="UIEB root containing raw-890/ and reference-890/")
    p.add_argument("--work", type=Path, default=ROOT / "results",
                   help="where outputs, tables and figures are written")
    p.add_argument("--test-list", type=Path, default=None,
                   help="optional txt of test file names (e.g. Water-Net's)")
    p.add_argument("--max-side", type=int, default=None,
                   help="resize images so the longer side is at most this")
    return p


def get_split(args) -> dict:
    return load_or_make_split(args.uieb, args.work / "split.json",
                              test_list=args.test_list)


def best_params(work: Path) -> dict:
    f = work / "best_params.json"
    if f.exists():
        return json.loads(f.read_text())
    print("! no best_params.json yet - using defaults (run tune.py first)")
    return {"A": {}, "B": {}}


def method_configs(work: Path) -> dict:
    """Method name -> (function name, params). Order = order in tables."""
    bp = best_params(work)
    return {
        "A_proposed": ("method_a", {}),                 # defaults, as proposed
        "A_tuned": ("method_a", bp.get("A", {})),
        "A_plus": ("method_a", {"stages": list(STAGES_FULL),
                                **bp.get("A_plus", {})}),
        "B_ancuti": ("method_b", bp.get("B", {})),
    }


try:
    from tqdm import tqdm  # noqa: F401
except ImportError:          # progress bars are optional
    def tqdm(it, desc=None, **kw):
        it = list(it)
        if desc:
            print(f"{desc}: {len(it)} items")
        return it
