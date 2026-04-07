"""CLI entry point for exporting the paper's single-ADC Lorenz path panels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    # Keep CLI imports simple by exposing `src/` as a top-level import root.
    sys.path.insert(0, str(SRC_ROOT))

from plotting import save_lorenz_paper_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Save Lorenz attractor paper-style path figures.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "results" / "lorenz_overview.csv",
        help="CSV results file for the single-ADC Lorenz overview scenario.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "figures" / "lorenz_paths_single_adc",
        help="Directory for individual panel images.",
    )
    parser.add_argument(
        "--composite-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "figures" / "lorenz_paths_single_adc.png",
        help="Output file for the combined paper-style figure.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for reevaluating trajectory checkpoints.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    saved_paths = save_lorenz_paper_paths(args.csv_path, args.output_dir, args.composite_path, args.device)
    for path in saved_paths:
        print(f"Saved figure: {path}")


if __name__ == "__main__":
    main()
