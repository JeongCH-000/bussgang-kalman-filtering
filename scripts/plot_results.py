"""CLI entry point for turning saved CSV outputs into publication-style figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    # Keep CLI imports simple by exposing `src/` as a top-level import root.
    sys.path.insert(0, str(SRC_ROOT))

from plotting import plot_scenario_results
from runner import list_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot saved IoTJ experiment results.")
    parser.add_argument("--scenario", type=str, help="Scenario name to plot.")
    parser.add_argument("--all-scenarios", action="store_true", help="Plot every scenario with an existing CSV.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "results",
        help="Directory containing CSV results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "figures",
        help="Directory where figures will be written.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.scenario and not args.all_scenarios:
        parser.error("Specify `--scenario` or `--all-scenarios`.")

    if args.all_scenarios:
        scenario_names = [item["name"] for item in list_scenarios()]
    else:
        scenario_names = [args.scenario]

    for scenario_name in scenario_names:
        csv_path = args.results_dir / f"{scenario_name}.csv"
        if not csv_path.exists():
            print(f"[skip] Missing CSV: {csv_path}")
            continue
        output_path = plot_scenario_results(scenario_name, csv_path, args.output_dir)
        print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
