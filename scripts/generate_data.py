"""CLI entry point for generating scenario datasets without training models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    # Keep CLI imports simple by exposing `src/` as a top-level import root.
    sys.path.insert(0, str(SRC_ROOT))

from runner import generate_scenario_data, list_scenarios
from settings import ProjectPaths, RuntimeOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate datasets for IoTJ scenarios.")
    parser.add_argument("--scenario", type=str, help="Scenario name to generate.")
    parser.add_argument("--all-scenarios", action="store_true", help="Generate datasets for every registered scenario.")
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--seed", type=int, default=3407, help="Base random seed.")
    parser.add_argument("--regenerate-data", action="store_true", help="Force dataset regeneration.")
    parser.add_argument("--nclt-root", type=Path, default=REPO_ROOT.parent / "NCLT", help="Path to raw NCLT files.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list:
        for item in list_scenarios():
            print(f"{item['name']}: {item['title']}")
        return

    if not args.scenario and not args.all_scenarios:
        parser.error("Specify `--scenario` or `--all-scenarios`.")

    runtime = RuntimeOptions(seed=args.seed, regenerate_data=args.regenerate_data)
    paths = ProjectPaths(root=REPO_ROOT, raw_nclt_root=args.nclt_root.resolve())
    scenario_names = [item["name"] for item in list_scenarios()] if args.all_scenarios else [args.scenario]

    for scenario_name in scenario_names:
        generated_dirs = generate_scenario_data(scenario_name, paths, runtime)
        print(f"[generated] {scenario_name}")
        for directory in generated_dirs:
            print(f"  {directory}")


if __name__ == "__main__":
    main()

