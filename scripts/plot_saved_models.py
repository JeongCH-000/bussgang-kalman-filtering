"""CLI entry point for evaluating legacy `model_saved` checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    # Keep CLI imports simple by exposing `src/` as a top-level import root.
    sys.path.insert(0, str(SRC_ROOT))

from model_saved import evaluate_model_saved_scenario
from runner import list_scenarios
from settings import ProjectPaths, RuntimeOptions, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate legacy model_saved checkpoints and plot the results.")
    parser.add_argument("--scenario", type=str, help="Scenario name to evaluate.")
    parser.add_argument("--all-scenarios", action="store_true", help="Evaluate every registered scenario.")
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--seed", type=int, default=3407, help="Base random seed.")
    parser.add_argument("--device", type=str, default="auto", help="`auto`, `cpu`, or `cuda`.")
    parser.add_argument("--regenerate-data", action="store_true", help="Force dataset regeneration.")
    parser.add_argument("--skip-missing", action="store_true", help="Skip missing model files instead of failing.")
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

    device = resolve_device(args.device)
    runtime = RuntimeOptions(
        seed=args.seed,
        device=args.device,
        regenerate_data=args.regenerate_data,
    )
    paths = ProjectPaths(root=REPO_ROOT, raw_nclt_root=args.nclt_root.resolve())
    scenario_names = [item["name"] for item in list_scenarios()] if args.all_scenarios else [args.scenario]

    print(f"Using device: {device}")
    print(f"model_saved: {paths.model_saved_dir}")

    for scenario_name in scenario_names:
        csv_path, figure_path, _ = evaluate_model_saved_scenario(
            scenario_name=scenario_name,
            paths=paths,
            runtime=runtime,
            device=device,
            strict=not args.skip_missing,
        )
        print(f"Saved results: {csv_path}")
        print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()

