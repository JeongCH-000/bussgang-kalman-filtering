"""CLI entry point for dataset generation, training, and evaluation runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    # Allow simple imports like `from runner import ...` when executing scripts directly.
    sys.path.insert(0, str(SRC_ROOT))

from runner import generate_scenario_data, list_scenarios, run_scenario
from settings import ProjectPaths, RuntimeOptions, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run reproducible IoTJ Bussgang/Kalman experiments.")
    parser.add_argument("--scenario", type=str, help="Scenario name to run.")
    parser.add_argument("--all-scenarios", action="store_true", help="Run every registered scenario.")
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--train", action="store_true", help="Train trainable models.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate models and write CSV results.")
    parser.add_argument("--generate-only", action="store_true", help="Only generate datasets required by the scenario.")
    parser.add_argument("--seed", type=int, default=3407, help="Base random seed.")
    parser.add_argument("--device", type=str, default="auto", help="`auto`, `cpu`, or `cuda`.")
    parser.add_argument("--regenerate-data", action="store_true", help="Force dataset regeneration.")
    parser.add_argument("--force-train", action="store_true", help="Retrain even if checkpoints already exist.")
    parser.add_argument("--nclt-root", type=Path, default=REPO_ROOT.parent / "NCLT", help="Path to raw NCLT files.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list:
        for item in list_scenarios():
            print(f"{item['name']}: {item['title']}")
            print(f"  origin: {item['origin']}")
            print(f"  {item['description']}")
        return

    if not args.scenario and not args.all_scenarios:
        parser.error("Specify `--scenario` or `--all-scenarios`.")

    if args.generate_only and (args.train or args.evaluate):
        parser.error("`--generate-only` cannot be combined with `--train` or `--evaluate`.")

    run_train = args.train or not args.evaluate
    run_evaluate = args.evaluate or not args.train
    if args.generate_only:
        run_train = False
        run_evaluate = False

    device = resolve_device(args.device)
    runtime = RuntimeOptions(
        seed=args.seed,
        device=args.device,
        regenerate_data=args.regenerate_data,
        force_train=args.force_train,
    )
    paths = ProjectPaths(root=REPO_ROOT, raw_nclt_root=args.nclt_root.resolve())

    if args.all_scenarios:
        scenario_names = [item["name"] for item in list_scenarios()]
    else:
        scenario_names = [args.scenario]

    print(f"Using device: {device}")
    print(f"NCLT root: {paths.raw_nclt_root}")

    for scenario_name in scenario_names:
        if args.generate_only:
            generated_dirs = generate_scenario_data(
                scenario_name=scenario_name,
                paths=paths,
                runtime=runtime,
            )
            print(f"[generated] {scenario_name}")
            for directory in generated_dirs:
                print(f"  {directory}")
            continue
        run_scenario(
            scenario_name=scenario_name,
            paths=paths,
            runtime=runtime,
            device=device,
            train=run_train,
            evaluate=run_evaluate,
        )


if __name__ == "__main__":
    main()
