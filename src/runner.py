"""Scenario orchestration for data generation, training, evaluation, and CSV export."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from catalog import ExperimentGroup, FilterTask, Scenario, get_scenarios
from data import DatasetBundle, generate_dataset
from filters import is_trainable_filter, normalize_filter_name
from settings import (
    ExperimentConfig,
    ProjectPaths,
    RuntimeOptions,
    default_config,
    inverse_r2_db_to_r2,
    q2_from_r2,
    seed_everything,
)
from systems import SystemModel, build_system_model
from training import Trainer, evaluate_filter


def derive_seed(base_seed: int, *parts: object) -> int:
    # Derive stable per-task seeds so reruns stay reproducible without forcing
    # every stage to share identical random draws.
    payload = "::".join(str(part) for part in parts)
    digest = hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]
    return (base_seed + int(digest, 16)) % (2**31)


def dataset_dir_for_group(paths: ProjectPaths, group: ExperimentGroup) -> Path:
    db_part = "custom" if group.inverse_r2_db is None else f"{int(group.inverse_r2_db)}db"
    return paths.generated_data_dir / f"{group.data_mode}__{group.noise_type.lower()}__{group.data_variant}__adc{group.generation_adc_num}__{db_part}"


def checkpoint_path_for_task(paths: ProjectPaths, scenario: Scenario, group: ExperimentGroup, task: FilterTask) -> Path:
    return paths.checkpoints_dir / scenario.name / f"{group.key}__{task.slug}.pt"


def results_path_for_scenario(paths: ProjectPaths, scenario: Scenario) -> Path:
    return paths.results_dir / f"{scenario.name}.csv"


def dataset_exists(directory: Path) -> bool:
    required = [
        directory / "Train" / "Target.pt",
        directory / "Train" / "Measure.pt",
        directory / "CV" / "Target.pt",
        directory / "CV" / "Measure.pt",
        directory / "Test" / "Target.pt",
        directory / "Test" / "Measure.pt",
    ]
    return all(path.exists() for path in required)


def build_group_config(group: ExperimentGroup) -> ExperimentConfig:
    return default_config(group.data_mode).clone(
        DataGeneration=False,
        DataMode=group.data_mode,
        ADC_num=group.generation_adc_num,
        noise_type=group.noise_type,
    )


def build_task_config(group: ExperimentGroup, task: FilterTask) -> ExperimentConfig:
    return default_config(group.data_mode).clone(
        DataGeneration=False,
        DataMode=group.data_mode,
        ADC_num=task.adc_num,
        noise_type=group.noise_type,
    )


def resolve_noise_pair(group: ExperimentGroup) -> tuple[float, float]:
    r2 = group.r2 if group.r2 is not None else inverse_r2_db_to_r2(group.inverse_r2_db or 0.0)
    q2 = q2_from_r2(r2, group.q2_over_r2_db)
    return q2, r2


def ensure_group_dataset(
    group: ExperimentGroup,
    paths: ProjectPaths,
    runtime: RuntimeOptions,
) -> tuple[DatasetBundle, ExperimentConfig, SystemModel, float, float, Path]:
    data_dir = dataset_dir_for_group(paths, group)
    data_dir.mkdir(parents=True, exist_ok=True)

    config = build_group_config(group)
    q2, r2 = resolve_noise_pair(group)

    seed_everything(derive_seed(runtime.seed, group.key, "data"))
    generation_system = build_system_model(config, q2, r2, variant=group.data_variant)

    if runtime.regenerate_data or not dataset_exists(data_dir):
        dataset = generate_dataset(config, generation_system, data_dir, paths.raw_nclt_root)
    else:
        dataset = DatasetBundle.load(data_dir)
    return dataset, config, generation_system, q2, r2, data_dir


def prepare_task_inputs(
    group: ExperimentGroup,
    task: FilterTask,
    generation_system: SystemModel,
    dataset: DatasetBundle,
    q2: float,
    r2: float,
) -> tuple[ExperimentConfig, SystemModel, DatasetBundle]:
    config = build_task_config(group, task)
    task_system = build_system_model(config, q2, r2, variant=task.system_variant)
    task_system.set_measurement_covariance_from(generation_system)
    # Data may be generated once at the largest ADC setting and then sliced down
    # for smaller tasks to keep every comparison on the same underlying samples.
    task_dataset = dataset.slice_measurements(task_system.n)
    return config, task_system, task_dataset


def run_scenario(
    scenario_name: str,
    paths: ProjectPaths,
    runtime: RuntimeOptions,
    device,
    train: bool = True,
    evaluate: bool = True,
) -> list[dict[str, object]]:
    scenarios = get_scenarios()
    if scenario_name not in scenarios:
        raise KeyError(f"Unknown scenario: {scenario_name}")

    scenario = scenarios[scenario_name]
    paths.ensure()
    rows: list[dict[str, object]] = []

    for group in scenario.groups:
        dataset, _, generation_system, q2, r2, data_dir = ensure_group_dataset(group, paths, runtime)
        print(f"\n=== {scenario.title} | {group.title} ===")
        print(f"Dataset: {data_dir}")

        for task in group.tasks:
            normalized_filter = normalize_filter_name(task.filter_name)
            trainable = is_trainable_filter(normalized_filter)
            checkpoint_path = checkpoint_path_for_task(paths, scenario, group, task)
            task_config, task_system, task_dataset = prepare_task_inputs(group, task, generation_system, dataset, q2, r2)

            if train and trainable:
                if runtime.force_train or not checkpoint_path.exists():
                    seed_everything(derive_seed(runtime.seed, scenario.name, group.key, task.slug, "train"))
                    print(f"[train] {task.display_name} -> {checkpoint_path}")
                    trainer = Trainer(task_config, normalized_filter, task_system, task_dataset, checkpoint_path, device)
                    trainer.fit()
                else:
                    print(f"[skip train] {task.display_name} (existing checkpoint)")

            if evaluate:
                seed_everything(derive_seed(runtime.seed, scenario.name, group.key, task.slug, "eval"))
                print(f"[eval] {task.display_name}")
                result = evaluate_filter(
                    task_config,
                    normalized_filter,
                    task_system,
                    task_dataset,
                    checkpoint_path if trainable else None,
                    device,
                )
                rows.append(
                    {
                        "scenario": scenario.name,
                        "scenario_title": scenario.title,
                        "notebook_origin": scenario.notebook_origin,
                        "group": group.key,
                        "group_title": group.title,
                        "data_mode": group.data_mode,
                        "noise_type": group.noise_type,
                        "data_variant": group.data_variant,
                        "system_variant": task.system_variant,
                        "inverse_r2_db": group.inverse_r2_db,
                        "r2": r2,
                        "q2": q2,
                        "filter_name": normalized_filter,
                        "display_name": task.display_name,
                        "adc_num": task.adc_num,
                        "trainable": trainable,
                        "checkpoint_path": str(checkpoint_path) if trainable else "",
                        "data_dir": str(data_dir),
                        "mse_linear": result.mse_linear,
                        "mse_db": result.mse_db,
                        "runtime_seconds": result.runtime_seconds,
                        "runtime_human": result.runtime_human,
                    }
                )

    if evaluate and rows:
        write_results_csv(results_path_for_scenario(paths, scenario), rows)
    return rows


def write_results_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results: {output_path}")


def list_scenarios() -> list[dict[str, str]]:
    scenarios = get_scenarios()
    return [
        {
            "name": scenario.name,
            "title": scenario.title,
            "origin": scenario.notebook_origin,
            "description": scenario.description,
        }
        for scenario in scenarios.values()
    ]


def generate_scenario_data(
    scenario_name: str,
    paths: ProjectPaths,
    runtime: RuntimeOptions,
) -> list[Path]:
    scenarios = get_scenarios()
    if scenario_name not in scenarios:
        raise KeyError(f"Unknown scenario: {scenario_name}")

    scenario = scenarios[scenario_name]
    paths.ensure()
    generated_dirs: list[Path] = []

    for group in scenario.groups:
        _, _, _, _, _, data_dir = ensure_group_dataset(group, paths, runtime)
        generated_dirs.append(data_dir)
    return generated_dirs
