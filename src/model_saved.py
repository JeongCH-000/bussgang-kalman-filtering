"""Legacy checkpoint naming and evaluation helpers for original notebook models."""

from __future__ import annotations

from pathlib import Path

from catalog import ExperimentGroup, FilterTask, get_scenarios
from filters import is_trainable_filter, normalize_filter_name
from plotting import plot_scenario_results
from runner import ensure_group_dataset, prepare_task_inputs, write_results_csv
from settings import ProjectPaths, RuntimeOptions
from training import evaluate_filter


def _db_tag(inverse_r2_db: float | None) -> str:
    if inverse_r2_db is None:
        raise ValueError("A dB value is required for legacy model naming.")
    value = float(inverse_r2_db)
    return f"{int(value)}dB" if value.is_integer() else f"{value:g}dB"


def _adc_tag(adc_num: int) -> str:
    return "1bit" if adc_num == 1 else f"{adc_num}bit"


def legacy_model_filename(scenario_name: str, group: ExperimentGroup, task: FilterTask) -> str | None:
    normalized = normalize_filter_name(task.filter_name)
    if not is_trainable_filter(normalized):
        return None

    data_mode = group.data_mode
    db_tag = _db_tag(group.inverse_r2_db)

    # The legacy notebook repository used hand-written filenames, so the mapping
    # lives here instead of being inferred from the new checkpoint scheme.
    if scenario_name == "lorenz_overview":
        mapping = {
            "Split_KNet_Filter": f"({data_mode}) Split_KNet.pt",
            "Split_KNet_OneBit_Filter": f"({data_mode}) Split_KNet_OneBit_best.pt",
            "Split_BNet_Filter": f"({data_mode}) SplitBNet.pt",
            "BNet_Filter_zero_threshold": f"({data_mode}) BNet_zero_threshold_best.pt",
            "KNet_general_Filter": f"({data_mode}) KNet_best.pt",
            "KNet_OneBit_Filter": f"({data_mode}) KNet_OneBit_best.pt",
            "BNet_Filter": f"({data_mode}) BNet_1bit.pt",
        }
        return mapping.get(normalized)

    if scenario_name == "nclt_realworld":
        mapping = {
            "Split_KNet_Filter": f"({data_mode}) Split_KNet_best.pt",
            "Split_KNet_OneBit_Filter": f"({data_mode}) Split_KNet_OneBit_best.pt",
            "Split_BNet_Filter": f"({data_mode}) SplitBNet.pt",
            "BNet_Filter_zero_threshold": f"({data_mode}) BNet_zero_threshold_best.pt",
            "KNet_general_Filter": f"({data_mode}) KNet_best.pt",
            "KNet_OneBit_Filter": f"({data_mode}) KNet_OneBit_best.pt",
            "BNet_Filter": f"({data_mode}) BNet_best.pt",
        }
        return mapping.get(normalized)

    if scenario_name == "bkn_identical":
        if normalized == "KNet_general_Filter":
            return f"({data_mode}) KNet_{db_tag}_best.pt"
        if normalized == "KNet_OneBit_Filter":
            return f"({data_mode}) KNet_1bit_{db_tag}_best.pt"
        if normalized == "BNet_Filter":
            return f"({data_mode}) BNet_{db_tag}_{_adc_tag(task.adc_num)}_best.pt"
        return None

    if scenario_name == "bkn_heterogeneous":
        if normalized == "KNet_general_Filter":
            return f"({data_mode}) KNet(Heterogeneous)_{db_tag}_best.pt"
        if normalized == "BNet_Filter":
            return f"({data_mode}) BNet(Heterogeneous)_{db_tag}_{_adc_tag(task.adc_num)}_best.pt"
        return None

    if scenario_name == "model_mismatch":
        if normalized != "BNet_Filter":
            return None
        variant_to_name = {
            "full": f"({data_mode}) BNet_mismatch_full_best.pt",
            "state_j": f"({data_mode}) BNet_state_J_best.pt",
            "state_rot": f"({data_mode}) BNet_state_rot_best.pt",
            "obs_rot": f"({data_mode}) BNet_obs_rot_best.pt",
        }
        return variant_to_name.get(task.system_variant)

    return None


def evaluate_model_saved_scenario(
    scenario_name: str,
    paths: ProjectPaths,
    runtime: RuntimeOptions,
    device,
    strict: bool = True,
) -> tuple[Path, Path, list[dict[str, object]]]:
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
            task_config, task_system, task_dataset = prepare_task_inputs(group, task, generation_system, dataset, q2, r2)

            checkpoint_path = None
            legacy_filename = legacy_model_filename(scenario_name, group, task)
            if trainable:
                if legacy_filename is None:
                    raise ValueError(f"No legacy model mapping for {scenario_name} / {normalized_filter}")
                checkpoint_path = paths.model_saved_dir / legacy_filename
                if not checkpoint_path.exists():
                    if strict:
                        raise FileNotFoundError(f"Missing legacy model: {checkpoint_path}")
                    print(f"[skip missing model] {checkpoint_path}")
                    continue

            print(f"[eval] {task.display_name}")
            result = evaluate_filter(
                task_config,
                normalized_filter,
                task_system,
                task_dataset,
                checkpoint_path,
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
                    "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
                    "data_dir": str(data_dir),
                    "mse_linear": result.mse_linear,
                    "mse_db": result.mse_db,
                    "runtime_seconds": result.runtime_seconds,
                    "runtime_human": result.runtime_human,
                }
            )

    if not rows:
        raise ValueError("No evaluation rows were produced.")

    csv_path = paths.results_dir / f"{scenario_name}__model_saved.csv"
    figure_name = f"{scenario_name}__model_saved"
    write_results_csv(csv_path, rows)
    figure_path = plot_scenario_results(scenario_name, csv_path, paths.figures_dir, output_name=figure_name)
    return csv_path, figure_path, rows
