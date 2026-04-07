"""Figure builders used to reproduce paper-style plots from saved CSV results."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from catalog import get_scenarios
from data import DatasetBundle
from settings import default_config, resolve_device
from systems import build_system_model
from training import evaluate_filter


NUMERIC_FIELDS = {"inverse_r2_db", "r2", "q2", "adc_num", "mse_linear", "mse_db", "runtime_seconds"}


def load_results(csv_path: Path) -> list[dict[str, object]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, object]] = []
        for row in reader:
            parsed: dict[str, object] = {}
            for key, value in row.items():
                if key in NUMERIC_FIELDS and value not in ("", None):
                    parsed[key] = float(value)
                elif key == "trainable":
                    parsed[key] = value == "True"
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _ordered_unique_display_names(rows: list[dict[str, object]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for row in rows:
        name = str(row["display_name"])
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def _scenario_noise_title(rows: list[dict[str, object]], fallback: str) -> str:
    noise_types = {str(row.get("noise_type", "")).lower() for row in rows}
    if noise_types == {"identical"}:
        return "SNR vs MSE [dB] (Identical Noise)"
    if noise_types == {"heterogeneous"}:
        return "SNR vs MSE [dB] (Heterogeneous Noise)"
    return fallback


def plot_bkn_line(rows: list[dict[str, object]], output_path: Path, title: str) -> None:
    styles = {
        "KalmanNet": {"label": "KalmanNet (ideal)", "marker": "o", "color": "blue"},
        "KalmanNet (1-bit)": {"label": "KalmanNet (1-bit)", "marker": "o", "color": "gray"},
        "BKNet1": {"label": "BKNet (n=3, an=3)", "marker": "s", "color": "pink"},
        "BKNet8": {"label": "BKNet (n=24, an=3)", "marker": "D", "color": "red"},
        "BKNet64": {"label": "BKNet (n=192, an=3)", "marker": "v", "color": "orange"},
        "BKNet128": {"label": "BKNet (n=384, an=3)", "marker": ">", "color": "brown"},
    }
    preferred_order = list(styles.keys())

    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"
    plt.figure(figsize=(12, 6))
    for label in preferred_order:
        series = sorted((row for row in rows if row["display_name"] == label), key=lambda item: float(item["inverse_r2_db"]))
        if not series:
            continue
        style = styles[label]
        plt.plot(
            [float(row["inverse_r2_db"]) for row in series],
            [float(row["mse_db"]) for row in series],
            label=style["label"],
            marker=style["marker"],
            color=style["color"],
        )

    plt.title(_scenario_noise_title(rows, title), fontsize=20)
    plt.xlim(-10.5, 30.5)
    plt.xlabel(r"$1/r^{2}$ [dB]", fontsize=16)
    plt.ylabel("MSE [dB]", fontsize=16)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True)
    plt.legend(
        loc="upper left",
        bbox_to_anchor=(0.65, 0.83),
        borderaxespad=0.0,
        handletextpad=0.5,
        fontsize=15,
        frameon=True,
    )
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reduced_bkf_line(rows: list[dict[str, object]], output_path: Path, title: str) -> None:
    styles = {
        "EKF": {"label": "EKF (ideal)", "marker": "o", "color": "blue", "linestyle": "-"},
        "EKF (1bit)": {"label": "EKF (1bit)", "marker": "o", "color": "gray", "linestyle": "-"},
        "BKF1": {"label": "BKF (n=3)", "marker": "s", "color": "pink", "linestyle": "-"},
        "Reduced1": {"label": "rBKF (n=3, an=3)", "marker": "x", "color": "olive", "linestyle": "--"},
        "BKF8": {"label": "BKF (n=24)", "marker": "D", "color": "red", "linestyle": "-"},
        "Reduced8": {"label": "rBKF (n=24, an=3)", "marker": "^", "color": "green", "linestyle": "--"},
        "BKF64": {"label": "BKF (n=192)", "marker": "v", "color": "orange", "linestyle": "-"},
        "Reduced64": {"label": "rBKF (n=192, an=3)", "marker": "<", "color": "purple", "linestyle": "--"},
        "BKF128": {"label": "BKF (n=384)", "marker": ">", "color": "cyan", "linestyle": "-"},
        "Reduced128": {"label": "rBKF (n=384, an=3)", "marker": "P", "color": "brown", "linestyle": "--"},
    }
    preferred_order = list(styles.keys())

    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"
    plt.figure(figsize=(12, 6))

    for label in preferred_order:
        series = sorted((row for row in rows if row["display_name"] == label), key=lambda item: float(item["inverse_r2_db"]))
        if not series:
            continue
        style = styles[label]
        plt.plot(
            [float(row["inverse_r2_db"]) for row in series],
            [float(row["mse_db"]) for row in series],
            label=style["label"],
            marker=style["marker"],
            color=style["color"],
            linestyle=style["linestyle"],
        )

    plt.title(_scenario_noise_title(rows, title), fontsize=20)
    plt.xlim(-10.5, 30.5)
    plt.xlabel(r"$1/r^{2}$ [dB]", fontsize=16)
    plt.ylabel("MSE [dB]", fontsize=16)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True)
    plt.legend(
        loc="upper left",
        bbox_to_anchor=(0.68, 0.93),
        borderaxespad=0.0,
        handletextpad=0.5,
        fontsize=15,
        frameon=True,
    )
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_filter_bar(rows: list[dict[str, object]], output_path: Path, title: str) -> None:
    labels = _ordered_unique_display_names(rows)
    values = [float(next(row["mse_db"] for row in rows if row["display_name"] == label)) for label in labels]

    plt.figure(figsize=(12, 6))
    plt.bar(range(len(labels)), values)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("MSE [dB]")
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_mismatch_bar(rows: list[dict[str, object]], output_path: Path, title: str) -> None:
    variants = ["full", "state_j", "state_rot", "obs_rot"]
    variant_labels = ["Full", "State J=1", "State Rotation", "Observation Rotation"]
    families = ["BKF", "BKNet"]
    x_axis = np.arange(len(variants))
    width = 0.35

    plt.figure(figsize=(10, 6))
    for offset, family in enumerate(families):
        values = []
        for variant in variants:
            row = next(
                (
                    item
                    for item in rows
                    if item["display_name"] == family and item["system_variant"] == variant
                ),
                None,
            )
            values.append(np.nan if row is None else float(row["mse_db"]))
        plt.bar(x_axis + (offset - 0.5) * width, values, width, label=family)

    plt.xticks(x_axis, variant_labels)
    plt.ylabel("MSE [dB]")
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def _row_for_filter(rows: list[dict[str, object]], filter_name: str) -> dict[str, object]:
    row = next((item for item in rows if item["filter_name"] == filter_name and item["system_variant"] == "full"), None)
    if row is None:
        raise ValueError(f"Missing row for filter {filter_name}")
    return row


def _evaluate_row_prediction(row: dict[str, object], dataset: DatasetBundle, device) -> tuple[dict[str, object], object]:
    # Rebuild the exact task config from the CSV row so trajectory plots can be
    # regenerated without rerunning the full scenario pipeline.
    config = default_config(str(row["data_mode"])).clone(
        DataGeneration=False,
        DataMode=str(row["data_mode"]),
        ADC_num=int(float(row["adc_num"])),
        noise_type=str(row["noise_type"]),
    )
    system_model = build_system_model(config, float(row["q2"]), float(row["r2"]), variant=str(row["system_variant"]))
    task_dataset = dataset.slice_measurements(system_model.n)
    checkpoint_path = None
    if bool(row["trainable"]) and str(row["checkpoint_path"]):
        checkpoint_path = Path(str(row["checkpoint_path"]))
    result = evaluate_filter(config, str(row["filter_name"]), system_model, task_dataset, checkpoint_path, device)
    return row, result


def plot_nclt_path(rows: list[dict[str, object]], output_path: Path, _title: str) -> None:
    base_row = _row_for_filter(rows, "EKF_OneBit_Filter")
    dataset = DatasetBundle.load(Path(str(base_row["data_dir"])))
    device = resolve_device("auto")
    x_coord = 0
    y_coord = 3

    filter_specs = [
        ("EKF_OneBit_Filter", "EKF", "--", "y"),
        ("KNet_OneBit_Filter", "KalmanNet", "--", "skyblue"),
        ("BKF_Filter", "BKF (proposed)", "-", "g"),
        ("BNet_Filter", "BKNet (proposed)", "-", "b"),
    ]

    predictions: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for filter_name, label, linestyle, color in filter_specs:
        row = _row_for_filter(rows, filter_name)
        _, result = _evaluate_row_prediction(row, dataset, device)
        predictions.append(
            (
                label,
                linestyle,
                color,
                result.x_hat[0, x_coord, :].numpy(),
                result.x_hat[0, y_coord, :].numpy(),
            )
        )

    state_x = dataset.test_x[0, x_coord, :].numpy()
    state_y = dataset.test_x[0, y_coord, :].numpy()

    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"
    plt.figure(figsize=(7.5, 6))
    plt.plot(state_x, state_y, linestyle="-", color="r", label="Ground Truth")
    for label, linestyle, color, pred_x, pred_y in predictions:
        plt.plot(pred_x, pred_y, linestyle=linestyle, color=color, label=label)
    plt.grid(True)
    plt.axis("equal")
    plt.title("NCLT Dataset Results with 1-bit Observation", fontsize=16)
    plt.xlabel("x [m]", fontsize=14)
    plt.ylabel("y [m]", fontsize=14)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.98),
        borderaxespad=0.0,
        handletextpad=0.5,
        fontsize=12,
        frameon=True,
    )
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def _save_path_panel(output_path: Path, title: str, x_values: np.ndarray, y_values: np.ndarray, color: str) -> Path:
    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"
    figure, axis = plt.subplots(figsize=(2.5, 2.8))
    axis.plot(x_values, y_values, linestyle="-", color=color, linewidth=1.0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title, fontsize=12)
    axis.axis("off")
    figure.tight_layout(pad=0.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)
    return output_path


def save_lorenz_paper_paths(
    csv_path: Path,
    output_dir: Path,
    composite_path: Path | None = None,
    device_name: str = "cuda",
) -> list[Path]:
    # This helper saves both the individual single-panel paths and the composite
    # strip used in the paper-style presentation.
    rows = load_results(csv_path)
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    base_row = _row_for_filter(rows, "EKF_OneBit_Filter")
    dataset = DatasetBundle.load(Path(str(base_row["data_dir"])))
    device = resolve_device(device_name)
    x_coord = 0
    y_coord = 1

    panels: list[tuple[str, str, str, np.ndarray, np.ndarray]] = [
        (
            "ground_truth",
            "Ground truth",
            "#7f7f7f",
            dataset.test_x[0, x_coord, :].numpy(),
            dataset.test_x[0, y_coord, :].numpy(),
        ),
        (
            "noisy_measurement",
            "Noisy measurement",
            "red",
            dataset.test_y[0, x_coord, :].numpy(),
            dataset.test_y[0, y_coord, :].numpy(),
        ),
    ]

    filter_specs = [
        ("EKF_OneBit_Filter", "ekf", "EKF", "black"),
        ("KNet_OneBit_Filter", "kalmannet", "KalmanNet", "#efb6c8"),
        ("BKF_Filter", "bkf", "BKF", "blue"),
        ("BNet_Filter", "bknet", "BKNet", "#9fd7e8"),
    ]
    for filter_name, slug, title, color in filter_specs:
        row = _row_for_filter(rows, filter_name)
        _, result = _evaluate_row_prediction(row, dataset, device)
        panels.append((slug, title, color, result.x_hat[0, x_coord, :].numpy(), result.x_hat[0, y_coord, :].numpy()))

    saved_paths: list[Path] = []
    for slug, title, color, x_values, y_values in panels:
        saved_paths.append(_save_path_panel(output_dir / f"{slug}.png", title, x_values, y_values, color))

    if composite_path is None:
        composite_path = output_dir.parent / f"{output_dir.name}.png"

    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"
    figure, axes = plt.subplots(1, len(panels), figsize=(16, 3.2))
    for axis, (_, title, color, x_values, y_values) in zip(axes, panels):
        axis.plot(x_values, y_values, linestyle="-", color=color, linewidth=1.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(title, fontsize=12)
        axis.axis("off")
    figure.tight_layout(w_pad=1.0, pad=0.5)
    composite_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(composite_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)
    saved_paths.append(composite_path)
    return saved_paths


def plot_scenario_results(
    scenario_name: str,
    csv_path: Path,
    output_dir: Path,
    output_name: str | None = None,
) -> Path:
    scenarios = get_scenarios()
    if scenario_name not in scenarios:
        raise KeyError(f"Unknown scenario: {scenario_name}")

    scenario = scenarios[scenario_name]
    rows = load_results(csv_path)
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    output_path = output_dir / f"{output_name or scenario_name}.png"
    if scenario.plot_template == "bkn_line":
        plot_bkn_line(rows, output_path, scenario.title)
    elif scenario.plot_template == "reduced_bkf_line":
        plot_reduced_bkf_line(rows, output_path, scenario.title)
    elif scenario.plot_template == "mismatch_bar":
        plot_mismatch_bar(rows, output_path, scenario.title)
    elif scenario.plot_template == "filter_bar":
        plot_filter_bar(rows, output_path, scenario.title)
    elif scenario.plot_template == "nclt_path":
        plot_nclt_path(rows, output_path, scenario.title)
    else:
        raise ValueError(f"Unsupported plot template: {scenario.plot_template}")
    return output_path
