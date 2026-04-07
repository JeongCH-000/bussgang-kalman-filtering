"""Scenario definitions that mirror the paper's benchmark figures and tables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FilterTask:
    filter_name: str
    display_name: str
    adc_num: int
    system_variant: str = "full"

    @property
    def slug(self) -> str:
        return f"{self.filter_name}__adc{self.adc_num}__{self.system_variant}".replace("/", "_")


@dataclass(frozen=True)
class ExperimentGroup:
    key: str
    title: str
    data_mode: str
    noise_type: str
    generation_adc_num: int
    inverse_r2_db: float | None
    r2: float | None
    q2_over_r2_db: float = -20.0
    data_variant: str = "full"
    tasks: tuple[FilterTask, ...] = ()


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    description: str
    notebook_origin: str
    plot_template: str
    groups: tuple[ExperimentGroup, ...]


def _bkn_tasks(include_knet_onebit: bool = True) -> tuple[FilterTask, ...]:
    tasks = [
        FilterTask("BNet_Filter", "BKNet1", 1),
        FilterTask("KNet_general_Filter", "KalmanNet", 1),
    ]
    if include_knet_onebit:
        tasks.append(FilterTask("KNet_OneBit_Filter", "KalmanNet (1-bit)", 1))
    tasks.extend(
        [
            FilterTask("BNet_Filter", "BKNet8", 8),
            FilterTask("BNet_Filter", "BKNet64", 64),
            FilterTask("BNet_Filter", "BKNet128", 128),
        ]
    )
    return tuple(tasks)


def _reduced_bkf_tasks(include_ekf_onebit: bool = False) -> tuple[FilterTask, ...]:
    tasks = [FilterTask("EKF_general_Filter", "EKF", 1)]
    if include_ekf_onebit:
        tasks.append(FilterTask("EKF_OneBit_Filter", "EKF (1bit)", 1))
    tasks.extend(
        [
            FilterTask("BKF_Filter", "BKF1", 1),
            FilterTask("BKF_Filter_reduced", "Reduced1", 1),
            FilterTask("BKF_Filter", "BKF8", 8),
            FilterTask("BKF_Filter_reduced", "Reduced8", 8),
            FilterTask("BKF_Filter", "BKF64", 64),
            FilterTask("BKF_Filter_reduced", "Reduced64", 64),
            FilterTask("BKF_Filter", "BKF128", 128),
            FilterTask("BKF_Filter_reduced", "Reduced128", 128),
        ]
    )
    return tuple(tasks)


def _line_groups(
    prefix: str,
    title_prefix: str,
    data_mode: str,
    noise_type: str,
    generation_adc_num: int,
    tasks: tuple[FilterTask, ...],
) -> tuple[ExperimentGroup, ...]:
    values = (-10.0, 0.0, 10.0, 20.0, 30.0)
    return tuple(
        ExperimentGroup(
            key=f"{prefix}_{int(value)}db",
            title=f"{title_prefix} {int(value)} dB",
            data_mode=data_mode,
            noise_type=noise_type,
            generation_adc_num=generation_adc_num,
            inverse_r2_db=value,
            r2=None,
            tasks=tasks,
        )
        for value in values
    )


def _single_group(
    key: str,
    title: str,
    data_mode: str,
    noise_type: str,
    generation_adc_num: int,
    inverse_r2_db: float,
    tasks: tuple[FilterTask, ...],
    data_variant: str = "full",
) -> tuple[ExperimentGroup, ...]:
    return (
        ExperimentGroup(
            key=key,
            title=title,
            data_mode=data_mode,
            noise_type=noise_type,
            generation_adc_num=generation_adc_num,
            inverse_r2_db=inverse_r2_db,
            r2=None,
            data_variant=data_variant,
            tasks=tasks,
        ),
    )


def get_scenarios() -> dict[str, Scenario]:
    # Each scenario groups together the exact sweeps or benchmark panels that we
    # want to regenerate from the command line.
    return {
        "lorenz_overview": Scenario(
            name="lorenz_overview",
            title="Lorenz Overview",
            description="Single-ADC Lorenz benchmark covering EKF/KNet/BKF/BNet and split variants.",
            notebook_origin="main_BKF_BKN.ipynb",
            plot_template="filter_bar",
            groups=(
                ExperimentGroup(
                    key="lorenz_overview_10db",
                    title="Lorenz overview (10 dB)",
                    data_mode="Lorenz_Attractor",
                    noise_type="Identical",
                    generation_adc_num=1,
                    inverse_r2_db=10.0,
                    r2=None,
                    tasks=(
                        FilterTask("Split_KNet_Filter", "Split-KNet", 1),
                        FilterTask("Split_KNet_OneBit_Filter", "Split-KNet (1-bit)", 1),
                        FilterTask("Split_BNet_Filter", "Split-BNet", 1),
                        FilterTask("BNet_Filter_zero_threshold", "BNet (zero-threshold)", 1),
                        FilterTask("EKF_general_Filter", "EKF", 1),
                        FilterTask("KNet_general_Filter", "KNet", 1),
                        FilterTask("EKF_OneBit_Filter", "EKF (1-bit)", 1),
                        FilterTask("KNet_OneBit_Filter", "KNet (1-bit)", 1),
                        FilterTask("BKF_Filter", "BKF", 1),
                        FilterTask("BNet_Filter", "BNet", 1),
                    ),
                ),
            ),
        ),
        "bkn_identical": Scenario(
            name="bkn_identical",
            title="BKNet Identical Noise",
            description="Lorenz identical-noise sweep over inverse measurement noise and ADC counts.",
            notebook_origin="main_BKN_identical.ipynb",
            plot_template="bkn_line",
            groups=_line_groups(
                prefix="bkn_identical",
                title_prefix="Identical-noise BKNet",
                data_mode="Lorenz_Attractor",
                noise_type="Identical",
                generation_adc_num=128,
                tasks=_bkn_tasks(include_knet_onebit=True),
            ),
        ),
        "bkn_heterogeneous": Scenario(
            name="bkn_heterogeneous",
            title="BKNet Heterogeneous Noise",
            description="Lorenz heterogeneous-noise benchmark at 10 dB over multiple ADC counts.",
            notebook_origin="main_BKN_heterogeneous.ipynb",
            plot_template="bkn_line",
            groups=_single_group(
                key="bkn_heterogeneous_10db",
                title="Heterogeneous-noise BKNet 10 dB",
                data_mode="Lorenz_Attractor",
                noise_type="Heterogeneous",
                generation_adc_num=128,
                inverse_r2_db=10.0,
                tasks=_bkn_tasks(include_knet_onebit=False),
            ),
        ),
        "reduced_bkf_identical": Scenario(
            name="reduced_bkf_identical",
            title="Reduced BKF Identical Noise",
            description="Lorenz identical-noise BKF vs reduced-BKF sweep over inverse measurement noise and ADC counts.",
            notebook_origin="main_reduced-BKF_identical.ipynb",
            plot_template="reduced_bkf_line",
            groups=_line_groups(
                prefix="reduced_bkf_identical",
                title_prefix="Identical-noise BKF",
                data_mode="Lorenz_Attractor",
                noise_type="Identical",
                generation_adc_num=128,
                tasks=_reduced_bkf_tasks(include_ekf_onebit=True),
            ),
        ),
        "reduced_bkf_heterogeneous": Scenario(
            name="reduced_bkf_heterogeneous",
            title="Reduced BKF Heterogeneous Noise",
            description="Lorenz heterogeneous-noise BKF vs reduced-BKF benchmark at 10 dB over multiple ADC counts.",
            notebook_origin="main_reduced-BKF_heterogeneous.ipynb",
            plot_template="reduced_bkf_line",
            groups=_single_group(
                key="reduced_bkf_heterogeneous_10db",
                title="Heterogeneous-noise BKF 10 dB",
                data_mode="Lorenz_Attractor",
                noise_type="Heterogeneous",
                generation_adc_num=128,
                inverse_r2_db=10.0,
                tasks=_reduced_bkf_tasks(include_ekf_onebit=False),
            ),
        ),
        "model_mismatch": Scenario(
            name="model_mismatch",
            title="Model Mismatch",
            description="Lorenz model-mismatch study comparing BKF and BKNet on full/state-J/state-rotation/observation-rotation variants.",
            notebook_origin="main_BKN_ModelMismatch.ipynb",
            plot_template="mismatch_bar",
            groups=(
                ExperimentGroup(
                    key="model_mismatch_10db",
                    title="Model mismatch (10 dB)",
                    data_mode="Lorenz_Attractor",
                    noise_type="Identical",
                    generation_adc_num=128,
                    inverse_r2_db=10.0,
                    r2=None,
                    data_variant="full",
                    tasks=(
                        FilterTask("BKF_Filter", "BKF", 1, "full"),
                        FilterTask("BNet_Filter", "BKNet", 1, "full"),
                        FilterTask("BKF_Filter", "BKF", 1, "state_j"),
                        FilterTask("BNet_Filter", "BKNet", 1, "state_j"),
                        FilterTask("BKF_Filter", "BKF", 1, "state_rot"),
                        FilterTask("BNet_Filter", "BKNet", 1, "state_rot"),
                        FilterTask("BKF_Filter", "BKF", 1, "obs_rot"),
                        FilterTask("BNet_Filter", "BKNet", 1, "obs_rot"),
                    ),
                ),
            ),
        ),
        "nclt_realworld": Scenario(
            name="nclt_realworld",
            title="NCLT Real-World",
            description="Real-world NCLT trajectory benchmark for classical, neural, split, and Bussgang variants.",
            notebook_origin="main_RealWorld.ipynb",
            plot_template="nclt_path",
            groups=(
                ExperimentGroup(
                    key="nclt_realworld",
                    title="NCLT real-world benchmark",
                    data_mode="NCLT",
                    noise_type="Identical",
                    generation_adc_num=1,
                    inverse_r2_db=10.0,
                    r2=0.1,
                    tasks=(
                        FilterTask("Split_KNet_Filter", "Split-KNet", 1),
                        FilterTask("Split_KNet_OneBit_Filter", "Split-KNet (1-bit)", 1),
                        FilterTask("Split_BNet_Filter", "Split-BNet", 1),
                        FilterTask("BNet_Filter_zero_threshold", "BNet (zero-threshold)", 1),
                        FilterTask("EKF_general_Filter", "EKF", 1),
                        FilterTask("KNet_general_Filter", "KNet", 1),
                        FilterTask("EKF_OneBit_Filter", "EKF (1-bit)", 1),
                        FilterTask("KNet_OneBit_Filter", "KNet (1-bit)", 1),
                        FilterTask("BKF_Filter", "BKF", 1),
                        FilterTask("BNet_Filter", "BNet", 1),
                    ),
                ),
            ),
        ),
    }
