"""Shared configuration objects, filesystem paths, and reproducibility helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import random

import numpy as np
import torch


@dataclass
class ExperimentConfig:
    """Flattened config that mirrors the original notebook arguments."""

    DataGeneration: bool = False
    DataMode: str = "Lorenz_Attractor"
    ADC_num: int = 1
    noise_type: str = "Identical"

    T_E: int = 100
    T_CV: int = 500
    T_T: int = 2000

    N_E: int = 1000
    N_CV: int = 100
    N_T: int = 10

    in_mult_Net: int = 5
    out_mult_Net: int = 40
    nGRU: int = 2
    gru_scale_s: int = 2
    gru_scale_k: int = 4

    n_steps: int = 500
    n_batch: int = 16
    valid_period: int = 1

    lr: float = 5e-4
    wd: float = 1e-3

    lr_split: float = 5e-4
    wd_split: float = 1e-3
    alter_period: int = 1

    def clone(self, **updates: object) -> "ExperimentConfig":
        return replace(self, **updates)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def normalized_noise_type(self) -> str:
        noise = (self.noise_type or "Identical").strip().lower()
        return "heterogeneous" if noise == "heterogeneous" else "identical"


@dataclass(frozen=True)
class RuntimeOptions:
    seed: int = 3407
    device: str = "auto"
    regenerate_data: bool = False
    force_train: bool = False


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw_nclt_root: Path

    @property
    def generated_data_dir(self) -> Path:
        return self.root / "data" / "generated"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "artifacts" / "checkpoints"

    @property
    def results_dir(self) -> Path:
        return self.root / "artifacts" / "results"

    @property
    def figures_dir(self) -> Path:
        return self.root / "artifacts" / "figures"

    @property
    def model_saved_dir(self) -> Path:
        return self.root / "model_saved"

    def ensure(self) -> None:
        self.generated_data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.model_saved_dir.mkdir(parents=True, exist_ok=True)


def default_config(data_mode: str = "Lorenz_Attractor") -> ExperimentConfig:
    if data_mode == "NCLT":
        return ExperimentConfig(
            DataMode="NCLT",
            ADC_num=1,
            noise_type="Identical",
            T_E=100,
            T_CV=500,
            T_T=2000,
            N_E=1000,
            N_CV=100,
            N_T=10,
        )
    return ExperimentConfig(DataMode="Lorenz_Attractor")


def resolve_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inverse_r2_db_to_r2(inverse_r2_db: float) -> float:
    return float(10 ** (-inverse_r2_db / 10.0))


def q2_from_r2(r2: float, q2_over_r2_db: float = -20.0) -> float:
    ratio = 10 ** (q2_over_r2_db / 10.0)
    return float(ratio * r2)
