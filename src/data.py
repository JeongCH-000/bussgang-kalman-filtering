"""Dataset containers plus synthetic and real-world data preparation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
from scipy.interpolate import interp1d
import torch
from torch import Tensor

from settings import ExperimentConfig
from systems import SystemModel


@dataclass
class DatasetBundle:
    train_x: Tensor
    train_y: Tensor
    cv_x: Tensor
    cv_y: Tensor
    test_x: Tensor
    test_y: Tensor

    def save(self, directory: Path) -> None:
        (directory / "Train").mkdir(parents=True, exist_ok=True)
        (directory / "CV").mkdir(parents=True, exist_ok=True)
        (directory / "Test").mkdir(parents=True, exist_ok=True)

        torch.save(self.train_x.cpu(), directory / "Train" / "Target.pt")
        torch.save(self.train_y.cpu(), directory / "Train" / "Measure.pt")
        torch.save(self.cv_x.cpu(), directory / "CV" / "Target.pt")
        torch.save(self.cv_y.cpu(), directory / "CV" / "Measure.pt")
        torch.save(self.test_x.cpu(), directory / "Test" / "Target.pt")
        torch.save(self.test_y.cpu(), directory / "Test" / "Measure.pt")

    @classmethod
    def load(cls, directory: Path, device: torch.device | None = None) -> "DatasetBundle":
        map_location = device if device is not None else torch.device("cpu")
        return cls(
            train_x=torch.load(directory / "Train" / "Target.pt", map_location=map_location),
            train_y=torch.load(directory / "Train" / "Measure.pt", map_location=map_location),
            cv_x=torch.load(directory / "CV" / "Target.pt", map_location=map_location),
            cv_y=torch.load(directory / "CV" / "Measure.pt", map_location=map_location),
            test_x=torch.load(directory / "Test" / "Target.pt", map_location=map_location),
            test_y=torch.load(directory / "Test" / "Measure.pt", map_location=map_location),
        )

    def slice_measurements(self, measurement_dim: int) -> "DatasetBundle":
        return DatasetBundle(
            train_x=self.train_x,
            train_y=self.train_y[:, :measurement_dim, :],
            cv_x=self.cv_x,
            cv_y=self.cv_y[:, :measurement_dim, :],
            test_x=self.test_x,
            test_y=self.test_y[:, :measurement_dim, :],
        )


def preprocess_nclt(adc_num: int, sequence_length: int, date_code: str, raw_nclt_root: Path) -> tuple[Tensor, Tensor]:
    # The raw NCLT files are not aligned sample-for-sample, so we resample them
    # onto a common timeline before building fixed-length sequences.
    utime_hz = 1e6
    data_dir = raw_nclt_root / date_code

    ground_truth = np.loadtxt(data_dir / "groundtruth.csv", delimiter=",", dtype=np.float64)
    covariance = np.loadtxt(data_dir / "cov.csv", delimiter=",", dtype=np.float64)
    odometry = np.loadtxt(data_dir / "odometry_mu_100hz.csv", delimiter=",", dtype=np.float64)

    get_gt = interp1d(ground_truth[1:, 0], ground_truth[1:, 1:], kind="nearest", axis=0, bounds_error=False, fill_value="extrapolate")
    get_odom = interp1d(odometry[1:, 0], odometry[1:, 1:], kind="nearest", axis=0, bounds_error=False, fill_value="extrapolate")

    t_cov = covariance[1:, 0]
    t_sample = np.arange(t_cov[0], t_cov[-1] + 1, utime_hz / 1.0)
    t_seconds = (t_sample - t_sample[0]) / (utime_hz / 1.0)
    delta_t = t_seconds[1:] - t_seconds[:-1]

    pose_gt = get_gt(t_sample)
    x_coord = pose_gt[:, 0]
    y_coord = pose_gt[:, 1]

    vx = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    vy = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    vx[1:, 0] = (x_coord[1:] - x_coord[:-1]) / delta_t
    vy[1:, 0] = (y_coord[1:] - y_coord[:-1]) / delta_t

    ax = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    ay = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    ax[1:-1, 0] = (vx[2:, 0] - vx[1:-1, 0]) / delta_t[1:]
    ay[1:-1, 0] = (vy[2:, 0] - vy[1:-1, 0]) / delta_t[1:]

    odom_data = get_odom(t_sample)
    odom_vx = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    odom_vy = np.zeros((len(delta_t) + 1, 1), dtype=np.float64)
    odom_vx[1:, 0] = (odom_data[1:, 0] - odom_data[:-1, 0]) / delta_t
    odom_vy[1:, 0] = (odom_data[1:, 1] - odom_data[:-1, 1]) / delta_t

    state_matrix = np.zeros((6, len(t_sample)), dtype=np.float64)
    state_matrix[0, :] = x_coord
    state_matrix[1, :] = vx[:, 0]
    state_matrix[2, :] = ax[:, 0]
    state_matrix[3, :] = y_coord
    state_matrix[4, :] = vy[:, 0]
    state_matrix[5, :] = ay[:, 0]

    measurement_matrix = np.zeros((2, len(t_sample)), dtype=np.float64)
    measurement_matrix[0, :] = odom_vx[:, 0]
    measurement_matrix[1, :] = odom_vy[:, 0]

    num_sequences = math.floor(len(t_sample) / sequence_length)
    usable_length = num_sequences * sequence_length

    # The training code expects tensors shaped as [batch, feature, time].
    state_matrix = state_matrix[:, :usable_length].reshape(6, num_sequences, sequence_length).transpose(1, 0, 2)
    measurement_matrix = measurement_matrix[:, :usable_length].reshape(2, num_sequences, sequence_length).transpose(1, 0, 2)

    state_tensor = torch.from_numpy(state_matrix).to(torch.float32)
    measurement_tensor = torch.from_numpy(measurement_matrix).to(torch.float32)
    measurement_tensor = torch.kron(torch.ones(adc_num, 1, dtype=torch.float32), measurement_tensor)
    return state_tensor, measurement_tensor


def generate_dataset(
    config: ExperimentConfig,
    system_model: SystemModel,
    output_dir: Path,
    raw_nclt_root: Path,
) -> DatasetBundle:
    if config.DataMode == "NCLT":
        train_x, train_y = preprocess_nclt(config.ADC_num, sequence_length=50, date_code="2012-01-22", raw_nclt_root=raw_nclt_root)
        cv_x, cv_y = preprocess_nclt(config.ADC_num, sequence_length=200, date_code="2012-01-22", raw_nclt_root=raw_nclt_root)
        test_x, test_y = preprocess_nclt(config.ADC_num, sequence_length=2000, date_code="2012-04-29", raw_nclt_root=raw_nclt_root)

        config.N_E = train_x.shape[0]
        config.N_CV = cv_x.shape[0]
        config.N_T = test_x.shape[0]
    else:
        system_model.generate_batch(config.N_E, config.T_E)
        train_x, train_y = system_model.Target, system_model.Measure

        system_model.generate_batch(config.N_CV, config.T_CV)
        cv_x, cv_y = system_model.Target, system_model.Measure

        system_model.generate_batch(config.N_T, config.T_T)
        test_x, test_y = system_model.Target, system_model.Measure

    dataset = DatasetBundle(train_x, train_y, cv_x, cv_y, test_x, test_y)
    dataset.save(output_dir)
    return dataset
