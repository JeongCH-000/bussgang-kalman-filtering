"""Training loops, checkpoint loading, and evaluation for experiment scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from pathlib import Path
import random
import time

import torch
import torch.nn as nn

from data import DatasetBundle
from filters import ONEBIT_PREPROCESS_FILTERS, build_filter, is_trainable_filter, normalize_filter_name
from settings import ExperimentConfig
from systems import SystemModel


@dataclass
class TrainingResult:
    checkpoint_path: Path
    best_validation_mse_db: float
    best_validation_step: int
    train_curve_db: list[float]
    validation_curve_db: list[float]


@dataclass
class EvaluationResult:
    mse_linear: float
    mse_db: float
    runtime_seconds: float
    runtime_human: str
    x_hat: torch.Tensor
    cov_hat: torch.Tensor | None


def prepare_measurements(filter_name: str, measurement: torch.Tensor) -> torch.Tensor:
    if normalize_filter_name(filter_name) in ONEBIT_PREPROCESS_FILTERS:
        return torch.sign(measurement)
    return measurement


def _torch_load_compat(checkpoint_path: Path, device: torch.device):
    load_kwargs = {"map_location": device}
    try:
        return torch.load(checkpoint_path, weights_only=False, **load_kwargs)
    except TypeError:
        return torch.load(checkpoint_path, **load_kwargs)


def _load_state_dict_compat(net: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    try:
        net.load_state_dict(state_dict)
        return
    except RuntimeError as error:
        model_state = net.state_dict()
        missing_keys = sorted(set(model_state.keys()) - set(state_dict.keys()))
        unexpected_keys = sorted(set(state_dict.keys()) - set(model_state.keys()))
        allowed_missing = {"prior_q", "prior_sigma", "prior_s"}
        if unexpected_keys or not set(missing_keys).issubset(allowed_missing):
            raise error
        net.load_state_dict(state_dict, strict=False)


def load_checkpoint(filter_name: str, filter_obj, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    payload = _torch_load_compat(checkpoint_path, device)
    if isinstance(payload, dict) and "state_dict" in payload:
        _load_state_dict_compat(filter_obj.net, payload["state_dict"])
    elif isinstance(payload, nn.Module):
        # Legacy notebook checkpoints were saved as full nn.Module objects. Keep the
        # unpickled module intact so non-state_dict runtime tensors remain available.
        filter_obj.net = payload
    elif hasattr(payload, "state_dict"):
        _load_state_dict_compat(filter_obj.net, payload.state_dict())
    else:
        _load_state_dict_compat(filter_obj.net, payload)
    filter_obj.net.eval()


class Trainer:
    def __init__(
        self,
        config: ExperimentConfig,
        filter_name: str,
        system_model: SystemModel,
        dataset: DatasetBundle,
        checkpoint_path: Path,
        device: torch.device,
    ) -> None:
        self.config = config
        self.filter_name = normalize_filter_name(filter_name)
        self.system_model = system_model
        self.device = device
        self.checkpoint_path = checkpoint_path

        self.model = build_filter(self.filter_name, config, system_model, device)
        if not hasattr(self.model, "net"):
            raise ValueError(f"{self.filter_name} does not support training.")

        self.train_x = dataset.train_x.to(device)
        self.train_y = prepare_measurements(self.filter_name, dataset.train_y.to(device))
        self.cv_x = dataset.cv_x.to(device)
        self.cv_y = prepare_measurements(self.filter_name, dataset.cv_y.to(device))

        self.batch_size = config.n_batch
        self.n_steps = config.n_steps
        self.valid_period = config.valid_period
        self.n_train = len(self.train_x)
        self.n_cv = len(self.cv_x)
        self.state_dim = self.train_x.shape[1]
        self.measure_dim = self.train_y.shape[1]
        self.loss_fn = nn.MSELoss(reduction="mean")

        self.MSE_train_linear_epoch: list[float] = []
        self.MSE_train_dB_epoch: list[float] = []
        self.MSE_cv_linear_epoch: list[float] = []
        self.MSE_cv_dB_epoch: list[float] = []
        self.MSE_cv_dB_opt = float("inf")
        self.MSE_cv_idx_opt = 0

        if self.filter_name in {"Split_BNet_Filter", "Split_KNet_Filter", "Split_KNet_OneBit_Filter"}:
            # Split models are trained by alternating updates between the two
            # subnetworks, matching the notebook procedure.
            self.network1 = [self.model.net.l1, self.model.net.GRU1, self.model.net.l2]
            self.network2 = [self.model.net.l3, self.model.net.GRU2, self.model.net.l4]
            params_1 = [{"params": module.parameters()} for module in self.network1]
            params_2 = [{"params": module.parameters()} for module in self.network2]
            self.optimizer_list = [
                torch.optim.Adam(params_1, lr=config.lr_split, weight_decay=config.wd_split),
                torch.optim.Adam(params_2, lr=config.lr_split, weight_decay=config.wd_split),
            ]
            self.unfreeze_net_current = 1
        else:
            self.optimizer = torch.optim.Adam(self.model.net.parameters(), lr=config.lr, weight_decay=config.wd)

    def fit(self) -> TrainingResult:
        num_params = sum(parameter.numel() for parameter in self.model.net.parameters() if parameter.requires_grad)
        print(f"Trainable parameters: {num_params}")

        if self.filter_name in {"Split_BNet_Filter", "Split_KNet_Filter", "Split_KNet_OneBit_Filter"}:
            self._fit_alternating()
        else:
            self._fit_standard()

        return TrainingResult(
            checkpoint_path=self.checkpoint_path,
            best_validation_mse_db=self.MSE_cv_dB_opt,
            best_validation_step=self.MSE_cv_idx_opt,
            train_curve_db=self.MSE_train_dB_epoch,
            validation_curve_db=self.MSE_cv_dB_epoch,
        )

    def _sample_indices(self) -> list[int]:
        if self.n_train >= self.batch_size:
            return random.sample(range(self.n_train), k=self.batch_size)
        return random.choices(range(self.n_train), k=self.batch_size)

    def _build_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = self.train_x.shape[2]
        train_in_batch = torch.zeros((self.batch_size, self.measure_dim, seq_len), device=self.device)
        train_target_batch = torch.zeros((self.batch_size, self.state_dim, seq_len), device=self.device)

        for batch_index, sample_index in enumerate(self._sample_indices()):
            train_in_batch[batch_index, :, :] = self.train_y[sample_index]
            train_target_batch[batch_index, :, :] = self.train_x[sample_index]
        return train_in_batch, train_target_batch

    def _forward_batch(self, input_batch: torch.Tensor, target_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_len = input_batch.shape[2]
        self.model.reset(self.batch_size, clean_history=True)
        self.model.state_post = target_batch[:, :, 0].unsqueeze(-1)

        for step in range(seq_len):
            self.model.filtering(input_batch[:, :, step].unsqueeze(2))

        state_history = self.model.state_history[:, :, -seq_len:]
        covariance_history = None if not hasattr(self.model, "cov_history") else self.model.cov_history[:, -seq_len:, :, :]
        return state_history, covariance_history

    def _fit_standard(self) -> None:
        for step in range(self.n_steps):
            self.optimizer.zero_grad()
            self.model.net.train()

            train_in_batch, train_target_batch = self._build_batch()
            x_out_training_batch, _ = self._forward_batch(train_in_batch, train_target_batch)

            loss_tensor = self.loss_fn(x_out_training_batch, train_target_batch)
            loss_value = loss_tensor.item()
            self.MSE_train_linear_epoch.append(loss_value)
            self.MSE_train_dB_epoch.append(10 * math.log10(loss_value))
            print(f"{step} MSE Training : {self.MSE_train_dB_epoch[-1]} [dB]")

            loss_tensor.backward()
            torch.nn.utils.clip_grad_norm_(self.model.net.parameters(), 1.0)
            self.optimizer.step()

            if step % self.valid_period == 0:
                self.validate()

    def _fit_alternating(self) -> None:
        for step in range(self.n_steps):
            if step > 0:
                self.unfreeze_net_current = 2 if self.unfreeze_net_current == 1 else 1

            optimizer = self.optimizer_list[self.unfreeze_net_current - 1]
            optimizer.zero_grad()
            self.model.net.train()

            train_in_batch, train_target_batch = self._build_batch()
            x_out_training_batch, _ = self._forward_batch(train_in_batch, train_target_batch)

            loss_tensor = self.loss_fn(x_out_training_batch, train_target_batch)
            loss_value = loss_tensor.item()
            self.MSE_train_linear_epoch.append(loss_value)
            self.MSE_train_dB_epoch.append(10 * math.log10(loss_value))
            print(f"{step} MSE Training : {self.MSE_train_dB_epoch[-1]} [dB]")

            loss_tensor.backward()
            torch.nn.utils.clip_grad_norm_(self.model.net.parameters(), 1.0)
            optimizer.step()

            if step % self.valid_period == 0:
                self.validate()

    def validate(self) -> None:
        seq_len = self.cv_x.shape[2]
        self.model.net.eval()
        self.model.reset(self.n_cv, clean_history=True)
        self.model.state_post = self.cv_x[:, :, 0].unsqueeze(-1).to(torch.float32)

        with torch.no_grad():
            for step in range(seq_len):
                self.model.filtering(self.cv_y[:, :, step].unsqueeze(2))

            x_out_cv_batch = self.model.state_history[:, :, -seq_len:]
            loss_value = self.loss_fn(x_out_cv_batch, self.cv_x).item()
            self.MSE_cv_linear_epoch.append(loss_value)
            self.MSE_cv_dB_epoch.append(10 * math.log10(loss_value))

            if self.MSE_cv_dB_epoch[-1] < self.MSE_cv_dB_opt:
                self.MSE_cv_dB_opt = self.MSE_cv_dB_epoch[-1]
                self.MSE_cv_idx_opt = (len(self.MSE_cv_dB_epoch) - 1) * self.valid_period
                self._save_checkpoint()

        print("-----------------Validation-----------------")
        print(f"Optimal idx: {self.MSE_cv_idx_opt} Optimal : {self.MSE_cv_dB_opt} [dB]")
        print("--------------------------------------------")

    def _save_checkpoint(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "filter_name": self.filter_name,
            "state_dict": self.model.net.state_dict(),
            "config": self.config.to_dict(),
            "best_validation_mse_db": self.MSE_cv_dB_opt,
            "best_validation_step": self.MSE_cv_idx_opt,
        }
        torch.save(payload, self.checkpoint_path)


def evaluate_filter(
    config: ExperimentConfig,
    filter_name: str,
    system_model: SystemModel,
    dataset: DatasetBundle,
    checkpoint_path: Path | None,
    device: torch.device,
) -> EvaluationResult:
    normalized_name = normalize_filter_name(filter_name)
    filter_obj = build_filter(normalized_name, config, system_model, device)
    if is_trainable_filter(normalized_name):
        if checkpoint_path is None:
            raise ValueError(f"{normalized_name} requires a checkpoint.")
        load_checkpoint(normalized_name, filter_obj, checkpoint_path, device)

    test_x = dataset.test_x.to(device)
    test_y = prepare_measurements(normalized_name, dataset.test_y.to(device))
    num_test = test_x.shape[0]
    seq_len = test_x.shape[2]

    loss_fn = torch.nn.MSELoss(reduction="mean")
    mse_arr = torch.zeros(num_test, device=device)

    start = time.monotonic()
    with torch.no_grad():
        filter_obj.reset(num_test, clean_history=True)
        filter_obj.state_post = test_x[:, :, 0].unsqueeze(-1).to(torch.float32)
        for step in range(seq_len):
            filter_obj.filtering(test_y[:, :, step].unsqueeze(2))
        x_hat = filter_obj.state_history[:, :, -seq_len:]
        cov_hat = None if not hasattr(filter_obj, "cov_history") else filter_obj.cov_history[:, -seq_len:, :, :]

    elapsed_seconds = time.monotonic() - start
    for index in range(num_test):
        mse_arr[index] = loss_fn(x_hat[index, :, :], test_x[index, :, :]).item()

    mse_linear = torch.mean(mse_arr).item()
    mse_db = 10 * math.log10(mse_linear)
    runtime = timedelta(seconds=elapsed_seconds)

    print(f"MSE Test: {mse_db} [dB]")
    print(f"Inference Time: {runtime}")

    return EvaluationResult(
        mse_linear=mse_linear,
        mse_db=mse_db,
        runtime_seconds=elapsed_seconds,
        runtime_human=str(runtime),
        x_hat=x_hat.detach().cpu(),
        cov_hat=None if cov_hat is None else cov_hat.detach().cpu(),
    )
