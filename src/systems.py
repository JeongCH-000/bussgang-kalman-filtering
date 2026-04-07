"""State-space system definitions used by the paper's Lorenz and NCLT tasks."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor
from torch.distributions.multivariate_normal import MultivariateNormal

from settings import ExperimentConfig


def gaussian_error(covariance: Tensor, batch_size: int) -> Tensor:
    mean = torch.zeros(batch_size, covariance.size(0), device=covariance.device, dtype=covariance.dtype)
    distribution = MultivariateNormal(loc=mean, covariance_matrix=covariance)
    return distribution.rsample().view(batch_size, covariance.size(0), 1)


class LorenzAttractor:
    def __init__(self, config: ExperimentConfig) -> None:
        adc_num = config.ADC_num
        self.m = 3
        self.n = 3 * adc_num

        self.m1x_0 = torch.ones(self.m, 1, dtype=torch.float32)
        self.m2x_0 = torch.eye(self.m, dtype=torch.float32)

        self.Q_structure = torch.eye(self.m, dtype=torch.float32)
        self.R_structure = torch.eye(self.n, dtype=torch.float32)

        self.delta_t = 0.02
        self.J = 5
        self.J_mod = 1
        self.C = torch.tensor(
            [[-10.0, 10.0, 0.0], [28.0, -1.0, 0.0], [0.0, 0.0, -8.0 / 3.0]],
            dtype=torch.float32,
        )
        self.H_matrix = torch.kron(torch.ones(adc_num, 1, dtype=torch.float32), torch.eye(self.m, dtype=torch.float32))

        roll = yaw = pitch = 3.0 * (math.pi / 180.0)
        rx = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, math.cos(roll), -math.sin(roll)], [0.0, math.sin(roll), math.cos(roll)]],
            dtype=torch.float32,
        )
        ry = torch.tensor(
            [[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]],
            dtype=torch.float32,
        )
        rz = torch.tensor(
            [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        self.RotMatrix = torch.mm(torch.mm(rz, ry), rx)
        self.H_rotate = torch.kron(torch.ones(adc_num, 1, dtype=torch.float32), self.RotMatrix)

    def _lorenz_transition(self, x: Tensor, order: int, rotate: bool = False, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        # This matches the original notebook implementation: a truncated matrix
        # exponential around the local Lorenz Jacobian.
        bx = torch.zeros((x.shape[0], self.m, self.m), device=x.device, dtype=x.dtype)
        bx[:, 1, 0] = -x[:, 2, 0]
        bx[:, 1, 2] = -x[:, 0, 0]
        bx[:, 2, 0] = x[:, 1, 0]
        bx[:, 2, 1] = x[:, 0, 0]
        a = bx + self.C.to(x.device, x.dtype)

        f_jacobian = torch.eye(self.m, device=x.device, dtype=x.dtype).reshape(1, self.m, self.m).repeat(x.shape[0], 1, 1)
        for power in range(1, order + 1):
            term = torch.matrix_power(a * self.delta_t, power) / math.factorial(power)
            f_jacobian = f_jacobian + term

        if rotate:
            rotation = self.RotMatrix.to(x.device, x.dtype).reshape(1, self.m, self.m).repeat(x.shape[0], 1, 1)
            f_jacobian = torch.bmm(rotation, f_jacobian)

        prediction = torch.bmm(f_jacobian, x)
        if jacobian:
            return prediction, f_jacobian
        return prediction

    def f(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        return self._lorenz_transition(x, order=self.J, rotate=False, jacobian=jacobian)

    def fInacc(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        return self._lorenz_transition(x, order=self.J_mod, rotate=False, jacobian=jacobian)

    def fRotate(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        return self._lorenz_transition(x, order=self.J, rotate=True, jacobian=jacobian)

    def h(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        h_jacobian = self.H_matrix.to(x.device, x.dtype).reshape(1, self.n, self.m).repeat(x.shape[0], 1, 1)
        prediction = torch.bmm(h_jacobian, x)
        if jacobian:
            return prediction, h_jacobian
        return prediction

    def hRotate(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        h_jacobian = self.H_rotate.to(x.device, x.dtype).reshape(1, self.n, self.m).repeat(x.shape[0], 1, 1)
        prediction = torch.bmm(h_jacobian, x)
        if jacobian:
            return prediction, h_jacobian
        return prediction


class NCLTModel:
    def __init__(self, config: ExperimentConfig) -> None:
        adc_num = config.ADC_num
        self.m = 6
        self.n = 2 * adc_num

        self.m1x_0 = torch.zeros(self.m, 1, dtype=torch.float32)
        self.m2x_0 = torch.zeros(self.m, self.m, dtype=torch.float32)

        dt = 1.0
        q_matrix = torch.tensor(
            [[0.25 * dt**4, 0.5 * dt**3, 0.5 * dt**2], [0.5 * dt**3, dt**2, dt], [0.5 * dt**2, dt, 1.0]],
            dtype=torch.float32,
        )
        self.Q_structure = torch.kron(torch.eye(2, dtype=torch.float32), q_matrix)
        self.R_structure = torch.eye(self.n, dtype=torch.float32)

        f_matrix = torch.tensor([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]], dtype=torch.float32)
        h_matrix = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        self.F_matrix = torch.kron(torch.eye(2, dtype=torch.float32), f_matrix)
        self.H_matrix = torch.kron(torch.ones(adc_num, 1, dtype=torch.float32), torch.kron(torch.eye(2, dtype=torch.float32), h_matrix))

    def f(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        f_jacobian = self.F_matrix.to(x.device, x.dtype).reshape(1, self.m, self.m).repeat(x.shape[0], 1, 1)
        prediction = torch.bmm(f_jacobian, x)
        if jacobian:
            return prediction, f_jacobian
        return prediction

    def h(self, x: Tensor, jacobian: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        h_jacobian = self.H_matrix.to(x.device, x.dtype).reshape(1, self.n, self.m).repeat(x.shape[0], 1, 1)
        prediction = torch.bmm(h_jacobian, x)
        if jacobian:
            return prediction, h_jacobian
        return prediction


class SystemModel:
    def __init__(
        self,
        m: int,
        n: int,
        transition_fn: Callable[..., Tensor],
        measurement_fn: Callable[..., Tensor],
        q2: float,
        q_structure: Tensor,
        r2: float,
        r_structure: Tensor,
        noise_type: str,
    ) -> None:
        self.m = m
        self.n = n
        self.f = transition_fn
        self.h = measurement_fn
        self.Q = float(q2) * q_structure.to(torch.float32)

        if (noise_type or "").strip().lower() == "heterogeneous":
            diagonal = torch.empty((self.n, 1), dtype=torch.float32).uniform_(float(q2) * 10.0, float(r2))
            self.R = diagonal * r_structure.to(torch.float32)
        else:
            self.R = float(r2) * r_structure.to(torch.float32)

    def init_sequence(self, m1x_0: Tensor, m2x_0: Tensor) -> None:
        self.m1x_0 = m1x_0.to(torch.float32)
        self.m2x_0 = m2x_0.to(torch.float32)

    def set_measurement_covariance_from(self, reference: "SystemModel") -> None:
        self.R = reference.R[: self.n, : self.n].clone()

    def generate_batch(self, data_size: int, sequence_length: int) -> None:
        self.m1x_0_batch = self.m1x_0.view(1, self.m, 1).expand(data_size, -1, 1)
        self.x_prev = self.m1x_0_batch

        self.Target = torch.empty(data_size, self.m, sequence_length, dtype=torch.float32)
        self.Measure = torch.empty(data_size, self.n, sequence_length, dtype=torch.float32)

        for index in range(sequence_length):
            xt = self.f(self.x_prev) + gaussian_error(self.Q, data_size)
            yt = self.h(xt) + gaussian_error(self.R, data_size)
            self.x_prev = xt
            self.Target[:, :, index] = xt.squeeze(-1)
            self.Measure[:, :, index] = yt.squeeze(-1)


def build_parameter_model(config: ExperimentConfig) -> LorenzAttractor | NCLTModel:
    if config.DataMode == "Lorenz_Attractor":
        return LorenzAttractor(config)
    if config.DataMode == "NCLT":
        return NCLTModel(config)
    raise ValueError(f"Unsupported data mode: {config.DataMode}")


def build_system_model(config: ExperimentConfig, q2: float, r2: float, variant: str = "full") -> SystemModel:
    params = build_parameter_model(config)

    if config.DataMode == "Lorenz_Attractor":
        # The mismatch study swaps either the transition or observation model
        # while keeping the same dataset/noise pair.
        transition_map = {
            "full": params.f,
            "state_j": params.fInacc,
            "state_rot": params.fRotate,
            "obs_rot": params.f,
        }
        measurement_map = {
            "full": params.h,
            "state_j": params.h,
            "state_rot": params.h,
            "obs_rot": params.hRotate,
        }
        if variant not in transition_map:
            raise ValueError(f"Unsupported Lorenz variant: {variant}")
        transition_fn = transition_map[variant]
        measurement_fn = measurement_map[variant]
    elif config.DataMode == "NCLT":
        if variant != "full":
            raise ValueError("NCLT only supports the 'full' system variant.")
        transition_fn = params.f
        measurement_fn = params.h
    else:
        raise ValueError(f"Unsupported data mode: {config.DataMode}")

    system_model = SystemModel(
        params.m,
        params.n,
        transition_fn,
        measurement_fn,
        q2,
        params.Q_structure,
        r2,
        params.R_structure,
        config.noise_type,
    )
    system_model.init_sequence(params.m1x_0, params.m2x_0)
    return system_model
