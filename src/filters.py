"""Classical and neural filter wrappers with notebook-compatible interfaces."""

from __future__ import annotations

import math

import torch

from networks import EndToEndNet, SplitNet
from settings import ExperimentConfig
from systems import SystemModel


FILTER_NAME_ALIASES = {
    "SplitKNet_Filter": "Split_KNet_Filter",
    "SplitKNet_OneBit_Filter": "Split_KNet_OneBit_Filter",
    "SplitBNet_Filter": "Split_BNet_Filter",
}

TRAINABLE_FILTERS = {
    "KNet_general_Filter",
    "KNet_OneBit_Filter",
    "BNet_Filter",
    "BNet_Filter_zero_threshold",
    "Split_KNet_Filter",
    "Split_KNet_OneBit_Filter",
    "Split_BNet_Filter",
}

ONEBIT_PREPROCESS_FILTERS = {
    "EKF_OneBit_Filter",
    "KNet_OneBit_Filter",
    "Split_KNet_OneBit_Filter",
}


def normalize_filter_name(filter_name: str) -> str:
    return FILTER_NAME_ALIASES.get(filter_name, filter_name)


def is_trainable_filter(filter_name: str) -> bool:
    return normalize_filter_name(filter_name) in TRAINABLE_FILTERS


def _init_hidden_compat(net: torch.nn.Module, batch_size: int) -> None:
    net.batch_size = batch_size
    try:
        net.init_hidden(batch_size)
    except TypeError:
        # Some legacy unpickled modules still expose the older no-arg signature.
        net.init_hidden()


class EKF_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n
        self.GSSModel = system_model

        self.init_state = system_model.m1x_0.to(device)
        self.init_cov = system_model.m2x_0.to(device)
        self.Q = system_model.Q.to(device)
        self.R = system_model.R.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.cov_post = self.init_cov.detach().clone().reshape(1, self.m, self.m).repeat(batch_size, 1, 1)
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
            self.cov_history = self.init_cov.detach().clone().reshape(1, 1, self.m, self.m).repeat(batch_size, 1, 1, 1)

    def filtering(self, observation: torch.Tensor) -> None:
        with torch.no_grad():
            x_predict, f_jacobian = self.GSSModel.f(self.state_post, jacobian=True)
            sigma_pred = self.sym(torch.bmm(f_jacobian, torch.bmm(self.cov_post, torch.transpose(f_jacobian, 1, 2))) + self.Q)

            y_predict, h_jacobian = self.GSSModel.h(x_predict, jacobian=True)
            s_pred = self.sym(torch.bmm(h_jacobian, torch.bmm(sigma_pred, torch.transpose(h_jacobian, 1, 2))) + self.R)
            residual = (observation - y_predict).to(torch.float32)

            kalman_gain = torch.bmm(sigma_pred, torch.bmm(torch.transpose(h_jacobian, 1, 2), torch.linalg.inv(s_pred)))
            x_post = x_predict + torch.bmm(kalman_gain, residual)
            cov_post = self.sym(sigma_pred - torch.bmm(kalman_gain, torch.bmm(s_pred, torch.transpose(kalman_gain, 1, 2))))

            self.state_post = x_post.detach().clone()
            self.cov_post = cov_post.detach().clone()
            self.state_history = torch.cat((self.state_history, x_post), -1)
            self.cov_history = torch.cat((self.cov_history, cov_post.unsqueeze(1)), 1)

    @staticmethod
    def sym(matrix: torch.Tensor) -> torch.Tensor:
        return (matrix + torch.transpose(matrix, 1, 2)) / 2.0


class KNet_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n
        self.GSSModel = system_model

        self.net = EndToEndNet(config, system_model.m, self.n).to(device)
        self.init_state = system_model.m1x_0.to(device)
        self.init_cov = system_model.m2x_0.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.dnn_first = True
        _init_hidden_compat(self.net, batch_size)

        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.cov_post = self.init_cov.detach().clone().reshape(1, self.m, self.m).repeat(batch_size, 1, 1)
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
            self.cov_history = self.init_cov.detach().clone().reshape(1, 1, self.m, self.m).repeat(batch_size, 1, 1, 1)

    def filtering(self, observation: torch.Tensor) -> None:
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_predict = self.GSSModel.f(self.state_post)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = observation.detach().clone()

        y_predict = self.GSSModel.h(x_predict)
        residual = (observation - y_predict).to(torch.float32)
        residual_in = residual.squeeze(-1)
        state_innovation = (self.state_post - self.state_pred_past).squeeze(-1)
        diff_state = (self.state_post - self.state_post_past).squeeze(-1)
        diff_obs = (observation - self.obs_past).squeeze(-1).to(torch.float32)

        kalman_gain = self.net(diff_obs, residual_in, diff_state, state_innovation)
        x_post = x_predict + torch.bmm(kalman_gain, residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = observation.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), -1)


class BKF_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n
        self.GSSModel = system_model

        self.init_state = system_model.m1x_0.to(device)
        self.init_cov = system_model.m2x_0.to(device)
        self.Q = system_model.Q.to(device)
        self.R = system_model.R.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.cov_post = self.init_cov.detach().clone().reshape(1, self.m, self.m).repeat(batch_size, 1, 1)
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
            self.cov_history = self.init_cov.detach().clone().reshape(1, 1, self.m, self.m).repeat(batch_size, 1, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        with torch.no_grad():
            x_predict, f_jacobian = self.GSSModel.f(self.state_post, jacobian=True)
            sigma_pred = self.sym(torch.bmm(f_jacobian, torch.bmm(self.cov_post, torch.transpose(f_jacobian, 1, 2))) + self.Q)

            y_predict, h_jacobian = self.GSSModel.h(x_predict, jacobian=True)
            observation = torch.sign(measure - y_predict).to(torch.float32)

            p_pred = self.sym(torch.bmm(h_jacobian, torch.bmm(sigma_pred, torch.transpose(h_jacobian, 1, 2))) + self.R)
            diag = p_pred.diagonal(dim1=-2, dim2=-1)
            diag_rsqrt = diag.rsqrt()
            p_rsqrt = torch.diag_embed(diag_rsqrt)
            p_norm = p_pred * diag_rsqrt.unsqueeze(-1) * diag_rsqrt.unsqueeze(-2)
            p_norm.diagonal(dim1=-2, dim2=-1).fill_(1)

            # Bussgang linearization maps the one-bit observation model back to a
            # covariance form that can be filtered with a Kalman-style update.
            s_pred = self.sym(2.0 / math.pi * torch.asin(p_norm))
            bussgang = math.sqrt(2.0 / math.pi) * p_rsqrt
            a_matrix = torch.bmm(bussgang, h_jacobian)
            gain = torch.bmm(sigma_pred, torch.bmm(torch.transpose(a_matrix, 1, 2), torch.linalg.inv(s_pred)))

            x_post = x_predict + torch.bmm(gain, observation)
            cov_post = sigma_pred - torch.bmm(gain, torch.bmm(s_pred, torch.transpose(gain, 1, 2)))

            self.state_post = x_post.detach().clone()
            self.cov_post = cov_post.detach().clone()
            self.state_history = torch.cat((self.state_history, x_post), -1)
            self.cov_history = torch.cat((self.cov_history, cov_post.unsqueeze(1)), 1)

    @staticmethod
    def sym(matrix: torch.Tensor) -> torch.Tensor:
        return (matrix + torch.transpose(matrix, 1, 2)) / 2.0


class BKF_Filter_reduced:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n
        self.GSSModel = system_model

        self.init_state = system_model.m1x_0.to(device)
        self.init_cov = system_model.m2x_0.to(device)
        self.Q = system_model.Q.to(device)
        self.R = system_model.R.to(device)
        self.ADC_num = config.ADC_num

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.cov_post = self.init_cov.detach().clone().reshape(1, self.m, self.m).repeat(batch_size, 1, 1)
        self.A_func = (
            1.0 / self.ADC_num * torch.kron(torch.ones(batch_size, 1, self.ADC_num, device=self.device), torch.eye(self.n // self.ADC_num, device=self.device))
        )
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
            self.cov_history = self.init_cov.detach().clone().reshape(1, 1, self.m, self.m).repeat(batch_size, 1, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        with torch.no_grad():
            x_predict, f_jacobian = self.GSSModel.f(self.state_post, jacobian=True)
            sigma_pred = self.sym(torch.bmm(f_jacobian, torch.bmm(self.cov_post, torch.transpose(f_jacobian, 1, 2))) + self.Q)

            y_predict, h_jacobian = self.GSSModel.h(x_predict, jacobian=True)
            observation = torch.sign(measure - y_predict).to(torch.float32)
            obs_reduced = torch.bmm(self.A_func, observation)

            p_pred = self.sym(torch.bmm(h_jacobian, torch.bmm(sigma_pred, torch.transpose(h_jacobian, 1, 2))) + self.R)
            diag = p_pred.diagonal(dim1=-2, dim2=-1)
            diag_rsqrt = diag.rsqrt()
            p_rsqrt = torch.diag_embed(diag_rsqrt)
            p_norm = p_pred * diag_rsqrt.unsqueeze(-1) * diag_rsqrt.unsqueeze(-2)
            p_norm.diagonal(dim1=-2, dim2=-1).fill_(1)

            s_pred = torch.bmm(self.A_func, torch.bmm(self.sym(2.0 / math.pi * torch.asin(p_norm)), torch.transpose(self.A_func, 1, 2)))
            bussgang = math.sqrt(2.0 / math.pi) * p_rsqrt
            a_matrix = torch.bmm(self.A_func, torch.bmm(bussgang, h_jacobian))
            gain = torch.bmm(sigma_pred, torch.bmm(torch.transpose(a_matrix, 1, 2), torch.linalg.inv(s_pred)))

            x_post = x_predict + torch.bmm(gain, obs_reduced)
            cov_post = sigma_pred - torch.bmm(gain, torch.bmm(s_pred, torch.transpose(gain, 1, 2)))

            self.state_post = x_post.detach().clone()
            self.cov_post = cov_post.detach().clone()
            self.state_history = torch.cat((self.state_history, x_post), -1)
            self.cov_history = torch.cat((self.cov_history, cov_post.unsqueeze(1)), 1)

    @staticmethod
    def sym(matrix: torch.Tensor) -> torch.Tensor:
        return (matrix + torch.transpose(matrix, 1, 2)) / 2.0


class BNet_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n // config.ADC_num
        self.ADC_num = config.ADC_num
        self.GSSModel = system_model

        self.net = EndToEndNet(config, system_model.m, self.n).to(device)
        self.init_state = system_model.m1x_0.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.dnn_first = True
        _init_hidden_compat(self.net, batch_size)

        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.A_func = (
            1.0 / self.ADC_num * torch.kron(torch.ones(batch_size, 1, self.ADC_num, device=self.device), torch.eye(self.n, device=self.device))
        )
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_predict = self.GSSModel.f(self.state_post)
        y_predict, _ = self.GSSModel.h(x_predict, jacobian=True)
        # Repeated sensors are averaged into a reduced observation before the
        # network predicts a correction gain.
        observation = torch.sign(measure - y_predict).to(torch.float32)
        obs_reduced = torch.bmm(self.A_func, observation)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = torch.bmm(self.A_func, torch.sign(measure.to(torch.float32) - self.GSSModel.h(x_predict)).to(torch.float32))

        residual = obs_reduced.to(torch.float32)
        state_innovation = (self.state_post - self.state_pred_past).squeeze(-1)
        diff_state = (self.state_post - self.state_post_past).squeeze(-1)
        diff_obs = (obs_reduced - self.obs_past).squeeze(-1).to(torch.float32)

        gain = self.net(diff_obs, residual.squeeze(-1), diff_state, state_innovation)
        x_post = x_predict + torch.bmm(gain, residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = obs_reduced.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post), -1)


class BNet_Filter_zero_threshold:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n // config.ADC_num
        self.ADC_num = config.ADC_num
        self.GSSModel = system_model

        self.net = EndToEndNet(config, system_model.m, self.n).to(device)
        self.init_state = system_model.m1x_0.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.dnn_first = True
        _init_hidden_compat(self.net, batch_size)

        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.A_func = (
            1.0 / self.ADC_num * torch.kron(torch.ones(batch_size, 1, self.ADC_num, device=self.device), torch.eye(self.n, device=self.device))
        )
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_predict = self.GSSModel.f(self.state_post)
        observation = torch.sign(measure).to(torch.float32)
        obs_reduced = torch.bmm(self.A_func, observation)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = torch.bmm(self.A_func, torch.sign(measure.to(torch.float32)))

        residual = obs_reduced.to(torch.float32)
        state_innovation = (self.state_post - self.state_pred_past).squeeze(-1)
        diff_state = (self.state_post - self.state_post_past).squeeze(-1)
        diff_obs = (obs_reduced - self.obs_past).squeeze(-1).to(torch.float32)

        gain = self.net(diff_obs, residual.squeeze(-1), diff_state, state_innovation)
        x_post = x_predict + torch.bmm(gain, residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = obs_reduced.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post), -1)


class SplitBNet_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n // config.ADC_num
        self.ADC_num = config.ADC_num
        self.GSSModel = system_model

        self.net = SplitNet(config, system_model.m, self.n).to(device)
        self.init_state = system_model.m1x_0.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.dnn_first = True
        _init_hidden_compat(self.net, batch_size)

        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.A_func = (
            1.0 / self.ADC_num * torch.kron(torch.ones(batch_size, 1, self.ADC_num, device=self.device), torch.eye(self.n, device=self.device))
        )
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_predict = self.GSSModel.f(self.state_post)
        y_predict, h_jacobian = self.GSSModel.h(x_predict, jacobian=True)
        observation = torch.sign(measure - y_predict).to(torch.float32)
        obs_reduced = torch.bmm(self.A_func, observation)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = torch.bmm(self.A_func, torch.sign(measure.to(torch.float32) - self.GSSModel.h(x_predict)).to(torch.float32))

        state_innovation = self.state_post_past - self.state_pred_past
        residual = obs_reduced.to(torch.float32)
        diff_state = self.state_post - self.state_post_past
        diff_obs = obs_reduced - self.obs_past
        linearization_error = obs_reduced - torch.bmm(torch.bmm(self.A_func, h_jacobian), x_predict)
        h_jacobian_in = torch.bmm(self.A_func, h_jacobian).reshape((h_jacobian.shape[0], -1, 1))

        p_k, s_k_inv = self.net(diff_obs, residual, state_innovation, diff_state, linearization_error, h_jacobian_in)
        gain = torch.bmm(torch.bmm(p_k, torch.transpose(h_jacobian, 1, 2)), s_k_inv)
        x_post = x_predict + torch.bmm(gain, residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = obs_reduced.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), -1)


class SplitKNet_Filter:
    def __init__(self, config: ExperimentConfig, system_model: SystemModel, device: torch.device) -> None:
        self.device = device
        self.m = system_model.m
        self.n = system_model.n // config.ADC_num
        self.ADC_num = config.ADC_num
        self.GSSModel = system_model

        self.net = SplitNet(config, system_model.m, self.n).to(device)
        self.init_state = system_model.m1x_0.to(device)

    def reset(self, batch_size: int, clean_history: bool = False) -> None:
        self.dnn_first = True
        _init_hidden_compat(self.net, batch_size)

        self.state_post = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)
        self.A_func = (
            1.0 / self.ADC_num * torch.kron(torch.ones(batch_size, 1, self.ADC_num, device=self.device), torch.eye(self.n, device=self.device))
        )
        if clean_history:
            self.state_history = self.init_state.detach().clone().reshape(1, self.m, 1).repeat(batch_size, 1, 1)

    def filtering(self, measure: torch.Tensor) -> None:
        if self.dnn_first:
            self.state_post_past = self.state_post.detach().clone()

        x_predict = self.GSSModel.f(self.state_post)
        _, h_jacobian = self.GSSModel.h(x_predict, jacobian=True)
        observation = measure.to(torch.float32)
        obs_reduced = torch.bmm(self.A_func, observation)

        if self.dnn_first:
            self.state_pred_past = x_predict.detach().clone()
            self.obs_past = torch.bmm(self.A_func, torch.sign(measure).to(torch.float32))

        state_innovation = self.state_post_past - self.state_pred_past
        residual = obs_reduced - self.GSSModel.h(x_predict)
        diff_state = self.state_post - self.state_post_past
        diff_obs = obs_reduced - self.obs_past
        linearization_error = obs_reduced - torch.bmm(torch.bmm(self.A_func, h_jacobian), x_predict)
        h_jacobian_in = torch.bmm(self.A_func, h_jacobian).reshape((h_jacobian.shape[0], -1, 1))

        p_k, s_k_inv = self.net(diff_obs, residual, state_innovation, diff_state, linearization_error, h_jacobian_in)
        gain = torch.bmm(torch.bmm(p_k, torch.transpose(h_jacobian, 1, 2)), s_k_inv)
        x_post = x_predict + torch.bmm(gain, residual)

        self.dnn_first = False
        self.state_pred_past = x_predict.detach().clone()
        self.state_post_past = self.state_post.detach().clone()
        self.obs_past = obs_reduced.detach().clone()
        self.state_post = x_post.detach().clone()
        self.state_history = torch.cat((self.state_history, x_post.clone()), -1)


def build_filter(filter_name: str, config: ExperimentConfig, system_model: SystemModel, device: torch.device):
    normalized = normalize_filter_name(filter_name)
    if normalized in {"EKF_general_Filter", "EKF_OneBit_Filter"}:
        return EKF_Filter(config, system_model, device)
    if normalized in {"KNet_general_Filter", "KNet_OneBit_Filter"}:
        return KNet_Filter(config, system_model, device)
    if normalized == "BKF_Filter":
        return BKF_Filter(config, system_model, device)
    if normalized == "BKF_Filter_reduced":
        return BKF_Filter_reduced(config, system_model, device)
    if normalized == "BNet_Filter":
        return BNet_Filter(config, system_model, device)
    if normalized == "BNet_Filter_zero_threshold":
        return BNet_Filter_zero_threshold(config, system_model, device)
    if normalized in {"Split_KNet_Filter", "Split_KNet_OneBit_Filter"}:
        return SplitKNet_Filter(config, system_model, device)
    if normalized == "Split_BNet_Filter":
        return SplitBNet_Filter(config, system_model, device)
    raise ValueError(f"Unsupported filter: {filter_name}")
