"""Neural network modules behind KalmanNet and Bussgang-style filters."""

from __future__ import annotations

import torch
import torch.nn as nn

from settings import ExperimentConfig


class EndToEndNet(nn.Module):
    def __init__(self, config: ExperimentConfig, state_dim: int, measurement_dim: int) -> None:
        super().__init__()

        self.in_mult_Net = config.in_mult_Net
        self.out_mult_Net = config.out_mult_Net
        self.batch_size = config.n_batch
        self.m = state_dim
        self.n = measurement_dim
        self.seq_len_input = 1

        self.register_buffer("prior_q", torch.eye(self.m, dtype=torch.float32))
        self.register_buffer("prior_sigma", torch.randn((self.m, self.m), dtype=torch.float32))
        self.register_buffer("prior_s", torch.randn((self.n, self.n), dtype=torch.float32))

        self.d_input_Q = self.m * self.in_mult_Net
        self.d_hidden_Q = self.m**2
        self.GRU_Q = nn.GRU(self.d_input_Q, self.d_hidden_Q)

        self.d_input_Sigma = self.d_hidden_Q + self.m * self.in_mult_Net
        self.d_hidden_Sigma = self.m**2
        self.GRU_Sigma = nn.GRU(self.d_input_Sigma, self.d_hidden_Sigma)

        self.d_input_S = self.n**2 + 2 * self.n * self.in_mult_Net
        self.d_hidden_S = self.n**2
        self.GRU_S = nn.GRU(self.d_input_S, self.d_hidden_S)

        self.d_input_FC1 = self.d_hidden_Sigma
        self.d_output_FC1 = self.n**2
        self.FC1 = nn.Sequential(nn.Linear(self.d_input_FC1, self.d_output_FC1), nn.ReLU())

        self.d_input_FC2 = self.d_hidden_S + self.d_hidden_Sigma
        self.d_output_FC2 = self.n * self.m
        self.d_hidden_FC2 = self.d_input_FC2 * self.out_mult_Net
        self.FC2 = nn.Sequential(
            nn.Linear(self.d_input_FC2, self.d_hidden_FC2),
            nn.ReLU(),
            nn.Linear(self.d_hidden_FC2, self.d_output_FC2),
        )

        self.d_input_FC3 = self.d_hidden_S + self.d_output_FC2
        self.d_output_FC3 = self.m**2
        self.FC3 = nn.Sequential(nn.Linear(self.d_input_FC3, self.d_output_FC3), nn.ReLU())

        self.d_input_FC4 = self.d_hidden_Sigma + self.d_output_FC3
        self.d_output_FC4 = self.d_hidden_Sigma
        self.FC4 = nn.Sequential(nn.Linear(self.d_input_FC4, self.d_output_FC4), nn.ReLU())

        self.d_input_FC5 = self.m
        self.d_output_FC5 = self.m * self.in_mult_Net
        self.FC5 = nn.Sequential(nn.Linear(self.d_input_FC5, self.d_output_FC5), nn.ReLU())

        self.d_input_FC6 = self.m
        self.d_output_FC6 = self.m * self.in_mult_Net
        self.FC6 = nn.Sequential(nn.Linear(self.d_input_FC6, self.d_output_FC6), nn.ReLU())

        self.d_input_FC7 = 2 * self.n
        self.d_output_FC7 = 2 * self.n * self.in_mult_Net
        self.FC7 = nn.Sequential(nn.Linear(self.d_input_FC7, self.d_output_FC7), nn.ReLU())

    def _runtime_device(self) -> torch.device:
        return next(self.parameters()).device

    def _resolve_prior(self, current_name: str, legacy_name: str, factory) -> torch.Tensor:
        tensor = getattr(self, current_name, None)
        if tensor is None:
            tensor = getattr(self, legacy_name, None)
        if tensor is None:
            tensor = factory()
        return tensor.to(self._runtime_device())

    def init_hidden(self, batch_size: int | None = None) -> None:
        if batch_size is not None:
            self.batch_size = batch_size
        device = self._runtime_device()
        # Legacy checkpoints were saved with differently cased prior names.
        prior_q = self._resolve_prior("prior_q", "prior_Q", lambda: torch.eye(self.m, dtype=torch.float32, device=device))
        prior_sigma = self._resolve_prior(
            "prior_sigma",
            "prior_Sigma",
            lambda: torch.randn((self.m, self.m), dtype=torch.float32, device=device),
        )
        prior_s = self._resolve_prior(
            "prior_s",
            "prior_S",
            lambda: torch.randn((self.n, self.n), dtype=torch.float32, device=device),
        )

        self.h_Q = prior_q.flatten().reshape(1, 1, -1).repeat(self.seq_len_input, self.batch_size, 1)
        self.h_Sigma = prior_sigma.flatten().reshape(1, 1, -1).repeat(self.seq_len_input, self.batch_size, 1)
        self.h_S = prior_s.flatten().reshape(1, 1, -1).repeat(self.seq_len_input, self.batch_size, 1)

    def forward(self, obs_diff: torch.Tensor, obs_innov_diff: torch.Tensor, fw_evol_diff: torch.Tensor, fw_update_diff: torch.Tensor) -> torch.Tensor:
        device = self._runtime_device()

        def expand_dim(tensor: torch.Tensor) -> torch.Tensor:
            expanded = torch.empty(self.seq_len_input, self.batch_size, tensor.shape[1], device=device, dtype=tensor.dtype)
            expanded[0, :, :] = tensor
            return expanded

        obs_diff = expand_dim(obs_diff)
        obs_innov_diff = expand_dim(obs_innov_diff)
        fw_evol_diff = expand_dim(fw_evol_diff)
        fw_update_diff = expand_dim(fw_update_diff)

        # This follows the staged GRU/MLP flow used in the original KalmanNet code.
        out_FC5 = self.FC5(fw_evol_diff)
        out_Q, self.h_Q = self.GRU_Q(out_FC5, self.h_Q)

        out_FC6 = self.FC6(fw_update_diff)
        out_Sigma, self.h_Sigma = self.GRU_Sigma(torch.cat((out_Q, out_FC6), 2), self.h_Sigma)

        out_FC1 = self.FC1(out_Sigma)
        out_FC7 = self.FC7(torch.cat((obs_diff, obs_innov_diff), 2))

        out_S, self.h_S = self.GRU_S(torch.cat((out_FC1, out_FC7), 2), self.h_S)
        out_FC2 = self.FC2(torch.cat((out_Sigma, out_S), 2))

        out_FC3 = self.FC3(torch.cat((out_S, out_FC2), 2))
        out_FC4 = self.FC4(torch.cat((out_Sigma, out_FC3), 2))
        self.h_Sigma = out_FC4

        return out_FC2.reshape((self.batch_size, self.m, self.n))


class SplitNet(nn.Module):
    def __init__(self, config: ExperimentConfig, state_dim: int, measurement_dim: int) -> None:
        super().__init__()

        self.nGRU = config.nGRU
        self.gru_scale_s = config.gru_scale_s
        self.gru_scale_k = config.gru_scale_k
        self.batch_size = config.n_batch
        self.m = state_dim
        self.n = measurement_dim

        hidden_1 = (self.m + self.n) * 10 * 8
        hidden_2 = (self.m * self.n) * 4

        self.input_dim_1 = (self.m * 2) + self.n + (self.m * self.n)
        self.input_dim_2 = (self.n * 2) + self.n + (self.m * self.n)
        self.output_dim_1 = self.m * self.m
        self.output_dim_2 = self.n * self.n

        self.l1 = nn.Sequential(nn.Linear(self.input_dim_1, hidden_1), nn.ReLU())

        self.gru_input_dim = hidden_1
        self.gru_hidden_dim = round(self.gru_scale_s * ((self.m * self.m) + (self.n * self.n)))
        self.gru_n_layer = self.nGRU
        self.seq_len_input = 1
        self.GRU1 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        self.l2 = nn.Sequential(nn.Linear(self.gru_hidden_dim, hidden_2), nn.ReLU(), nn.Linear(hidden_2, self.output_dim_1))

        self.l3 = nn.Sequential(nn.Linear(self.input_dim_2, hidden_1), nn.ReLU())
        self.GRU2 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        self.l4 = nn.Sequential(nn.Linear(self.gru_hidden_dim, hidden_2), nn.ReLU(), nn.Linear(hidden_2, self.output_dim_2))

    def init_hidden(self, batch_size: int | None = None) -> None:
        if batch_size is not None:
            self.batch_size = batch_size
        device = next(self.parameters()).device
        self.hn1 = torch.zeros(self.gru_n_layer, self.batch_size, self.gru_hidden_dim, device=device)
        self.hn2 = torch.zeros(self.gru_n_layer, self.batch_size, self.gru_hidden_dim, device=device)

    def forward(
        self,
        obs_diff: torch.Tensor,
        obs_innov_diff: torch.Tensor,
        fw_evol_diff: torch.Tensor,
        fw_update_diff: torch.Tensor,
        linearization_error: torch.Tensor,
        jacobian: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device

        input1 = torch.cat((fw_evol_diff, fw_update_diff, linearization_error, jacobian), dim=1).squeeze(-1)
        input2 = torch.cat((obs_innov_diff, obs_diff, linearization_error, jacobian), dim=1).squeeze(-1)

        l1_out = self.l1(input1)
        gru_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim, device=device)
        gru_in[0, :, :] = l1_out
        gru_out, self.hn1 = self.GRU1(gru_in, self.hn1)
        p_k = self.l2(gru_out).reshape((self.batch_size, self.m, self.m))

        l3_out = self.l3(input2)
        gru_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim, device=device)
        gru_in[0, :, :] = l3_out
        gru_out, self.hn2 = self.GRU2(gru_in, self.hn2)
        s_k_inv = self.l4(gru_out).reshape((self.batch_size, self.n, self.n))

        return p_k, s_k_inv
