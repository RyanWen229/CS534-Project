"""Paper-backed airport encoders adapted to the project's flight-level task.

STPN executes the author's backbone. LSTM and DST-GAT are PyTorch ports of the
layer layouts in junzis/atdelay notebooks. All use a shared flight readout and
the project's frozen graph/history; these are adaptations, not original-task
reproductions. See docs/paper_baselines.md for provenance and differences.
"""
from __future__ import annotations

import hashlib
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn


STPN_URL = "https://raw.githubusercontent.com/Kaimaoge/STPN/main/model.py"
STPN_SHA256 = "8bc077289f3f96c1686f25d1fe0aa71497cf0bf50ab4fbb82aa1a90ebf759809"


def _contiguous_batchnorm_gradient(module, gradients):
    # PyTorch 2.8 Metal BatchNorm backward requires contiguous upstream gradients.
    return tuple(gradient.contiguous() if gradient is not None else None for gradient in gradients)


def _contiguous_batchnorm_input(module, inputs):
    return (inputs[0].contiguous(),)


def load_stpn(path):
    """Verify external code before loading; repair two hard-coded CUDA devices."""
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != STPN_SHA256:
        raise ValueError("STPN source checksum mismatch; review upstream before updating the pin")
    code = source.decode().replace(
        "nn.parameter.Parameter(torch.randn(1,),requires_grad=True).to('cuda')",
        "nn.parameter.Parameter(torch.randn(1,),requires_grad=True)",
    ).replace("torch.arange(0, self.d_model, 2).to('cuda')",
              "torch.arange(0, self.d_model, 2, device=x.device)")
    module = types.ModuleType("external_stpn")
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module.STPN


class AirportPool(nn.Module):
    """Same mean-over-cells input adaptation as the existing airport proxy."""

    def __init__(self, graph):
        super().__init__()
        self.num_airports = graph.num_airports
        self.register_buffer("cell_airport", torch.as_tensor(graph.cell_airport_ids))
        counts = np.maximum(np.bincount(graph.cell_airport_ids, minlength=graph.num_airports), 1)
        self.register_buffer("counts", torch.tensor(counts, dtype=torch.float32))

    def forward(self, cells):
        b, v, k, f = cells.shape
        airports = cells.new_zeros(b, self.num_airports, k, f)
        airports.index_add_(1, self.cell_airport, cells)
        return airports / self.counts[None, :, None, None]


class FlightReadout(nn.Module):
    def __init__(self, graph, state_dim, flight_dim, cfg):
        super().__init__()
        self.carrier = nn.Embedding(graph.num_carriers, cfg.emb_dim_carrier)
        self.airport = nn.Embedding(graph.num_airports, cfg.emb_dim_airport)
        width = 2 * state_dim + flight_dim + cfg.emb_dim_carrier + 2 * cfg.emb_dim_airport
        self.net = nn.Sequential(nn.Linear(width, 128), nn.GELU(),
                                 nn.Dropout(cfg.dropout), nn.Linear(128, 1))

    def forward(self, states, batch):
        snap, origin, dest = (batch[key] for key in ("flight_snap", "flight_origin", "flight_dest"))
        features = torch.cat([states[snap, origin], states[snap, dest], batch["flight_num"],
                              self.carrier(batch["flight_carrier"]), self.airport(origin),
                              self.airport(dest)], dim=-1)
        return self.net(features).squeeze(-1)


class PaperSTPN(nn.Module):
    def __init__(self, graph, cell_dim, flight_dim, cfg, source_path):
        super().__init__()
        self.pool = AirportPool(graph)
        # Three frozen training-only diffusion supports: route, reverse route,
        # geographic affinity. The author's diffusion operator uses src -> dst.
        src, dst = graph.apt_edge_index
        route = np.zeros((graph.num_airports, graph.num_airports), np.float32)
        geo = np.zeros_like(route)
        route[src, dst] = np.expm1(graph.apt_edge_attr[:, 0] * 10) * graph.apt_edge_attr[:, 2]
        geo[src, dst] = graph.apt_edge_attr[:, 1]
        for i, matrix in enumerate((route, route.T.copy(), geo)):
            matrix = matrix + np.eye(graph.num_airports, dtype=np.float32)
            matrix /= matrix.sum(axis=1, keepdims=True)
            self.register_buffer(f"support_{i}", torch.from_numpy(matrix))
        self.encoder = load_stpn(source_path)(
            h_layers=2, in_channels=cell_dim, hidden_channels=[128, 64, 32],
            out_channels=32, emb_size=16, dropout=cfg.dropout, heads=2,
            support_len=3, order=2, use_se=False, use_cov=False)
        # Upstream constructs a residual branch in its final layer but never
        # uses it in the output. Exclude that dead branch from optimization.
        self.encoder.final_conv.residual.requires_grad_(False)
        self.encoder.final_conv.prelu.requires_grad_(False)
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.register_forward_pre_hook(_contiguous_batchnorm_input)
                module.register_full_backward_pre_hook(_contiguous_batchnorm_gradient)
        self.readout = FlightReadout(graph, 32, flight_dim, cfg)

    def forward(self, batch):
        # Upstream learnEmbedding computes exp(arange(0, 16, 2) * factor), which can
        # exceed FP16 max (65,504) under CUDA autocast; force FP32 matching MPS/CPU.
        with torch.amp.autocast("cuda", enabled=False):
            x = self.pool(batch["cell_seq"].float()).permute(0, 3, 1, 2)
            b, _, _, k = x.shape
            # Relative hours only: no flight labels or observations beyond cutoff.
            t_in = torch.arange(k, device=x.device, dtype=torch.float32)[None].expand(b, -1) / 23
            t_out = torch.full((b, 1), k / 23, device=x.device, dtype=torch.float32)
            supports = [getattr(self, f"support_{i}") for i in range(3)]
            states = self.encoder(x, t_in, supports, t_out, None).squeeze(-1).transpose(1, 2)
            return self.readout(states, batch)


class SpatialGAT(nn.Module):
    """Additive GAT with concatenated heads, per-history-bin airport attention."""

    def __init__(self, graph, cell_dim, channels=10, heads=10):
        super().__init__()
        self.channels, self.heads = channels, heads
        self.proj = nn.Linear(cell_dim, channels * heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, channels))
        self.att_dst = nn.Parameter(torch.empty(heads, channels))
        self.bias = nn.Parameter(torch.zeros(channels * heads))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        src, dst = graph.apt_edge_index
        adjacency = torch.eye(graph.num_airports, dtype=torch.bool)
        adjacency[dst, src] = True
        self.register_buffer("adjacency", adjacency)

    def forward(self, x):
        b, a, k, _ = x.shape
        h = self.proj(x).permute(0, 2, 1, 3).reshape(b * k, a, self.heads, self.channels)
        # logits[batch,head,destination,source]
        left = (h * self.att_dst).sum(-1).transpose(1, 2)
        right = (h * self.att_src).sum(-1).transpose(1, 2)
        logits = torch.nn.functional.leaky_relu(left[..., :, None] + right[..., None, :], 0.2)
        attention = logits.masked_fill(~self.adjacency, float("-inf")).softmax(-1)
        out = torch.einsum("bhij,bjhc->bihc", attention, h).reshape(b, k, a, -1)
        return (out + self.bias).permute(0, 2, 1, 3)


class PaperAirportLSTM(nn.Module):
    def __init__(self, graph, cell_dim, flight_dim, cfg, use_gat=False):
        super().__init__()
        self.pool = AirportPool(graph)
        self.spatial = SpatialGAT(graph, cell_dim) if use_gat else nn.Identity()
        units = 60 if use_gat else 200
        self.lstm = nn.LSTM(100 if use_gat else cell_dim, units, num_layers=2, batch_first=True)
        # Authors' dense layers have linear activations.
        self.dense = (nn.Sequential(nn.Linear(units, units)) if use_gat else
                      nn.Sequential(nn.Linear(units, 200), nn.Dropout(0.25), nn.Linear(200, 100)))
        self.readout = FlightReadout(graph, units if use_gat else 100, flight_dim, cfg)

    def forward(self, batch):
        x = self.spatial(self.pool(batch["cell_seq"]))
        b, a, k, f = x.shape
        output, _ = self.lstm(x.reshape(b * a, k, f))
        states = self.dense(output[:, -1]).reshape(b, a, -1)
        return self.readout(states, batch)
