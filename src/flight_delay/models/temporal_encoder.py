"""Shared temporal encoder mapping K causal lookback bins per cell -> state z_{c,a}(t)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SharedTemporalEncoder(nn.Module):
    """Encodes `(B, V, K, F_cell)` + static `(carrier, airport)` embeddings into `(B, V, d)`."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_carriers: int,
        num_airports: int,
        emb_dim_carrier: int = 16,
        emb_dim_airport: int = 24,
        encoder_type: str = "gru",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type.lower()

        self.in_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        if self.encoder_type == "gru":
            self.temporal = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
        elif self.encoder_type == "cnn":
            self.temporal = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unsupported temporal encoder: {encoder_type}")

        # Temporal attention pooling over the K lookback steps
        self.time_attn = nn.Linear(hidden_dim, 1)

        self.carrier_emb = nn.Embedding(num_carriers, emb_dim_carrier)
        self.airport_emb = nn.Embedding(num_airports, emb_dim_airport)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim_carrier + emb_dim_airport, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        cell_seq: torch.Tensor,         # (B, V, K, F_cell)
        cell_carrier_ids: torch.Tensor, # (V,)
        cell_airport_ids: torch.Tensor, # (V,)
    ) -> torch.Tensor:
        B, V, K, _ = cell_seq.shape
        x = self.in_proj(cell_seq).reshape(B * V, K, self.hidden_dim)

        if self.encoder_type == "gru":
            seq_out, h_last = self.temporal(x)   # seq_out: (B*V, K, d), h_last: (1, B*V, d)
            last_feat = h_last.squeeze(0)
        else:
            seq_out = self.temporal(x.transpose(1, 2)).transpose(1, 2)  # (B*V, K, d)
            last_feat = seq_out[:, -1, :]

        # Attention-weighted summary over lookback window + most recent bin state
        attn_w = torch.softmax(self.time_attn(seq_out), dim=1)  # (B*V, K, 1)
        attn_feat = (seq_out * attn_w).sum(dim=1)               # (B*V, d)

        temp_feat = torch.cat([last_feat, attn_feat], dim=-1).reshape(B, V, self.hidden_dim * 2)

        c_e = self.carrier_emb(cell_carrier_ids).unsqueeze(0).expand(B, -1, -1)
        a_e = self.airport_emb(cell_airport_ids).unsqueeze(0).expand(B, -1, -1)

        return self.out_proj(torch.cat([temp_feat, c_e, a_e], dim=-1))
