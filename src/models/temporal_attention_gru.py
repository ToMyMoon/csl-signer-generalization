"""Learnable Temporal Attention Pooling and enriched BiGRU sequence models for Steps 2 & 3.

Zero-initializes the attention output layer so training begins from exact uniform mean pooling over
real frames and smoothly learns to focus on stroke frames while suppressing preparation/retraction.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TemporalAttentionPooling(nn.Module):
    """Lightweight additive temporal attention pooling over variable-length sequences."""

    def __init__(self, hidden_dim: int, bottleneck: int = 32):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, bottleneck)
        self.act = nn.Tanh()
        self.score = nn.Linear(bottleneck, 1)
        # Start from uniform weights (identical to mean_over_real_frames at epoch 0)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, output: torch.Tensor, time_mask: torch.Tensor):
        logits = self.score(self.act(self.proj(output))).squeeze(-1)
        logits = logits.masked_fill(~time_mask, -1e9)
        alpha = torch.softmax(logits, dim=-1) * time_mask.to(output.dtype)
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = (output * alpha[..., None]).sum(dim=1)
        return pooled, alpha


class AttentionSequenceGRU(nn.Module):
    """Step 2 & Step 3 GRU/BiGRU backbone with optional input projection and TemporalAttentionPooling."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        bidirectional: bool = False,
        dropout: float = 0.0,
        bottleneck: int = 32,
        input_proj_dim: int | None = None,
        pooling: str = "attention",
    ):
        super().__init__()
        if pooling not in ("attention", "mean_over_real_frames", "attn_plus_max"):
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        self.pooling = pooling
        if input_proj_dim is not None:
            self.input_proj = nn.Sequential(
                nn.LayerNorm(input_size),
                nn.Dropout(dropout * 0.5),
                nn.Linear(input_size, input_proj_dim),
                nn.GELU(),
            )
            gru_in = input_proj_dim
        else:
            self.input_proj = None
            gru_in = input_size

        self.gru = nn.GRU(
            gru_in,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.attn = TemporalAttentionPooling(out_dim, bottleneck=bottleneck) if "attn" in pooling or pooling == "attention" else None
        self.dropout = nn.Dropout(dropout)
        clf_in = out_dim * 2 if pooling == "attn_plus_max" else out_dim
        self.classifier = nn.Linear(clf_in, num_classes)

    def encode_frames(self, features: torch.Tensor, time_mask: torch.Tensor):
        if features.ndim != 3 or time_mask.shape != features.shape[:2] or time_mask.dtype != torch.bool:
            raise ValueError("Invalid feature or time_mask shape")
        lengths = time_mask.sum(dim=1)
        prefix = torch.arange(time_mask.shape[1], device=time_mask.device)[None, :] < lengths[:, None]
        if (lengths < 1).any() or not torch.equal(time_mask, prefix):
            raise ValueError("Real frames must form a nonempty prefix")
        features = torch.where(time_mask[..., None], features, 0.0)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite input feature")
        if self.input_proj is not None:
            features = torch.where(time_mask[..., None], self.input_proj(features), 0.0)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.gru(packed)
        output, _ = pad_packed_sequence(output, batch_first=True)
        return output, lengths

    def forward_with_attention(self, features: torch.Tensor, time_mask: torch.Tensor):
        output, lengths = self.encode_frames(features, time_mask)
        if self.pooling == "mean_over_real_frames":
            pooled = output.sum(dim=1) / lengths[:, None].to(output.dtype)
            alpha = time_mask.to(output.dtype) / lengths[:, None].to(output.dtype)
        elif self.pooling == "attention":
            pooled, alpha = self.attn(output, time_mask)
        else:  # attn_plus_max
            attn_vec, alpha = self.attn(output, time_mask)
            masked_out = output.masked_fill(~time_mask[..., None], -1e9)
            max_vec = masked_out.amax(dim=1)
            pooled = torch.cat((attn_vec, max_vec), dim=-1)
        logits = self.classifier(self.dropout(pooled))
        return logits, alpha

    def forward(self, features: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
        return self.forward_with_attention(features, time_mask)[0]
