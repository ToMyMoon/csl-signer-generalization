"""Step 1 mechanism and symmetry control models for raised-hand window analysis.

All modules operate strictly on development folds without modifying frozen M6 files.
"""
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.sequence_gru import SequenceGRU


STEP1_CONDITIONS = (
    "shape_zero30",
    "boundary_const30",
    "e7_neutral_fill",
    "e7_full_flag",
    "e8_sym001_height",
    "e7_height_winpool",
)


def base_method_for(condition: str) -> str:
    """Return which M6 base model config ('e6', 'e7', or 'e8') initializes the run."""
    if condition in ("shape_zero30", "boundary_const30"):
        return "e6"
    if condition == "e8_sym001_height":
        return "e8"
    if condition in ("e7_neutral_fill", "e7_full_flag", "e7_height_winpool"):
        return "e7"
    raise ValueError(f"Unknown Step 1 condition: {condition}")


def configure_step1_model(model, cfg: dict, num_classes: int, condition: str):
    """Adjust encoder symmetry or backbone input size while preserving seed determinism."""
    if condition == "e8_sym001_height":
        model.encoder.lambda_sym = 0.01
    elif condition == "e7_full_flag":
        # Re-seed with the run's training seed before constructing the 199-dim GRU
        torch.manual_seed(cfg["training"]["seed"])
        settings = dict(cfg["model"])
        settings.pop("name")
        model.backbone = SequenceGRU(199, num_classes, **settings)
    return model


def bilateral_neutral_vector(ref: torch.Tensor) -> torch.Tensor:
    """Return [1, 1, 30] pure bilateral neutral_space vector (channel 0 and 15 = 1.0)."""
    vec = ref.new_zeros((1, 1, 30))
    vec[..., 0] = 1.0
    vec[..., 15] = 1.0
    return vec


def gru_window_pool_forward(backbone: SequenceGRU, features: torch.Tensor,
                            time_mask: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    """Run packed GRU over all real frames, then mean-pool hidden states over pool_mask."""
    if (features.ndim != 3 or time_mask.shape != features.shape[:2]
            or pool_mask.shape != time_mask.shape
            or time_mask.dtype != torch.bool or pool_mask.dtype != torch.bool):
        raise ValueError("Invalid feature, time_mask, or pool_mask shape/dtype")
    lengths = time_mask.sum(dim=1)
    prefix = torch.arange(time_mask.shape[1], device=time_mask.device)[None, :] < lengths[:, None]
    if (lengths < 1).any() or not torch.equal(time_mask, prefix):
        raise ValueError("Real frames must form a nonempty prefix")
    active = pool_mask & time_mask
    counts = active.sum(dim=1, keepdim=True)
    if (counts < 1).any():
        raise ValueError("Every sequence must have at least one active pooling frame")
    features = torch.where(time_mask[..., None], features, 0.0)
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite input feature")
    packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
    output, _ = backbone.gru(packed)
    output, _ = pad_packed_sequence(output, batch_first=True)
    pooled = (output * active[..., None].to(output.dtype)).sum(dim=1) / counts.to(output.dtype)
    return backbone.classifier(backbone.dropout(pooled))


def _compute_learned_regions(model, b: dict) -> torch.Tensor:
    if "fast_cache" in b:
        return b["fast_cache"].region_vectors(model.encoder, b["batch_ids"], b["batch_end"]).flatten(2)
    return model.encoder.region_vectors(b).flatten(2)


def forward_step1(model, b: dict, condition: str) -> torch.Tensor:
    """Forward pass for all Step 1 controlled conditions."""
    shape = b["shape"]
    keep = b["keep"]
    time_mask = b["time_mask"]

    if condition == "shape_zero30":
        z = torch.zeros_like(b["fixed"])
        return model.backbone(torch.cat((shape, z), dim=-1), time_mask)

    if condition == "boundary_const30":
        neutral = bilateral_neutral_vector(shape).expand_as(b["fixed"])
        z = torch.where(keep[..., None], neutral, 0.0)
        return model.backbone(torch.cat((shape, z), dim=-1), time_mask)

    if condition == "e7_neutral_fill":
        z_in = _compute_learned_regions(model, b)
        neutral = bilateral_neutral_vector(z_in).expand_as(z_in)
        z = torch.where(keep[..., None], z_in, neutral)
        return model.backbone(torch.cat((shape, z), dim=-1), time_mask)

    if condition == "e7_full_flag":
        z_full = _compute_learned_regions(model, b)
        flag = (keep & time_mask).to(z_full.dtype)[..., None]
        return model.backbone(torch.cat((shape, z_full, flag), dim=-1), time_mask)

    if condition == "e8_sym001_height":
        z_in = _compute_learned_regions(model, b)
        z = torch.where(keep[..., None], z_in, 0.0)
        return model.backbone(torch.cat((shape, z), dim=-1), time_mask)

    if condition == "e7_height_winpool":
        z_in = _compute_learned_regions(model, b)
        z = torch.where(keep[..., None], z_in, 0.0)
        return gru_window_pool_forward(model.backbone, torch.cat((shape, z), dim=-1), time_mask, keep)

    raise ValueError(f"Unknown Step 1 condition: {condition}")


def has_trainable_geometry(condition: str) -> bool:
    return condition in ("e7_neutral_fill", "e7_full_flag", "e8_sym001_height", "e7_height_winpool")
