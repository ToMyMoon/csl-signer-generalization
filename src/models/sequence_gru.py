"""GRU over per-frame features with mean pooling over true frames."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SequenceGRU(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size, num_layers, bidirectional, dropout, pooling):
        super().__init__()
        if pooling != "mean_over_real_frames":
            raise ValueError("Unsupported pooling")
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        # Output dropout also applies to a one-layer model, which has no between-layer activations.
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, features, time_mask):
        if (features.ndim != 3 or time_mask.shape != features.shape[:2]
                or time_mask.dtype != torch.bool):
            raise ValueError("Invalid feature or time mask shape")
        lengths = time_mask.sum(dim=1)
        prefix = torch.arange(time_mask.shape[1], device=time_mask.device)[None, :] < lengths[:, None]
        if (lengths < 1).any() or not torch.equal(time_mask, prefix):
            raise ValueError("Real frames must form a nonempty prefix")
        features = torch.where(time_mask[..., None], features, 0.0)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite input feature")
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.gru(packed)
        output, _ = pad_packed_sequence(output, batch_first=True)
        # The unpacked padding is zero in both GRU directions.
        return self.classifier(self.dropout(output.sum(dim=1) / lengths[:, None]))
