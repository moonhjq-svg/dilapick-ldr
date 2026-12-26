"""Study implementation of LEQNet-V2B, adapted from the LEQNet recipe.
See Lim et al. (2022), doi:10.3389/feart.2022.848237. Input: [B,3,6000].
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SeparableConv1dSame(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class BottleneckResidualCNN(nn.Module):
    def __init__(self, channels: int, kernel_size: int, drop_rate: float) -> None:
        super().__init__()
        bottleneck = max(1, channels // 4)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, bottleneck, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(bottleneck)
        self.drop = nn.Dropout1d(drop_rate)
        self.conv2 = nn.Conv1d(
            bottleneck, bottleneck, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.bn3 = nn.BatchNorm1d(bottleneck)
        self.conv3 = nn.Conv1d(bottleneck, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv1(F.relu(self.bn1(x)))
        z = self.conv2(self.drop(F.relu(self.bn2(z))))
        z = self.conv3(F.relu(self.bn3(z)))
        if z.shape[-1] != x.shape[-1]:
            z = F.interpolate(z, size=x.shape[-1], mode="linear", align_corners=False)
        return x + z


class AttentionFeedForwardBlock(nn.Module):
    def __init__(self, channels: int, drop_rate: float, num_heads: int = 4) -> None:
        super().__init__()
        heads = num_heads
        while channels % heads != 0 and heads > 1:
            heads -= 1
        self.attn = nn.MultiheadAttention(channels, heads, dropout=drop_rate, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, channels),
        )
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.transpose(1, 2)
        attn, _ = self.attn(seq, seq, seq, need_weights=False)
        seq = self.norm1(seq + attn)
        seq = self.norm2(seq + self.ff(seq))
        return seq.transpose(1, 2)


class LEQNetCodeRecipePeerMT(nn.Module):
    """PyTorch adaptation of recoverable LEQNet cred2 recipe, retrained from scratch."""

    def __init__(
        self,
        nb_filters: tuple[int, int, int, int, int] = (8, 16, 16, 16, 32),
        kernel_size: tuple[int, int, int, int, int, int, int] = (11, 9, 7, 7, 5, 5, 3),
        cnn_blocks: int = 4,
        bilstm_blocks: int = 3,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.nb_filters = nb_filters
        self.kernel_size = kernel_size
        self.drop_rate = drop_rate

        enc = []
        in_ch = 3
        for i, out_ch in enumerate(nb_filters):
            enc.append(SeparableConv1dSame(in_ch, out_ch, kernel_size[i]))
            enc.append(nn.ReLU())
            enc.append(nn.MaxPool1d(3 if i < 3 else 2, ceil_mode=True))
            in_ch = out_ch
        self.encoder = nn.Sequential(*enc)
        self.residual_cnn = nn.Sequential(
            *[
                BottleneckResidualCNN(nb_filters[-1], 3 if i <= 2 else 2, drop_rate)
                for i in range(cnn_blocks)
            ]
        )
        self.bilstm = nn.ModuleList(
            [
                nn.LSTM(
                    input_size=nb_filters[-1] if i == 0 else nb_filters[1],
                    hidden_size=nb_filters[1],
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                    dropout=0.0,
                )
                for i in range(bilstm_blocks)
            ]
        )
        self.bilstm_project = nn.ModuleList(
            [
                nn.Conv1d(nb_filters[1] * 2, nb_filters[1], kernel_size=1)
                for _ in range(bilstm_blocks)
            ]
        )
        self.to_encoded = nn.Conv1d(nb_filters[1], nb_filters[-1], kernel_size=1)
        self.attention_d0 = AttentionFeedForwardBlock(nb_filters[-1], drop_rate)
        self.attention_d = AttentionFeedForwardBlock(nb_filters[-1], drop_rate)

        self.det_decoder = self._make_decoder(nb_filters[-1])
        self.p_lstm = nn.LSTM(nb_filters[-1], nb_filters[1], num_layers=1, batch_first=True)
        self.s_lstm = nn.LSTM(nb_filters[-1], nb_filters[1], num_layers=1, batch_first=True)
        self.p_to_encoded = nn.Conv1d(nb_filters[1], nb_filters[-1], kernel_size=1)
        self.s_to_encoded = nn.Conv1d(nb_filters[1], nb_filters[-1], kernel_size=1)
        self.attention_p = AttentionFeedForwardBlock(nb_filters[-1], drop_rate)
        self.attention_s = AttentionFeedForwardBlock(nb_filters[-1], drop_rate)
        self.p_decoder = self._make_decoder(nb_filters[-1])
        self.s_decoder = self._make_decoder(nb_filters[-1])

        self.det_head = nn.Conv1d(nb_filters[0], 1, kernel_size=11, padding=5)
        self.p_head = nn.Conv1d(nb_filters[0], 1, kernel_size=11, padding=5)
        self.s_head = nn.Conv1d(nb_filters[0], 1, kernel_size=11, padding=5)

    def _make_decoder(self, channels: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        ch = channels
        for i, out_ch in enumerate(reversed(self.nb_filters)):
            scale = 2 if i <= 1 else 3
            layers.append(nn.Upsample(scale_factor=scale, mode="nearest"))
            layers.append(SeparableConv1dSame(ch, out_ch, list(reversed(self.kernel_size))[i]))
            layers.append(nn.ReLU())
            ch = out_ch
        return nn.Sequential(*layers)

    @staticmethod
    def _resize_to_window(x: torch.Tensor, length: int = 6000) -> torch.Tensor:
        if x.shape[-1] == length:
            return x
        return F.interpolate(x, size=length, mode="linear", align_corners=False)

    def _run_bilstm_stack(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.transpose(1, 2)
        for lstm, project in zip(self.bilstm, self.bilstm_project):
            seq, _ = lstm(seq)
            seq = project(seq.transpose(1, 2)).transpose(1, 2)
        return self.to_encoded(seq.transpose(1, 2))

    def _phase_branch(
        self,
        encoded: torch.Tensor,
        lstm: nn.LSTM,
        project: nn.Conv1d,
        attention: nn.Module,
        decoder: nn.Module,
        head: nn.Module,
    ) -> torch.Tensor:
        seq, _ = lstm(encoded.transpose(1, 2))
        z = project(seq.transpose(1, 2))
        z = attention(z)
        z = self._resize_to_window(decoder(z))
        return head(z).squeeze(1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1:] != (3, 6000):
            raise ValueError(f"Expected input [B,3,6000], got {tuple(x.shape)}")
        z = self.encoder(x)
        z = self.residual_cnn(z)
        z = self._run_bilstm_stack(z)
        z = self.attention_d(self.attention_d0(z))
        det = self.det_head(self._resize_to_window(self.det_decoder(z))).squeeze(1)
        p = self._phase_branch(
            z, self.p_lstm, self.p_to_encoded, self.attention_p, self.p_decoder, self.p_head
        )
        s = self._phase_branch(
            z, self.s_lstm, self.s_to_encoded, self.attention_s, self.s_decoder, self.s_head
        )
        return {"detection_logits": det, "p_logits": p, "s_logits": s}


TASK_KEYS = ("detection_logits", "p_logits", "s_logits")


class TaskRecovery(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.projection = nn.Conv1d(32, 108 if kind == "LDR" else 1, 1)

    def forward(self, x):
        assert x.shape[1:] == (32, 56)
        q = self.projection(x)
        if self.kind == "LDR":
            q = q.transpose(1, 2).contiguous().reshape(x.shape[0], 1, 6048)
        return F.interpolate(q, size=6000, mode="linear", align_corners=False)


class LEQNetReplacement(LEQNetCodeRecipePeerMT):
    def __init__(self, kind):
        super().__init__()
        assert kind in ("LDR", "Linear")
        for b in ("det", "p", "s"):
            setattr(self, b + "_decoder", TaskRecovery(kind))
            setattr(self, b + "_head", nn.Identity())
        self.correction = nn.Conv1d(3, 3, 9, padding=4, groups=3)

    def forward(self, x):
        q = super().forward(x)
        z = torch.stack([q[k] for k in TASK_KEYS], dim=1)
        z = z + self.correction(z)
        return {k: z[:, i, :] for i, k in enumerate(TASK_KEYS)}


def make_model(kind):
    if kind not in ("Original", "Linear", "LDR"):
        raise ValueError(f"Unknown decoder: {kind}")
    return LEQNetCodeRecipePeerMT() if kind == "Original" else LEQNetReplacement(kind)


class TensorAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        assert tuple(out) == TASK_KEYS
        return torch.stack([out[k] for k in TASK_KEYS], dim=1)
