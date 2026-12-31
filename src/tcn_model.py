
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class CausalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation))
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        y = self.drop(F.gelu(self.conv1(F.pad(x, (self.pad, 0)))))    # left padding only
        y = self.drop(F.gelu(self.conv2(F.pad(y, (self.pad, 0)))))
        return y + self.skip(x)


class FallTCN(nn.Module):
    def __init__(self, input_dim=66, channels=64, kernel_size=3,
                 dilations=(1, 2, 4, 8), dropout=0.2):
        super().__init__()
        blocks, in_ch = [], input_dim
        for d in dilations:
            blocks.append(CausalBlock(in_ch, channels, kernel_size, d, dropout))
            in_ch = channels
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(2 * channels)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * channels, channels), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(channels, 1))

    def encode(self, x, real_mask):
        x = x * real_mask.unsqueeze(-1)                 # zero the padded frames
        return self.blocks(x.transpose(1, 2))           # (B, C, T)

    def forward(self, x, real_mask):
        out = self.encode(x, real_mask)
        w = real_mask.unsqueeze(1).to(out.dtype)        # (B, 1, T)
        mean_pool = (out * w).sum(dim=2) / w.sum(dim=2).clamp(min=1.0)
        z = self.norm(torch.cat([out[:, :, -1], mean_pool], dim=1))
        return self.head(z).squeeze(-1)                 # (B,) logits
