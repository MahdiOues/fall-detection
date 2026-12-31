import torch
import torch.nn as nn


class FallGRU(nn.Module):
    # Unidirectional GRU classifier over a window of per-frame feature vectors.
    #
    # Input : x (B, T, F) standardized features, real_mask (B, T) 1 on real frames / 0 on left zero-padding.
    # Output: logits (B,) - apply sigmoid for P(fall).
    # Pooling: last hidden state of the final layer concatenated with the mean of all GRU outputs
    #          over the real frames only (padded frames are ignored by the pooling).
    def __init__(self, input_dim, hidden_dim=96, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(2 * self.hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, x, real_mask):
        out, h_n = self.gru(x)                                    # out (B,T,H) | h_n (L,B,H)
        last = h_n[-1]                                            # (B,H) last layer at the final step
        w = real_mask.unsqueeze(-1).to(out.dtype)                 # (B,T,1)
        mean_pool = (out * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        z = self.norm(torch.cat([last, mean_pool], dim=1))        # (B,2H)
        return self.head(z).squeeze(-1)                           # (B,) logits
