"""CNN + Transformer classifier (slide 4 of docs/OBI-Presentation-IEEG.pdf).

spectrogram (1, 200 freq, 116 time)
  -> Conv (covers all 200 freqs x 3 time steps) + BatchNorm + ReLU
  -> one token per time step, plus a learnable CLS token
  -> Transformer block(s)
  -> linear classifier on the CLS token -> class logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: self-attention + MLP, each with a residual."""

    def __init__(self, dim, nhead, mlp_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))

    def attention_weights(self, x):
        """Per-head attention matrix, shape (B, nhead, tokens, tokens)."""
        h = self.norm1(x)
        return self.attn(h, h, h, need_weights=True, average_attn_weights=False)[1]


class CNNTransformer(nn.Module):
    def __init__(self, num_classes=4, embed_dim=256, nhead=4, num_layers=2,
                 mlp_dim=512, dropout=0.5):
        super().__init__()
        # The kernel spans every frequency bin, so each output column is one
        # embedding vector ("token") for one STFT time window.
        self.conv = nn.Conv2d(1, embed_dim, kernel_size=(config.N_FREQ, 3), padding=(0, 1), bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, config.N_TIME + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, nhead, mlp_dim, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def tokenize(self, x):
        x = F.relu(self.bn(self.conv(x)))        # (B, D, 1, T)
        x = x.squeeze(2).permute(0, 2, 1)         # (B, T, D)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat([cls, x], dim=1) + self.pos_embed  # (B, T+1, D)

    def forward(self, x):
        x = self.tokenize(x)
        for block in self.blocks:
            x = block(x)
        return self.classifier(self.norm(x)[:, 0])  # CLS token -> (B, num_classes)

    @torch.no_grad()
    def cls_attention(self, x, layer=-1):
        """How much the CLS token attends to each time step, shape (B, T).

        Averaged over heads. Used to see *where* in the segment the model looks.
        """
        layer = layer % len(self.blocks)
        x = self.tokenize(x)
        for i, block in enumerate(self.blocks):
            if i == layer:
                return block.attention_weights(x)[:, :, 0, 1:].mean(dim=1)
            x = block(x)
