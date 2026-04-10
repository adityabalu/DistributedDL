"""
Shared model and dataset definitions used across all workshop scripts.

Models
------
SimpleCNN          : Small convolutional net for image classification (CIFAR-10 style).
TinyTransformer    : Small decoder-only transformer for language modeling.

Datasets
--------
SyntheticImageDataset    : Random 3×32×32 tensors → class labels (0-9).
SyntheticSequenceDataset : Random integer sequences for next-token prediction.

Both datasets are entirely in memory so there are no download dependencies
on the Nova cluster.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """
    A small ResNet-inspired CNN for 10-class image classification.

    Input : (B, 3, 32, 32)
    Output: (B, num_classes)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # → 16×16

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # → 8×8

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # → 4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _MultiHeadSelfAttention(nn.Module):
    """Vanilla multi-head self-attention with causal mask."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B, H, T, D)
        q, k, v = qkv.unbind(0)
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        # Causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        attn = attn.masked_fill(~mask, float("-inf"))
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """
    Small GPT-style decoder-only transformer for language modelling.

    Default config (~6 M parameters):
        vocab_size = 256 (byte-level)
        seq_len    = 128
        d_model    = 256
        n_heads    = 8
        n_layers   = 6
        ffn_dim    = 1024

    Input : (B, T)  — integer token ids
    Output: (B, T, vocab_size) — logits
    """

    def __init__(
        self,
        vocab_size: int = 256,
        seq_len: int = 128,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.tok_emb.weight = self.head.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class SyntheticImageDataset(Dataset):
    """
    Synthetic CIFAR-10-style dataset.  No disk I/O required.

    Parameters
    ----------
    n_samples : number of samples
    img_size  : spatial size (default 32 → 3×32×32 images)
    num_classes : number of label classes
    """

    def __init__(self, n_samples: int = 10_000, img_size: int = 32, num_classes: int = 10):
        super().__init__()
        torch.manual_seed(42)
        self.images = torch.randn(n_samples, 3, img_size, img_size)
        self.labels = torch.randint(0, num_classes, (n_samples,))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]


class SyntheticSequenceDataset(Dataset):
    """
    Synthetic token-sequence dataset for language modelling.

    Each sample is a sequence of `seq_len + 1` random integer tokens.
    The model receives tokens[:-1] and predicts tokens[1:].

    Parameters
    ----------
    n_samples  : number of sequences
    seq_len    : sequence length (input length; target is shifted by 1)
    vocab_size : token vocabulary size
    """

    def __init__(self, n_samples: int = 5_000, seq_len: int = 128, vocab_size: int = 256):
        super().__init__()
        torch.manual_seed(99)
        # Store as int16 to save memory for large datasets
        self.data = torch.randint(0, vocab_size, (n_samples, seq_len + 1), dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        seq = self.data[idx]
        return seq[:-1], seq[1:]    # (input, target) — each length seq_len
