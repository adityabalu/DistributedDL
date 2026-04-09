"""
04 — Model Parallel (manual layer splitting across GPUs)
=========================================================
Model parallelism places *different layers* on different GPUs.
This is the right strategy when a single model is too large to fit on
one GPU but you do NOT need the sophisticated sharding of FSDP.

Approach in this script
-----------------------
We split the TinyTransformer into two halves:
    GPU 0 — embedding + first N/2 transformer blocks
    GPU 1 — remaining N/2 transformer blocks + LM head

The forward pass explicitly moves the hidden state tensor from GPU 0
to GPU 1 between the two halves via `.to(device)`.

Limitations vs FSDP
--------------------
* Both GPUs must still hold their assigned portion in full (no sharding).
* GPUs are NOT running in parallel during the forward pass — GPU 1 must
  wait for GPU 0 to finish (sequential dependency).  Pipeline parallel
  (script 06) fixes this by overlapping micro-batches.
* Manual book-keeping required when saving / loading checkpoints.

Run (uses exactly 2 GPUs)
--------------------------
    python scripts/04_model_parallel.py

    # If you only have 1 GPU, the script falls back to single-GPU mode
    # with the entire model on GPU 0 for comparison.
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import TinyTransformer, SyntheticSequenceDataset
from scripts.models.simple_cnn import _TransformerBlock, _MultiHeadSelfAttention


# ---------------------------------------------------------------------------
# Model-parallel transformer
# ---------------------------------------------------------------------------

class ModelParallelTransformer(nn.Module):
    """
    TinyTransformer split across two devices.

    Parameters
    ----------
    device0, device1 : torch.device
        Devices for the first and second halves of the network.
        If device0 == device1, behaves identically to the single-GPU model.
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
        device0: torch.device = torch.device("cuda:0"),
        device1: torch.device = torch.device("cuda:1"),
    ):
        super().__init__()
        self.device0 = device0
        self.device1 = device1

        split = n_layers // 2   # first half on GPU 0, second half on GPU 1

        # ---- GPU 0 portion -------------------------------------------------
        self.tok_emb = nn.Embedding(vocab_size, d_model).to(device0)
        self.pos_emb = nn.Embedding(seq_len, d_model).to(device0)
        self.drop = nn.Dropout(dropout).to(device0)
        self.blocks_gpu0 = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(split)]
        ).to(device0)

        # ---- GPU 1 portion -------------------------------------------------
        self.blocks_gpu1 = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers - split)]
        ).to(device1)
        self.ln_f = nn.LayerNorm(d_model).to(device1)
        self.head = nn.Linear(d_model, vocab_size, bias=False).to(device1)

        # Weight tying: must be on the same device — we tie only when device0==device1
        if device0 == device1:
            self.tok_emb.weight = self.head.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx arrives on CPU or device0 — move to device0
        idx = idx.to(self.device0)
        B, T = idx.shape

        pos = torch.arange(T, device=self.device0).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        # --- GPU 0 computation ---
        for block in self.blocks_gpu0:
            x = block(x)

        # --- Transfer hidden state from GPU 0 → GPU 1 ---
        x = x.to(self.device1)

        # --- GPU 1 computation ---
        for block in self.blocks_gpu1:
            x = block(x)

        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Model Parallel demo")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, output_device, epoch):
    model.train()
    total_loss = 0.0
    total_samples = 0
    t0 = time.perf_counter()

    for batch_idx, (x, y) in enumerate(loader):
        # Labels must be on the same device as logits (output_device = device1)
        y = y.to(output_device)
        # x can stay on CPU; ModelParallelTransformer.forward() moves it

        optimizer.zero_grad()
        logits = model(x)   # shape (B, T, vocab_size) on output_device

        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

        if (batch_idx + 1) % 10 == 0:
            print(
                f"  Epoch {epoch} | step {batch_idx+1}/{len(loader)} | "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    avg_loss = total_loss / total_samples
    throughput = total_samples / elapsed
    print(
        f"Epoch {epoch} done — loss={avg_loss:.4f}, "
        f"throughput={throughput:.0f} samples/s, time={elapsed:.1f}s"
    )
    return avg_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    n_gpus = torch.cuda.device_count()

    if n_gpus >= 2:
        device0 = torch.device("cuda:0")
        device1 = torch.device("cuda:1")
        output_device = device1          # logits live here after forward pass
        print(f"Model Parallel: GPU 0 (embedding + blocks 0-2) | GPU 1 (blocks 3-5 + head)")
    elif n_gpus == 1:
        device0 = device1 = torch.device("cuda:0")
        output_device = device0
        print("Only 1 GPU available — running single-GPU baseline (no model split)")
    else:
        device0 = device1 = torch.device("cpu")
        output_device = device0
        print("No GPU available — running on CPU")

    # --- Model --------------------------------------------------------------
    model = ModelParallelTransformer(
        vocab_size=256, seq_len=128, d_model=256,
        n_heads=8, n_layers=6, ffn_dim=1024,
        device0=device0, device1=device1,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    if n_gpus >= 2:
        params_gpu0 = sum(
            p.numel() for p in list(model.tok_emb.parameters()) +
            list(model.pos_emb.parameters()) + list(model.blocks_gpu0.parameters())
        )
        params_gpu1 = total_params - params_gpu0
        print(f"  GPU 0 params: {params_gpu0:,}")
        print(f"  GPU 1 params: {params_gpu1:,}")

    # --- Data ---------------------------------------------------------------
    dataset = SyntheticSequenceDataset(n_samples=5_000, seq_len=128, vocab_size=256)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Dataset: {len(dataset):,} samples, {len(loader)} steps/epoch")

    # --- Optimiser ---------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training ----------------------------------------------------------
    print(f"\nStarting model-parallel training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, output_device, epoch)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    print(f"\nTotal training time: {total_time:.1f}s")

    # --- Summary -----------------------------------------------------------
    print("\n--- Model Parallel Summary ---")
    print(f"  GPUs used      : {max(n_gpus, 1)}")
    print(f"  Split point    : after block {6 // 2 - 1} (layers 0-2 on GPU 0, 3-5 on GPU 1)")
    print(f"  Data transfer  : 1 hidden state tensor moved GPU0→GPU1 per forward pass")
    print(f"  GPU utilisation: SEQUENTIAL (GPU 1 idle while GPU 0 runs, and vice versa)")
    print(f"  Fix for idle   : Pipeline Parallel (script 06) — interleaves micro-batches")


if __name__ == "__main__":
    main()
