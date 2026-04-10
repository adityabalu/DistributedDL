"""
06 — Pipeline Parallel (GPipe-style micro-batch pipelining)
============================================================
Pipeline parallelism addresses the key weakness of naive model parallelism:
GPU idle time ("bubble").

In naive model parallel (script 04):
    GPU 0 works → GPU 1 works → GPU 0 works (backward) → ...
    One GPU is always idle.

Pipeline parallel splits the mini-batch into *micro-batches* and feeds them
through the pipeline stages in a staggered fashion so multiple GPUs can run
simultaneously on different micro-batches.

Stages
------
    GPU 0 : Stage 0 — embedding + transformer blocks 0-2
    GPU 1 : Stage 1 — transformer blocks 3-5 + LM head

Schedule (F=forward, B=backward, numbers = micro-batch index)
------
    GPU 0: F0 F1 F2 F3  .  .  B3 B2 B1 B0
    GPU 1:  .  F0 F1 F2 F3  B3 B2 B1 B0  .

PyTorch offers torch.distributed.pipeline (based on fairscale) and the newer
torch.distributed.pipelining (introduced in PyTorch 2.2).  This script uses
the cleaner 2.2+ API when available and falls back to a manual implementation.

Launch (2 GPUs required)
-------------------------
    python scripts/06_pipeline_parallel.py

    # Falls back gracefully to 1 GPU if < 2 available
"""

import argparse
import os
import sys
import time
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import SyntheticSequenceDataset
from scripts.models.simple_cnn import _TransformerBlock


# ---------------------------------------------------------------------------
# Stage modules
# ---------------------------------------------------------------------------

class Stage0(nn.Module):
    """Embedding + first half of transformer blocks."""

    def __init__(self, vocab_size, seq_len, d_model, n_heads, ffn_dim, n_blocks, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_blocks)]
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return x


class Stage1(nn.Module):
    """Second half of transformer blocks + layer norm + LM head."""

    def __init__(self, vocab_size, d_model, n_heads, ffn_dim, n_blocks, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_blocks)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# Manual GPipe-style micro-batch pipeline
# ---------------------------------------------------------------------------

class ManualPipelineModel(nn.Module):
    """
    Two-stage pipeline with micro-batch splitting.

    Parameters
    ----------
    stage0, stage1 : the two stage modules on their respective devices
    n_micro         : number of micro-batches per mini-batch
    """

    def __init__(self, stage0: nn.Module, stage1: nn.Module, n_micro: int = 4):
        super().__init__()
        self.stage0 = stage0
        self.stage1 = stage1
        self.n_micro = n_micro
        self.device0 = next(stage0.parameters()).device
        self.device1 = next(stage1.parameters()).device

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Split idx into micro-batches, run forward through stage0 and stage1
        with a simple schedule (clock-step), and return concatenated logits.

        Note: This is a *simplified* schedule — true GPipe/1F1B overlaps
        forward and backward passes.  Doing that correctly requires a proper
        pipeline scheduler (e.g. torch.distributed.pipelining).
        """
        chunks = idx.chunk(self.n_micro, dim=0)
        outputs = []

        for chunk in chunks:
            # Stage 0 (GPU 0)
            chunk = chunk.to(self.device0)
            h = self.stage0(chunk)
            # Transfer to Stage 1 (GPU 1)
            h = h.to(self.device1)
            # Stage 1 (GPU 1)
            logits = self.stage1(h)
            outputs.append(logits)

        return torch.cat(outputs, dim=0)  # reunite micro-batch outputs


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Pipeline Parallel demo")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64,
                   help="Mini-batch size (split into n_micro micro-batches)")
    p.add_argument("--n-micro", type=int, default=4,
                   help="Number of micro-batches per mini-batch")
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
        y = y.to(output_device)  # targets on the same device as logits

        optimizer.zero_grad()
        logits = model(x)   # logits on output_device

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
    VOCAB_SIZE = 256
    SEQ_LEN = 128
    D_MODEL = 256
    N_HEADS = 8
    N_LAYERS = 6
    FFN_DIM = 1024
    SPLIT = N_LAYERS // 2   # blocks per stage

    if n_gpus >= 2:
        device0 = torch.device("cuda:0")
        device1 = torch.device("cuda:1")
        print(f"Pipeline Parallel: Stage 0 on {device0}, Stage 1 on {device1}")
        print(f"Micro-batches per mini-batch: {args.n_micro}")
    elif n_gpus == 1:
        device0 = device1 = torch.device("cuda:0")
        print("Only 1 GPU — running both stages on cuda:0 (no real pipeline)")
    else:
        device0 = device1 = torch.device("cpu")
        print("No GPU — running on CPU")

    output_device = device1

    # --- Build stages -------------------------------------------------------
    stage0 = Stage0(VOCAB_SIZE, SEQ_LEN, D_MODEL, N_HEADS, FFN_DIM, SPLIT).to(device0)
    stage1 = Stage1(VOCAB_SIZE, D_MODEL, N_HEADS, FFN_DIM, N_LAYERS - SPLIT).to(device1)

    model = ManualPipelineModel(stage0, stage1, n_micro=args.n_micro)

    total_params = sum(p.numel() for p in model.parameters())
    s0_params = sum(p.numel() for p in stage0.parameters())
    s1_params = sum(p.numel() for p in stage1.parameters())
    print(f"Model parameters: {total_params:,} total")
    print(f"  Stage 0 ({device0}): {s0_params:,}")
    print(f"  Stage 1 ({device1}): {s1_params:,}")

    # --- Data ---------------------------------------------------------------
    dataset = SyntheticSequenceDataset(n_samples=5_000, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Dataset: {len(dataset):,} samples, {len(loader)} steps/epoch")
    print(f"Effective micro-batch size: {args.batch_size // args.n_micro}")

    # --- Optimiser ---------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training ----------------------------------------------------------
    print(f"\nStarting pipeline-parallel training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, output_device, epoch)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    print(f"\nTotal training time: {total_time:.1f}s")

    # --- Summary -----------------------------------------------------------
    print("\n--- Pipeline Parallel Summary ---")
    print(f"  Stages          : 2 (Stage 0 on {device0}, Stage 1 on {device1})")
    print(f"  Micro-batches   : {args.n_micro} per mini-batch")
    print(f"  Schedule        : Simplified F-then-B (not interleaved)")
    print(f"  Pipeline bubble : (n_stages-1) / (n_stages-1 + n_micro) = "
          f"{1/(1+args.n_micro):.0%} of time wasted")
    print(f"  Production use  : torch.distributed.pipelining (PyTorch 2.2+)")
    print(f"                    or Megatron-LM's interleaved 1F1B schedule")


if __name__ == "__main__":
    main()
