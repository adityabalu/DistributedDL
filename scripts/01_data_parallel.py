"""
01 — torch.nn.DataParallel  (single-node multi-GPU)
=====================================================
DataParallel (DP) is the simplest way to use multiple GPUs on one machine.
PyTorch replicates the model on every GPU, splits each mini-batch along
dimension 0, runs a forward pass on each GPU in parallel, and gathers
the outputs on GPU 0 before computing the loss.

Limitations
-----------
* Only single-node (all GPUs must share memory on one machine).
* GPU 0 carries extra overhead (loss + gradient accumulation).
* GIL contention — threads share one Python interpreter.
* Much slower than DDP for the same hardware; provided here for comparison.

Run
---
    python scripts/01_data_parallel.py                 # auto-detect all GPUs
    python scripts/01_data_parallel.py --gpus 2        # use first 2 GPUs
    python scripts/01_data_parallel.py --gpus 1        # single-GPU baseline
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import SimpleCNN, SyntheticImageDataset


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DataParallel demo")
    p.add_argument("--gpus", type=int, default=None,
                   help="Number of GPUs to use (default: all available)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256,
                   help="Global batch size (split across GPUs by DataParallel)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    t0 = time.perf_counter()

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

        if (batch_idx + 1) % 10 == 0:
            print(
                f"  Epoch {epoch} | step {batch_idx+1}/{len(loader)} | "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    avg_loss = total_loss / total_samples
    accuracy = 100.0 * total_correct / total_samples
    throughput = total_samples / elapsed
    print(
        f"Epoch {epoch} done — loss={avg_loss:.4f}, acc={accuracy:.1f}%, "
        f"throughput={throughput:.0f} samples/s, time={elapsed:.1f}s"
    )
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # --- Device setup -------------------------------------------------------
    n_available = torch.cuda.device_count()
    if n_available == 0:
        print("No CUDA GPUs found — running on CPU.")
        device = torch.device("cpu")
        gpu_ids = []
    else:
        n_gpus = min(args.gpus, n_available) if args.gpus else n_available
        gpu_ids = list(range(n_gpus))
        device = torch.device("cuda:0")
        print(f"Using {n_gpus}/{n_available} available GPU(s): {gpu_ids}")

    # --- Model --------------------------------------------------------------
    model = SimpleCNN(num_classes=10)

    if len(gpu_ids) > 1:
        print(f"Wrapping model with nn.DataParallel on GPUs {gpu_ids}")
        model = nn.DataParallel(model, device_ids=gpu_ids)
    else:
        print("Single-GPU (or CPU) training — DataParallel not applied.")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # --- Data ---------------------------------------------------------------
    dataset = SyntheticImageDataset(n_samples=10_000)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"Dataset: {len(dataset):,} samples, {len(loader)} batches/epoch")

    # --- Optimisation -------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    # --- Training -----------------------------------------------------------
    print(f"\nStarting training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, device, epoch)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    print(f"\nTotal training time: {total_time:.1f}s")

    # --- Key takeaways ------------------------------------------------------
    print("\n--- DataParallel Summary ---")
    print(f"  GPUs used     : {len(gpu_ids) or 1}")
    print(f"  Batch size    : {args.batch_size} (split ~equally across GPUs)")
    print(f"  Strategy      : Replicate model → split batch → gather on GPU 0")
    print(f"  Limitation    : GPU 0 bottleneck; single-node only")
    print(f"  Next step     : Use DDP (script 02) for better scaling")


if __name__ == "__main__":
    main()
