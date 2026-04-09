"""
02 — Distributed Data Parallel (DDP)
=====================================
DDP is PyTorch's recommended approach for multi-GPU training.
Each process owns one GPU, holds a full copy of the model, and processes
its own shard of the data.  Gradients are all-reduced (averaged) across
all processes via NCCL after each backward pass.

Why DDP > DataParallel
----------------------
* Each rank runs its own Python interpreter — no GIL bottleneck.
* No master GPU bottleneck: all-reduce is collective, not gather-to-0.
* Scales linearly to multiple nodes.

Launch (single node, 4 GPUs)
-----------------------------
    torchrun --standalone --nproc_per_node=4 scripts/02_ddp_training.py

Launch (2 nodes × 4 GPUs, run on BOTH nodes)
----------------------------------------------
    torchrun --nnodes=2 --nproc_per_node=4 \\
             --rdzv_id=101 --rdzv_backend=c10d \\
             --rdzv_endpoint=<head-node-ip>:29500 \\
             scripts/02_ddp_training.py

Environment variables set by torchrun
--------------------------------------
    RANK            — global rank of this process
    LOCAL_RANK      — rank within this node (maps to CUDA device index)
    WORLD_SIZE      — total number of processes
    MASTER_ADDR     — rendezvous host
    MASTER_PORT     — rendezvous port
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import SimpleCNN, SyntheticImageDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_distributed():
    """Initialise the process group using env vars set by torchrun."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return dist.get_rank() == 0


def log(msg):
    """Only rank-0 prints."""
    if is_main_process():
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DDP training demo")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64,
                   help="Per-GPU batch size (effective = batch_size × world_size)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, epoch, rank):
    model.train()
    # Tell the DistributedSampler which epoch we are in so it re-shuffles
    loader.sampler.set_epoch(epoch)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    t0 = time.perf_counter()

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()          # gradients all-reduced automatically by DDP
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

        if (batch_idx + 1) % 10 == 0 and rank == 0:
            print(
                f"  Epoch {epoch} | step {batch_idx+1}/{len(loader)} | "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0

    # Aggregate metrics across all ranks
    metrics = torch.tensor([total_loss, total_correct, total_samples], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    g_loss, g_correct, g_samples = metrics.tolist()

    avg_loss = g_loss / g_samples
    accuracy = 100.0 * g_correct / g_samples

    # Throughput: total samples seen across all ranks / wall time
    # (wall time is roughly equal on all ranks)
    total_samples_global = int(g_samples)
    throughput = total_samples_global / elapsed

    log(
        f"Epoch {epoch} done — loss={avg_loss:.4f}, acc={accuracy:.1f}%, "
        f"throughput={throughput:.0f} samples/s, time={elapsed:.1f}s"
    )
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # --- Distributed setup --------------------------------------------------
    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    log(f"DDP initialised: world_size={world_size}, device={device}")

    # --- Model --------------------------------------------------------------
    model = SimpleCNN(num_classes=10).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    total_params = sum(p.numel() for p in model.parameters())
    log(f"Model parameters: {total_params:,}")

    # --- Data ---------------------------------------------------------------
    dataset = SyntheticImageDataset(n_samples=10_000)

    # DistributedSampler shards the dataset across ranks without overlap
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    log(
        f"Dataset: {len(dataset):,} samples | "
        f"per-rank batch={args.batch_size} | "
        f"effective batch={args.batch_size * world_size}"
    )

    # --- Optimisation -------------------------------------------------------
    # Scale LR linearly with world size (linear scaling rule)
    lr = args.lr * world_size
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    # --- Training -----------------------------------------------------------
    log(f"\nStarting DDP training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, device, epoch, rank)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    log(f"\nTotal training time: {total_time:.1f}s")

    # --- Save checkpoint (rank 0 only) --------------------------------------
    if is_main_process():
        ckpt_path = "ddp_checkpoint.pt"
        # Unwrap DDP to get the underlying module's state_dict
        torch.save(model.module.state_dict(), ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")

    # --- Summary ------------------------------------------------------------
    log("\n--- DDP Summary ---")
    log(f"  World size    : {world_size}")
    log(f"  Per-GPU batch : {args.batch_size}")
    log(f"  Effective LR  : {lr:.2e} (linear-scaled)")
    log(f"  Strategy      : Each rank holds full model + 1/N shard of data")
    log(f"  Gradient sync : NCCL all-reduce (ring algorithm)")
    log(f"  Next step     : FSDP (script 03) to shard the model itself")

    cleanup()


if __name__ == "__main__":
    main()
