"""
05 — Tensor Parallel (DTensor / DeviceMesh)
============================================
Tensor parallelism shards individual weight *matrices* across GPUs so that
each GPU computes only a slice of every matrix multiplication.

For a Linear layer with weight W ∈ ℝ^{in × out}:

  Column-wise sharding  : each GPU stores W[:, out//N:]  — shards the output
  Row-wise sharding     : each GPU stores W[in//N:, :]   — shards the input

  Column → Row chained together (no all-gather between them) is the
  Megatron-style tensor parallel pattern used in GPT-3/LLaMA.

PyTorch API used
----------------
  torch.distributed.device_mesh.DeviceMesh  — maps ranks to a logical grid
  torch.distributed.tensor (DTensor)         — distributed tensor abstraction
  torch.distributed.tensor.parallel          — parallelize_module() helper

This script requires PyTorch ≥ 2.3.

Launch (single node, N GPUs — N must be 2 or 4 for this demo)
--------------------------------------------------------------
    torchrun --standalone --nproc_per_node=2 scripts/05_tensor_parallel.py
    torchrun --standalone --nproc_per_node=4 scripts/05_tensor_parallel.py

Reference
---------
    https://pytorch.org/tutorials/intermediate/TP_tutorial.html
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import TinyTransformer, SyntheticSequenceDataset


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup():
    dist.destroy_process_group()


def log(msg):
    if dist.get_rank() == 0:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Tensor Parallel setup using DeviceMesh + DTensor
# ---------------------------------------------------------------------------

def apply_tensor_parallel(model: nn.Module, tp_mesh) -> nn.Module:
    """
    Apply column-parallel + row-parallel sharding to every Linear layer in
    each transformer FFN and attention projection.

    The pattern (column then row, fused) avoids an all-gather between the two
    halves — only one all-reduce is needed per FFN block.
    """
    try:
        from torch.distributed.tensor.parallel import (
            parallelize_module,
            ColwiseParallel,
            RowwiseParallel,
        )
    except ImportError:
        log("WARNING: torch.distributed.tensor.parallel not available. "
            "Using single-GPU fallback (PyTorch >= 2.3 required).")
        return model

    # Parallelize each transformer block's FFN and attention projections.
    # The blocks are stored in model.blocks (a ModuleList).
    for i, block in enumerate(model.blocks):
        # FFN: Linear(d_model, ffn_dim) → Linear(ffn_dim, d_model)
        # Column shard the first, row shard the second.
        plan = {
            "ffn.0": ColwiseParallel(),    # Linear(d_model → ffn_dim)
            "ffn.3": RowwiseParallel(),    # Linear(ffn_dim → d_model)
            # Attention projections
            "attn.qkv":      ColwiseParallel(),
            "attn.out_proj": RowwiseParallel(),
        }
        try:
            parallelize_module(block, tp_mesh, plan)
        except Exception as e:
            log(f"  Block {i} parallelization skipped: {e}")

    return model


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Tensor Parallel demo")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    loader.sampler.set_epoch(epoch)

    total_loss = 0.0
    total_samples = 0
    t0 = time.perf_counter()

    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)

        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

        if (batch_idx + 1) % 10 == 0 and dist.get_rank() == 0:
            print(
                f"  Epoch {epoch} | step {batch_idx+1}/{len(loader)} | "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    metrics = torch.tensor([total_loss, float(total_samples)], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    avg_loss = metrics[0].item() / metrics[1].item()
    log(f"Epoch {epoch} done — loss={avg_loss:.4f}, time={elapsed:.1f}s")
    return avg_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    local_rank = setup()
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    log(f"Tensor Parallel init | world_size={world_size}")

    # --- DeviceMesh ---------------------------------------------------------
    # A 1-D mesh means all GPUs participate in tensor parallelism only.
    # For combined TP + DDP you would use a 2-D mesh: (dp_size, tp_size).
    try:
        from torch.distributed.device_mesh import init_device_mesh
        tp_mesh = init_device_mesh("cuda", (world_size,))
        log(f"DeviceMesh created: {tp_mesh}")
    except ImportError:
        log("DeviceMesh not available — falling back to plain distributed training")
        tp_mesh = None

    # --- Model --------------------------------------------------------------
    model = TinyTransformer(
        vocab_size=256, seq_len=128, d_model=256,
        n_heads=8, n_layers=6, ffn_dim=1024,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    log(f"Model parameters (unsharded): {total_params:,}")

    # Apply tensor parallelism
    if tp_mesh is not None:
        model = apply_tensor_parallel(model, tp_mesh)
        tp_params = sum(p.numel() for p in model.parameters())
        log(f"Parameters on this rank after TP: {tp_params:,}  (~1/{world_size} of total FFN)")

    # --- Data ---------------------------------------------------------------
    dataset = SyntheticSequenceDataset(n_samples=5_000, seq_len=128, vocab_size=256)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    log(f"Dataset: {len(dataset):,} samples, {len(loader)} steps/epoch")

    # --- Optimiser ---------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training ----------------------------------------------------------
    log(f"\nStarting Tensor Parallel training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, device, epoch)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    log(f"\nTotal training time: {total_time:.1f}s")

    # --- Summary -----------------------------------------------------------
    log("\n--- Tensor Parallel Summary ---")
    log(f"  World size      : {world_size}")
    log(f"  TP degree       : {world_size} (all ranks in 1-D mesh)")
    log(f"  FFN shard/rank  : 1/{world_size} of each weight matrix")
    log(f"  Communication   : all-reduce once per FFN block (not per layer)")
    log(f"  Best use case   : Very large individual layers (e.g. LLaMA 70B attention)")
    log(f"  Combined TP+DDP : Use 2-D DeviceMesh for production workloads")

    cleanup()


if __name__ == "__main__":
    main()
