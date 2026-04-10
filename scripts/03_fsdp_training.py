"""
03 — Fully Sharded Data Parallel (FSDP)
========================================
FSDP shards model parameters, gradients, AND optimizer states across all ranks.
Each GPU only ever materialises the full parameter tensor of one layer at a time
(during forward/backward), then immediately discards it.  This allows training
models that are far too large to fit on a single GPU.

Memory breakdown per GPU
-------------------------
DDP  : full params + full grads + full optimizer states  ≈ 16× model size (fp32 Adam)
FSDP : (1/N) × (params + grads + optimizer states)  — massive savings for large N

FSDP wrapping strategies
-------------------------
* NO_SHARD      : Same as DDP — used as a baseline comparison
* FULL_SHARD    : Full ZeRO-3 — shards params + grads + optimizer state
* SHARD_GRAD_OP : ZeRO-2    — shards grads + optimizer state, not params

Launch (single node, 4 GPUs)
------------------------------
    torchrun --standalone --nproc_per_node=4 scripts/03_fsdp_training.py

Slurm (see slurm/run_fsdp.sh)
"""

import argparse
import os
import sys
import time
import functools

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    BackwardPrefetch,
    StateDictType,
    FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scripts.models import SimpleCNN, TinyTransformer, SyntheticImageDataset, SyntheticSequenceDataset

# Import internal transformer block for auto-wrap
from scripts.models.simple_cnn import _TransformerBlock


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


def gpu_memory_mb(device):
    return torch.cuda.memory_allocated(device) / 1024**2


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="FSDP training demo")
    p.add_argument(
        "--model", choices=["cnn", "transformer"], default="transformer",
        help="'cnn' uses SimpleCNN; 'transformer' uses TinyTransformer (larger model)"
    )
    p.add_argument(
        "--sharding", choices=["full", "grad_op", "no_shard"], default="full",
        help="FSDP sharding strategy: full=FULL_SHARD, grad_op=SHARD_GRAD_OP, no_shard=NO_SHARD"
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--mixed-precision", action="store_true", default=True,
                   help="Use bfloat16 mixed precision")
    return p.parse_args()


# ---------------------------------------------------------------------------
# FSDP configuration
# ---------------------------------------------------------------------------

SHARDING_MAP = {
    "full": ShardingStrategy.FULL_SHARD,
    "grad_op": ShardingStrategy.SHARD_GRAD_OP,
    "no_shard": ShardingStrategy.NO_SHARD,
}


def build_fsdp_model(model, sharding_strategy, mixed_precision, device):
    """Wrap a model with FSDP and return it."""

    # Mixed precision policy: params in bf16, reduce in fp32 for stability
    mp_policy = None
    if mixed_precision:
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )

    # Auto-wrap: wrap every sub-module with ≥ 100k parameters separately
    # This lets FSDP shard individual layers rather than the whole model at once.
    auto_wrap = functools.partial(size_based_auto_wrap_policy, min_num_params=100_000)

    fsdp_model = FSDP(
        model,
        sharding_strategy=sharding_strategy,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=device,
        use_orig_params=True,   # required for some optimizer + compile workflows
    )
    return fsdp_model


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    loader.sampler.set_epoch(epoch)

    total_loss = 0.0
    total_samples = 0
    t0 = time.perf_counter()

    for batch_idx, batch in enumerate(loader):
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            x, y = batch
        else:
            raise ValueError("Unexpected batch format")

        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()
        out = model(x)

        # Handle both (B, num_classes) and (B, T, vocab) outputs
        if out.dim() == 3:
            B, T, V = out.shape
            loss = criterion(out.reshape(B * T, V), y.reshape(B * T))
        else:
            loss = criterion(out, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

        if (batch_idx + 1) % 10 == 0 and dist.get_rank() == 0:
            mem = gpu_memory_mb(device)
            print(
                f"  Epoch {epoch} | step {batch_idx+1}/{len(loader)} | "
                f"loss={loss.item():.4f} | GPU mem={mem:.0f} MB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    metrics = torch.tensor([total_loss, total_samples], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    avg_loss = metrics[0].item() / metrics[1].item()
    throughput = int(metrics[1].item()) / elapsed

    log(
        f"Epoch {epoch} done — loss={avg_loss:.4f}, "
        f"throughput={throughput:.0f} samples/s, time={elapsed:.1f}s"
    )
    return avg_loss


# ---------------------------------------------------------------------------
# Checkpoint saving with FSDP
# ---------------------------------------------------------------------------

def save_fsdp_checkpoint(model, path):
    """Save the full (un-sharded) state dict from rank 0."""
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        state = model.state_dict()
    if dist.get_rank() == 0:
        torch.save(state, path)
        print(f"Checkpoint saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    local_rank = setup()
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    log(
        f"FSDP init | world_size={world_size} | sharding={args.sharding} | "
        f"mixed_precision={args.mixed_precision}"
    )

    # --- Model & dataset selection -----------------------------------------
    if args.model == "transformer":
        raw_model = TinyTransformer(
            vocab_size=256, seq_len=128, d_model=256,
            n_heads=8, n_layers=6, ffn_dim=1024
        )
        dataset = SyntheticSequenceDataset(n_samples=5_000, seq_len=128, vocab_size=256)
        criterion = nn.CrossEntropyLoss()
        log("Model: TinyTransformer (~6M params)")
    else:
        raw_model = SimpleCNN(num_classes=10)
        dataset = SyntheticImageDataset(n_samples=10_000)
        criterion = nn.CrossEntropyLoss()
        log("Model: SimpleCNN")

    total_params = sum(p.numel() for p in raw_model.parameters())
    log(f"Total parameters: {total_params:,}")

    # Move to device BEFORE wrapping with FSDP
    raw_model = raw_model.to(device)

    # --- FSDP wrap ---------------------------------------------------------
    sharding = SHARDING_MAP[args.sharding]
    model = build_fsdp_model(raw_model, sharding, args.mixed_precision, device)

    mem_after_wrap = gpu_memory_mb(device)
    log(f"GPU memory after FSDP wrap: {mem_after_wrap:.0f} MB")

    # --- Data ---------------------------------------------------------------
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training ----------------------------------------------------------
    log(f"\nStarting FSDP training for {args.epochs} epoch(s)...\n")
    wall_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, loader, criterion, optimizer, device, epoch)
        scheduler.step()

    total_time = time.perf_counter() - wall_start
    log(f"\nTotal training time: {total_time:.1f}s")

    # --- Save checkpoint ---------------------------------------------------
    save_fsdp_checkpoint(model, "fsdp_checkpoint.pt")

    # --- Summary -----------------------------------------------------------
    log("\n--- FSDP Summary ---")
    log(f"  World size      : {world_size}")
    log(f"  Sharding        : {args.sharding.upper()} ({sharding})")
    log(f"  Mixed precision : {args.mixed_precision} (bfloat16 params, fp32 reduce)")
    log(f"  Memory per GPU  : ~{gpu_memory_mb(device):.0f} MB")
    log(f"  Key advantage   : Model sharded across {world_size} GPUs")
    log(f"  Checkpoint      : Full state dict gathered on CPU rank-0 only")

    cleanup()


if __name__ == "__main__":
    main()
