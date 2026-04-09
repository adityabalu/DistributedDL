# ISU Nova Cluster Setup Guide

Nova is Iowa State University's high-performance computing cluster. This guide covers everything you need to get started for the workshop.

## Connecting to Nova

From your laptop terminal:
```bash
ssh <your-netid>@nova.its.iastate.edu
```

Use your ISU NetID credentials. First-time users: request access at https://www.hpc.iastate.edu/

## Available GPU Partitions

| Partition | GPUs per Node | GPU Type | Max Time |
|-----------|--------------|----------|---------|
| `gpu` | 4 | A100 40GB | 48h |
| `gpu-large` | 8 | A100 80GB | 72h |

## Requesting an Interactive GPU Session

```bash
# 2 GPUs, 1 hour, interactive
srun --partition=gpu --gres=gpu:2 --time=01:00:00 --pty bash

# Check which GPUs you got
nvidia-smi
```

## Loading Modules

Nova uses the `module` system. For our workshop, micromamba handles everything, but useful modules include:

```bash
module load cuda/12.1
module load nccl/2.18
module list   # show loaded modules
```

## File System

| Path | Purpose | Size Limit |
|------|---------|-----------|
| `$HOME` | Personal files | 50 GB |
| `/work/<netid>` | Scratch/large data | 2 TB |
| `/ptmp/<netid>` | Temporary large data | Purged after 30 days |

Clone the workshop repo to `/work/<netid>`:
```bash
cd /work/$USER
git clone <repo-url> DistributedDL
cd DistributedDL
```

## Checking GPU Memory

```bash
# Live GPU usage
watch -n 1 nvidia-smi

# Distributed job: check all ranks
for i in 0 1 2 3; do nvidia-smi -i $i --query-gpu=memory.used,memory.free --format=csv; done
```

## NCCL Environment Variables (Important for Multi-Node)

Add to your `~/.bashrc` or your Slurm scripts:
```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0
```
