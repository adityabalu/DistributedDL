#!/bin/bash
# =============================================================================
# run_ddp_multinode.sh — DDP training on Nova (2 nodes × 4 GPUs = 8 GPUs)
# =============================================================================
# Usage:
#   sbatch slurm/run_ddp_multinode.sh
# =============================================================================

#SBATCH --job-name=ddp_multi
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ddp_multi_%j.out
#SBATCH --error=logs/ddp_multi_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_NETID@iastate.edu   # ← change this

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
mkdir -p logs

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate distributeddl

export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ---------------------------------------------------------------------------
# Rendezvous via Slurm — pick head node and a free port
# ---------------------------------------------------------------------------
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
HEAD_PORT=29500

N_NODES=$SLURM_NNODES
N_GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-4}
WORLD_SIZE=$(( N_NODES * N_GPUS_PER_NODE ))

echo "=============================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Nodes       : $N_NODES ($SLURM_JOB_NODELIST)"
echo "GPUs/node   : $N_GPUS_PER_NODE"
echo "World size  : $WORLD_SIZE"
echo "Head node   : $HEAD_NODE:$HEAD_PORT"
echo "Start time  : $(date)"
echo "=============================="

# srun launches one task per node; torchrun on each node spawns N_GPUS processes
srun --nodes=$N_NODES --ntasks=$N_NODES torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$HEAD_NODE:$HEAD_PORT \
    scripts/02_ddp_training.py \
    --epochs 10 \
    --batch-size 64 \
    --lr 1e-3 \
    --num-workers 4

echo "=============================="
echo "End time : $(date)"
echo "=============================="
