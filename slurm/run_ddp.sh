#!/bin/bash
# =============================================================================
# run_ddp.sh — DDP training on Nova (single node, 4 GPUs)
# =============================================================================
# Usage:
#   sbatch slurm/run_ddp.sh
#
# Override defaults:
#   sbatch --gres=gpu:2 slurm/run_ddp.sh
# =============================================================================

#SBATCH --job-name=ddp_demo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # torchrun manages processes; Slurm sees 1 task
#SBATCH --cpus-per-task=16           # 4 workers per GPU × 4 GPUs
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ddp_%j.out
#SBATCH --error=logs/ddp_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_NETID@iastate.edu   # ← change this

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
mkdir -p logs

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate distributeddl

# NCCL tuning for Nova's InfiniBand fabric
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
N_GPUS=${SLURM_GPUS_ON_NODE:-4}

echo "=============================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $(hostname)"
echo "GPUs       : $N_GPUS"
echo "Start time : $(date)"
echo "=============================="

torchrun \
    --standalone \
    --nproc_per_node=$N_GPUS \
    scripts/02_ddp_training.py \
    --epochs 10 \
    --batch-size 64 \
    --lr 1e-3 \
    --num-workers 4

echo "=============================="
echo "End time : $(date)"
echo "=============================="
