#!/bin/bash
# =============================================================================
# run_tensor_parallel.sh — Tensor Parallel training on Nova
# =============================================================================
# Usage:
#   sbatch slurm/run_tensor_parallel.sh
# =============================================================================

#SBATCH --job-name=tp_demo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tp_%j.out
#SBATCH --error=logs/tp_%j.err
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

N_GPUS=${SLURM_GPUS_ON_NODE:-4}
EPOCHS=${EPOCHS:-5}
BATCH_SIZE=${BATCH_SIZE:-32}

echo "=============================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $(hostname)"
echo "GPUs       : $N_GPUS"
echo "Start time : $(date)"
echo "=============================="

torchrun \
    --standalone \
    --nproc_per_node=$N_GPUS \
    scripts/05_tensor_parallel.py \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE

echo "=============================="
echo "End time : $(date)"
echo "=============================="
