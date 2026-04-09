#!/bin/bash
# =============================================================================
# run_fsdp.sh — FSDP training on Nova (single node, 4 GPUs)
# =============================================================================
# Usage:
#   sbatch slurm/run_fsdp.sh
#   sbatch slurm/run_fsdp.sh  --export=MODEL=cnn,SHARDING=no_shard
# =============================================================================

#SBATCH --job-name=fsdp_demo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=logs/fsdp_%j.out
#SBATCH --error=logs/fsdp_%j.err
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

# Allow FSDP to use more CPU memory for checkpoint offloading
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# ---------------------------------------------------------------------------
# Configurable via --export
# ---------------------------------------------------------------------------
MODEL=${MODEL:-transformer}       # 'transformer' or 'cnn'
SHARDING=${SHARDING:-full}        # 'full', 'grad_op', or 'no_shard'
EPOCHS=${EPOCHS:-5}
BATCH_SIZE=${BATCH_SIZE:-32}

N_GPUS=${SLURM_GPUS_ON_NODE:-4}

echo "=============================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $(hostname)"
echo "GPUs       : $N_GPUS"
echo "Model      : $MODEL"
echo "Sharding   : $SHARDING"
echo "Epochs     : $EPOCHS"
echo "Batch size : $BATCH_SIZE"
echo "Start time : $(date)"
echo "=============================="

torchrun \
    --standalone \
    --nproc_per_node=$N_GPUS \
    scripts/03_fsdp_training.py \
    --model $MODEL \
    --sharding $SHARDING \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --mixed-precision

echo "=============================="
echo "End time : $(date)"
echo "=============================="
