#!/bin/bash
# =============================================================================
# run_inference.sh — Ollama LLM inference on Nova (2 steps)
# =============================================================================
# This script:
#   Step 1 — Start the Ollama server on a GPU node (background srun)
#   Step 2 — Run the inference script once the server is ready
#
# Usage:
#   sbatch slurm/run_inference.sh
#
# Prerequisite:
#   ollama pull llama3.2   (run once; stores model in $OLLAMA_MODELS)
# =============================================================================

#SBATCH --job-name=ollama_inference
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/inference_%j.out
#SBATCH --error=logs/inference_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_NETID@iastate.edu   # ← change this

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
mkdir -p logs

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate distributeddl

# Store Ollama models in scratch (large files — don't put in home)
export OLLAMA_MODELS=/scratch/${USER}/ollama_models
export OLLAMA_HOST=0.0.0.0:11434
mkdir -p "$OLLAMA_MODELS"

MODEL=${MODEL:-llama3.2}
HOST=localhost
PORT=11434

echo "=============================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $(hostname)"
echo "Model      : $MODEL"
echo "Start time : $(date)"
echo "=============================="

# ---------------------------------------------------------------------------
# Step 1: Start Ollama server in background
# ---------------------------------------------------------------------------
echo "Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

# Wait until the server is accepting connections (max 60s)
for i in $(seq 1 60); do
    if curl -sf "http://$HOST:$PORT/" > /dev/null 2>&1; then
        echo "Ollama server ready after ${i}s"
        break
    fi
    sleep 1
done

# Verify the model is available (pull if not)
if ! ollama list | grep -q "$MODEL"; then
    echo "Model '$MODEL' not found. Pulling..."
    ollama pull "$MODEL"
fi

# ---------------------------------------------------------------------------
# Step 2: Run inference script
# ---------------------------------------------------------------------------
echo ""
echo "Running inference demos..."
python scripts/07_ollama_inference.py \
    --model "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --demo all \
    --benchmark \
    --n-requests 10

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
kill $OLLAMA_PID 2>/dev/null

echo "=============================="
echo "End time : $(date)"
echo "=============================="
