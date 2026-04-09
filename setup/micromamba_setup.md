# Micromamba Setup Guide

Micromamba is a lightweight, fast drop-in replacement for conda/mamba. We use it on Nova to avoid permission issues with system-wide conda installs.

## Step 1: Install Micromamba

```bash
# On Nova (Linux x86_64)
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
```

Follow the prompts. Accept the default installation path (`~/micromamba`).

Restart your shell or source your profile:
```bash
source ~/.bashrc   # or ~/.zshrc
```

Verify:
```bash
micromamba --version
```

## Step 2: Create the Workshop Environment

From the repo root:
```bash
micromamba create -f environment.yml
```

This installs PyTorch with CUDA 12.1, Jupyter, Transformers, and all other dependencies.

## Step 3: Activate the Environment

```bash
micromamba activate distributeddl
```

## Step 4: Register the Kernel for Jupyter

```bash
python -m ipykernel install --user --name distributeddl --display-name "DistributedDL (Python 3.11)"
```

## Step 5: Launch Jupyter

```bash
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

Then from your laptop, open a new terminal and run:
```bash
ssh -L 8888:localhost:8888 <your-netid>@nova.its.iastate.edu
```

Open your browser and navigate to: `http://localhost:8888`

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA not available` | Make sure you requested a GPU node via `srun` or `sbatch` |
| `micromamba: command not found` | Re-run `source ~/.bashrc` |
| Jupyter token not showing | Run `jupyter notebook list` to see running servers |
