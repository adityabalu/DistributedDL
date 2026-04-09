# Distributed Parallel Deep Learning Workshop

**Iowa State University — April 20, 2026**
**Coordinator: Dr. Aditya Balu**
**Location:** 206 Durham Center, 613 Morrill Rd, Ames, IA 50011

---

## Workshop Overview

This repository contains all materials for the **Distributed Parallel Deep Learning** workshop hosted at Iowa State University. Attendees will gain hands-on experience running deep learning workloads across multiple GPUs and nodes using ISU's **Nova** compute cluster.

### Schedule

| Time | Session |
|------|---------|
| 8:00 – 11:00 AM | Environment setup (micromamba), intro to PyTorch, Jupyter basics |
| 12:00 – 5:00 PM | Distributed training strategies, LLM inference, Slurm jobs |

### What You Will Learn

- How to run deep learning codes and models on HPC
- How to perform inference with large language models on Nova using **Ollama**
- Distributed parallel deep learning strategies
- How to train simple models using Jupyter Notebook
- Training using **Slurm** batch jobs
- Data Parallel, Distributed Data Parallel (DDP), Fully Sharded Data Parallel (FSDP)
- Model Parallelism, Tensor Parallelism, Pipeline Parallelism

### Requirements

- Personal laptop (or borrow one from the [ISU Library](https://www.lib.iastate.edu/find-borrow-request/tech-lending/laptop-and-equipment-checkout))
- ISU HPC account with access to Nova
- [Register here](https://forms.office.com/r/bvHrt6tn1T)

---

## Repository Structure

```
DistributedDL/
├── README.md
├── environment.yml              # micromamba/conda environment spec
├── setup/
│   ├── nova_setup.md            # Nova cluster access & setup guide
│   └── micromamba_setup.md      # Step-by-step micromamba install
├── notebooks/
│   ├── 01_intro_pytorch.ipynb           # PyTorch basics on a single GPU
│   ├── 02_data_parallel.ipynb           # torch.nn.DataParallel
│   ├── 03_distributed_data_parallel.ipynb  # DDP with torch.distributed
│   ├── 04_fsdp.ipynb                    # Fully Sharded Data Parallel
│   ├── 05_model_parallel.ipynb          # Splitting model across GPUs
│   ├── 06_tensor_parallel.ipynb         # Tensor/layer-level sharding
│   ├── 07_pipeline_parallel.ipynb       # Pipeline stages across GPUs
│   └── 08_llm_inference_ollama.ipynb    # LLM inference with Ollama
├── scripts/
│   ├── models/
│   │   └── simple_cnn.py        # Shared model definitions
│   ├── 01_data_parallel.py
│   ├── 02_ddp_training.py
│   ├── 03_fsdp_training.py
│   ├── 04_model_parallel.py
│   ├── 05_tensor_parallel.py
│   ├── 06_pipeline_parallel.py
│   └── 07_ollama_inference.py
└── slurm/
    ├── run_ddp.sh
    ├── run_fsdp.sh
    ├── run_tensor_parallel.sh
    └── run_inference.sh
```

---

## Parallelism Strategies — Quick Reference

| Strategy | Shards | Best For | PyTorch API |
|---|---|---|---|
| **Data Parallel (DP)** | Data batches | Single-node multi-GPU | `nn.DataParallel` |
| **Distributed Data Parallel (DDP)** | Data batches | Multi-node, production | `DistributedDataParallel` |
| **Fully Sharded Data Parallel (FSDP)** | Parameters + grads + optimizer | Very large models | `torch.distributed.fsdp` |
| **Model Parallel** | Model layers | Models too large for 1 GPU | Manual `.to(device)` |
| **Tensor Parallel** | Weight matrices | Transformer layers | `torch.distributed.tensor` |
| **Pipeline Parallel** | Model stages | Sequential layer stacks | `torch.distributed.pipeline` / GPipe |

---

## Quick Start

### 1. Set Up the Environment

```bash
# Install micromamba (see setup/micromamba_setup.md for details)
micromamba create -f environment.yml
micromamba activate distributeddl
```

### 2. Launch Jupyter on Nova

```bash
srun --partition=gpu --gres=gpu:2 --pty bash
jupyter notebook --no-browser --ip=0.0.0.0
```

Then SSH-tunnel from your laptop:
```bash
ssh -L 8888:localhost:8888 <netid>@nova.its.iastate.edu
```

### 3. Run a Distributed Training Script

```bash
# Single-node, 4-GPU DDP
torchrun --nproc_per_node=4 scripts/02_ddp_training.py

# Submit as a Slurm job
sbatch slurm/run_ddp.sh
```

---

## Resources

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [FSDP Tutorial](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [ISU Nova Documentation](https://www.hpc.iastate.edu/guides/nova)
- [Ollama](https://ollama.com/)

---

*Workshop materials prepared for ISU Distributed Parallel Deep Learning Workshop, April 2026.*
