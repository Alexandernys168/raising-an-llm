# Training on Alvis HPC Cluster

This guide covers how to set up and run training jobs on the Alvis cluster at C3SE.

## Table of Contents
- [Prerequisites](#prerequisites)
- [Initial Setup](#initial-setup)
- [Storage Organization](#storage-organization)
- [Submitting Training Jobs](#submitting-training-jobs)
- [Monitoring Jobs](#monitoring-jobs)
- [Troubleshooting](#troubleshooting)

## Prerequisites

1. **Alvis account** with access to the project
   - Default account: `NAISS2024-22-632`
   - Default NOBACKUP: `/mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19`
   - Modify in `setup_alvis.sh` if different

2. **SSH access** to Alvis:
   ```bash
   ssh <your-cid>@alvis.c3se.chalmers.se
   ```

3. **Training data** (text_data.zip) available locally

## Initial Setup

### 1. Upload Code to Alvis

From your local machine:

```bash
# Clone or upload the repository to Alvis
rsync -avz --exclude 'venv' --exclude '.git' \
  raising-an-llm/ \
  <your-cid>@alvis.c3se.chalmers.se:~/raising-an-llm/
```

### 2. Upload Training Data

Upload your training data to NOBACKUP (replace with your actual NOBACKUP path):

```bash
# Upload training data
scp text_data.zip \
  <your-cid>@alvis.c3se.chalmers.se:/mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/data/
```

### 3. Run Setup Script

SSH into Alvis and run the automated setup:

```bash
ssh <your-cid>@alvis.c3se.chalmers.se
cd ~/raising-an-llm

# Run setup script (customize NOBACKUP path if needed)
bash src/alvis/setup_alvis.sh

# Or with custom NOBACKUP path:
bash src/alvis/setup_alvis.sh --nobackup-path /mimer/NOBACKUP/groups/your-group/your-name
```

The setup script will:
- ✓ Create directory structure on NOBACKUP
- ✓ Set up symlinks for large files (checkpoints, logs, data)
- ✓ Build the Apptainer container (~10-15 minutes)
- ✓ Extract training data
- ✓ Train the BPE tokenizer

## Storage Organization

Alvis has different storage areas with different purposes:

### Home Directory (`~/`)
- **Size**: Limited (25 GB)
- **Use for**: Code, scripts, small config files
- **Backed up**: Yes
- **Location**: `~/raising-an-llm`

### NOBACKUP (`/mimer/NOBACKUP/`)
- **Size**: Large (project-dependent)
- **Use for**: Datasets, checkpoints, logs, containers
- **Backed up**: No (hence the name)
- **Location**: `/mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19`

### Project Structure After Setup

```
~/raising-an-llm/                           # Home (code)
├── src/
├── nanotron_liunlp/
├── checkpoints -> /mimer/NOBACKUP/.../checkpoints    # Symlink
├── logs -> /mimer/NOBACKUP/.../logs                   # Symlink
├── text_data -> /mimer/NOBACKUP/.../data/text_data   # Symlink
└── tokenizer/
    └── artifacts -> /mimer/NOBACKUP/.../tokenizer    # Symlink

/mimer/NOBACKUP/.../raising-an-llm/        # NOBACKUP (large files)
├── data/
│   ├── text_data.zip
│   └── text_data/
│       └── train_10M/
├── tokenizer/
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── checkpoints/
├── logs/
│   ├── configs/
│   ├── slurm_logs/
│   └── slurm_scripts/
└── containers/
    └── training-env.sif
```

## Submitting Training Jobs

### Option 1: Using slurm_launcher.py (Recommended)

The `slurm_launcher.py` script handles all the complexity of SLURM job submission:

```bash
cd ~/raising-an-llm

# Basic training job
python nanotron_liunlp/slurm_launcher.py \
  --run my_experiment \
  --dataset-folder /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/data/text_data/train_10M \
  --tokenizer /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/tokenizer \
  --apptainer_image /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/containers/training-env.sif \
  --checkpoints-path /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/checkpoints \
  --model custom \
  --gpus_per_node 3 \
  --time_limit 0-02:00:00
```

### Common Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--run` | Experiment name | `nanotron` |
| `--model` | Model size (160m, 410m, 1b, 3b, 7b, etc.) | `custom` |
| `--gpus_per_node` | GPUs per node | `3` |
| `--partition` | SLURM partition | `alvis` |
| `--account` | SLURM account | `NAISS2024-22-632` |
| `--gpu_type` | GPU type (A100, A40) | `A100` |
| `--constraint` | Memory constraint | `MEM512` |
| `--time_limit` | Max time (HH:MM:SS or D-HH:MM:SS) | None |
| `--steps` | Training steps | `10000` |
| `--mbs` | Micro batch size | `2` |
| `--acc` | Gradient accumulation steps | `8` |
| `--learning-rate` | Peak learning rate | `3e-4` |
| `--dp` | Data parallelism | `8` |
| `--pp` | Pipeline parallelism | `1` |
| `--tp` | Tensor parallelism | `2` |

### Example: Training a Small Model

```bash
python nanotron_liunlp/slurm_launcher.py \
  --run small_experiment_160m \
  --model 160m \
  --dataset-folder /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/data/text_data/train_10M \
  --tokenizer /mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/tokenizer \
  --apptainer_image src/alvis/pixel-env.sif \
  --steps 5000 \
  --gpus_per_node 3 \
  --dp 3 \
  --pp 1 \
  --tp 1 \
  --time_limit 0-02:00:00
```

### Option 2: Using an Existing Config

```bash
python nanotron_liunlp/slurm_launcher.py \
  --config nanotron_liunlp/examples/hypercloning/buckets.yaml \
  --apptainer_image src/alvis/pixel-env.sif \
  --time_limit 0-04:00:00
```

### Dry Run (Test Without Submitting)

```bash
python nanotron_liunlp/slurm_launcher.py \
  --run test_run \
  --dry-run \
  [... other parameters ...]
```

This will generate the SLURM script and config but won't submit the job.

## Monitoring Jobs

### Check Job Status

```bash
# View all your jobs
squeue -u $USER

# View detailed job info
scontrol show job <job_id>

# View job efficiency
seff <job_id>
```

### View Job Logs

Logs are saved to `logs/slurm_logs/<run_name>/`:

```bash
# Tail the latest log
tail -f logs/slurm_logs/my_experiment/*.out

# View specific job log
cat logs/slurm_logs/my_experiment/2025-01-15_10-30-00-my_experiment-12345.out
```

### Monitor GPU Usage (During Job)

```bash
# SSH to the compute node where your job is running
ssh <node_name>

# View GPU utilization
nvidia-smi

# Watch GPU utilization in real-time
watch -n 1 nvidia-smi
```

### Cancel a Job

```bash
scancel <job_id>
```

## Checkpoints

Checkpoints are automatically saved to the NOBACKUP directory:

```
/mimer/NOBACKUP/groups/modular-llm/raising-an-llm-tdde19/checkpoints/<run_name>/
```

Configure checkpoint saving:
- `--save-interval`: Steps between checkpoints (default: 1000)
- `--save-initial-state`: Save initial state before training

## Resource Allocation on Alvis

### Available GPUs
- **A100 (40GB)**: Best for large models
- **A40**: Alternative GPU type

### Memory Constraints
- `MEM512`: Nodes with 512GB RAM (default)
- `MEM1024`: Nodes with 1TB RAM (for very large models)

### Time Limits
- Format: `D-HH:MM:SS` or `HH:MM:SS`
- Examples:
  - `0-02:00:00` = 2 hours
  - `1-00:00:00` = 1 day
  - `12:00:00` = 12 hours

### QOS (Quality of Service)
- `normal`: Standard priority
- Consult Alvis documentation for other QOS options

## Troubleshooting

### Container Build Fails

If the apptainer build fails, try:

```bash
# Clean and rebuild
rm -f src/alvis/pixel-env.sif
cd src/alvis
bash build.sh /mimer/NOBACKUP/.../raising-an-llm/containers/training-env.sif
```

### Out of Memory on Home Directory

If you see "Disk quota exceeded":

1. Check home directory usage:
   ```bash
   quota -s
   ```

2. Ensure large files are on NOBACKUP:
   ```bash
   # Re-run setup script to fix symlinks
   bash src/alvis/setup_alvis.sh
   ```

3. Clean up old files:
   ```bash
   # Remove old virtual environments
   rm -rf venv/

   # Remove any accidentally downloaded models
   rm -rf ~/.cache/huggingface/
   ```

### Job Fails Immediately

Check the log file for errors:

```bash
# Find the log file
ls -lt logs/slurm_logs/<run_name>/

# View the log
cat logs/slurm_logs/<run_name>/<timestamp>-<run_name>-<job_id>.out
```

Common issues:
- **Wrong paths**: Ensure dataset-folder and tokenizer paths are correct
- **Container not found**: Check apptainer_image path
- **CUDA version**: May need to adjust in pixel-env-def

### Slow Data Loading

If data loading is slow:

1. Ensure data is on NOBACKUP (not home)
2. Consider using `$TMPDIR` for very hot data (but limited space)
3. Use Nanoset pre-tokenized datasets when possible

### Container Python Import Errors

If you see import errors when running in the container:

```bash
# Test the container
salloc -A NAISS2024-22-632 -p alvis --gpus-per-node=A100:1 -t 0-01:00:00

# Once allocated, test imports
srun apptainer exec --nv src/alvis/pixel-env.sif python -c "import nanotron; print(nanotron.__version__)"

# If fails, rebuild container with updated dependencies
cd src/alvis
bash build.sh /mimer/NOBACKUP/.../raising-an-llm/containers/training-env.sif
```

## Additional Resources

- **Alvis Documentation**: https://www.c3se.chalmers.se/documentation/alvis/
- **SLURM Documentation**: https://slurm.schedmd.com/documentation.html
- **Nanotron Documentation**: https://github.com/huggingface/nanotron

## Getting Help

If you encounter issues:

1. Check the troubleshooting section above
2. Review Alvis documentation
3. Contact C3SE support: support@c3se.chalmers.se
4. Check job logs for specific error messages

## Quick Reference

```bash
# Upload code
rsync -avz raising-an-llm/ <cid>@alvis.c3se.chalmers.se:~/raising-an-llm/

# Upload data
scp text_data.zip <cid>@alvis.c3se.chalmers.se:/mimer/NOBACKUP/.../data/

# Setup (first time)
bash src/alvis/setup_alvis.sh

# Submit job
python nanotron_liunlp/slurm_launcher.py --run my_exp [options...]

# Check jobs
squeue -u $USER

# View logs
tail -f logs/slurm_logs/<run_name>/*.out

# Cancel job
scancel <job_id>
```
