#!/bin/bash
#SBATCH -A NAISS2024-22-632
#SBATCH -p alvis
#SBATCH -N 1 # Number of nodes
#SBATCH --gpus-per-node=A100:3
#SBATCH --gres=ptmpdir:1
#SBATCH -t 0-00:10:00
#SBATCH --constraint=MEM512

echo "Copying model directory to TMPDIR..."


#cp -r /mimer/NOBACKUP/groups/oskho10-nlp/mathias-ai-academy/c4ai-command-r-plus-4bit $TMPDIR/
#ls -l $TMPDIR/c4ai-command-r-plus-4bit
cp /mimer/NOBACKUP/groups/oskho10-nlp/mathias-ai-academy/datasets/summary_translations.csv $TMPDIR/
cp -r /mimer/NOBACKUP/groups/oskho10-nlp/mathias-ai-academy/Trainingtest/checkpoint-310 $TMPDIR/
ls -l TMPDIR/checkpoint-310

# Set up environment variables
export HF_HOME="$TMPDIR/huggingface_home"
export TRANSFORMERS_CACHE="$TMPDIR/transformers_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Ensure directories exist
mkdir -p $HF_HOME
mkdir -p $TRANSFORMERS_CACHE

echo "Environment directories set:"
echo "HF_HOME is set to $HF_HOME"
echo "TRANSFORMERS_CACHE is set to $TRANSFORMERS_CACHE"

echo "RUNNING apptainer"

# Run your Python script using the environment
#srun apptainer exec --nv pixel-env.sif python fsdp_qlora/hf_train_changed.py
srun apptainer exec --nv pixel-env.sif python ai-academy-nlp-project-2024/src/pipeline/r-plus-finetuned.py

echo "Script done"
