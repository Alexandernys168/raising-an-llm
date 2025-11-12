# Quick Start Guide - Training on Alvis

## One-Time Setup (First time only)

### 1. Upload code to Alvis
```bash
# From your local machine:
rsync -avz --exclude 'venv' --exclude '.git' \
  ~/classes/raising-an-llm/ \
  matahlg@alvis.c3se.chalmers.se:/cephyr/users/matahlg/Alvis/raising-an-llm/
```

### 2. SSH to Alvis and run setup
```bash
ssh matahlg@alvis.c3se.chalmers.se
cd /cephyr/users/matahlg/Alvis/raising-an-llm

# Run setup script (~10-15 minutes)
bash setup_alvis_simple.sh
```

This will:
- Create directories on NOBACKUP
- Create symlinks (checkpoints, logs)
- Build the Apptainer container
- Create .env template

### 3. Add your HuggingFace token
```bash
# Edit .env file
nano .env

# Replace hf_your_token_here with your actual token
# Save and exit (Ctrl+X, Y, Enter)
```

---

## Running Training Jobs (Every time)

### Submit job
```bash
cd /cephyr/users/matahlg/Alvis/raising-an-llm
./run_alvis.sh
```

### Check job status
```bash
squeue -u $USER              # Check if running
tail -f logs/*.out          # Watch output (when job starts)
scancel <jobid>             # Cancel job if needed
```

### Find outputs
```bash
# Checkpoints saved here:
ls checkpoints/hypercloning_baseline_*/

# Logs saved here:
ls logs/
```

---

## That's It!

**First time:** Steps 1-4 (~15 minutes)
**Every time after:** Just run `./run_alvis.sh`
