# Project Structure

Clean, simple organization for the raising-an-llm project.

## Directory Layout

```
raising-an-llm/
├── src/                    # Source code (Python modules)
│   ├── data_processing/    # Curriculum learning pipeline
│   └── tokenizer/          # Tokenizer training & validation
│
├── experiments/            # Research experiments & analysis
│   └── train/             # Training scripts & visualizations
│
├── docker/                # Container configurations
│   ├── dev/              # Development image
│   └── training/         # Production training image
│
├── configs/              # Configuration files
├── data/                 # Datasets (gitignored)
├── tokenizer/            # Tokenizer artifacts
├── evaluation-pipeline-2025/  # Evaluation suite
├── nanotron_liunlp/     # Training framework
└── dev_env.sh           # Docker management script
```

## Usage

### Run modules directly:
```bash
# Curriculum learning
python -m src.data_processing.ensemble_scorer --out scores.csv
python -m src.data_processing.curriculum_sorter --in scores.csv
python -m src.data_processing.top_samples --in scores.csv --k 100

# Tokenizer
python -m src.tokenizer.train_bpe_tokenizer
python -m src.tokenizer.validate_tokenizer --tokenizer configs/babylm_bpe_8k.json
```

### Docker:
```bash
# Development (lightweight)
./dev_env.sh build
./dev_env.sh start

# Training (CUDA + PyTorch)
./dev_env.sh --training build
./dev_env.sh --training start
```

## Philosophy

- **`src/`** = Reusable library code (modules)
- **`experiments/`** = One-off research scripts
- **No wrapper scripts** = Run modules directly with `python -m`
- **Clean separation** = Code vs. data vs. configs vs. experiments
