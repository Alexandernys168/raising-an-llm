#!/usr/bin/env python3
"""
Run LightEval on all checkpoints and collect results.
This script evaluates each epoch checkpoint and saves results for plotting.
"""

import os
import json
import subprocess
import yaml
from pathlib import Path
from datetime import datetime

# Configuration
CHECKPOINTS_DIR = Path("/home/matah/raising-an-llm/checkpoints")
EVAL_RESULTS_DIR = Path("/home/matah/raising-an-llm/eval_results")
NANOTRON_DIR = Path("/home/matah/raising-an-llm/nanotron_liunlp")

# Training config for calculating tokens/flops
TRAINING_CONFIG = {
    "micro_batch_size": 10,
    "sequence_length": 1024,
    "global_batch_size": 10,  # micro_batch_size * batch_accumulation * dp
}

# Epoch to step mapping (from your config)
EPOCH_STEPS = {
    1: 1519,
    2: 3038,
    3: 4557,
    4: 6076,
    5: 7595,
    6: 9114,
    7: 10633,
    8: 12152,
    9: 13671,
    10: 15190,
}

# Tasks to evaluate (subset for faster evaluation)
EVAL_TASKS = [
    "custom|hellaswag_cf|0|1",
    "custom|winogrande_cf|0|1",
    "custom|piqa_cf|0|1",
    "custom|arc_cf:easy|0|1",
    "custom|arc_cf:challenge|0|1",
    "custom|openbookqa_cf|0|1",
    "custom|commonsenseqa_cf|0|1",
]

def create_eval_config(output_dir: Path, tasks: list) -> Path:
    """Create a LightEval config file."""
    config = {
        "parallelism": {
            "dp": 1,
            "pp": 1,
            "tp": 1,
        },
        "batch_size": 16,
        "generation": {
            "sampler": "greedy",
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "n_samples": 1,
            "seed": 42,
            "use_cache": True,
        },
        "tasks": {
            "tasks": ",".join(tasks),
            "custom_tasks": None,
            "max_samples": None,
            "dataset_loading_processes": 8,
            "multichoice_continuations_start_space": None,
            "pairwise_tokenization": False,
        },
        "logging": {
            "local_output_path": str(output_dir),
            "save_details": True,
            "push_results_to_hub": False,
            "push_details_to_hub": False,
            "push_results_to_tensorboard": False,
        },
    }

    config_path = output_dir / "eval_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return config_path


def find_checkpoints() -> list:
    """Find all checkpoint directories."""
    checkpoints = []

    if not CHECKPOINTS_DIR.exists():
        print(f"Checkpoints directory not found: {CHECKPOINTS_DIR}")
        return checkpoints

    for item in sorted(CHECKPOINTS_DIR.iterdir()):
        if item.is_dir():
            config_file = item / "config.yaml"
            if config_file.exists():
                # Extract step number from directory name
                try:
                    step = int(item.name)
                    checkpoints.append({
                        "path": item,
                        "step": step,
                        "config": config_file,
                    })
                except ValueError:
                    # Directory name is not a number, try to find step in metadata
                    metadata_file = item / "checkpoint_metadata.json"
                    if metadata_file.exists():
                        with open(metadata_file) as f:
                            metadata = json.load(f)
                            step = metadata.get("last_train_step", 0)
                            checkpoints.append({
                                "path": item,
                                "step": step,
                                "config": config_file,
                            })

    return sorted(checkpoints, key=lambda x: x["step"])


def get_epoch_for_step(step: int) -> int:
    """Determine which epoch a step belongs to."""
    for epoch, epoch_end_step in sorted(EPOCH_STEPS.items()):
        if step <= epoch_end_step:
            return epoch
    return 10  # Last epoch


def calculate_tokens_and_flops(step: int, num_params: int = 18_000_000) -> dict:
    """Calculate tokens seen and FLOPs at a given step."""
    tokens_per_step = TRAINING_CONFIG["global_batch_size"] * TRAINING_CONFIG["sequence_length"]
    total_tokens = step * tokens_per_step

    # FLOPs = 6 * N * tokens (forward + backward)
    flops_per_token = 6 * num_params
    total_flops = total_tokens * flops_per_token

    return {
        "tokens": total_tokens,
        "tokens_millions": round(total_tokens / 1e6, 2),
        "flops": total_flops,
        "flops_petaflops": round(total_flops / 1e15, 4),
    }


def run_evaluation(checkpoint: dict, eval_config_path: Path, num_gpus: int = 1) -> dict:
    """Run LightEval on a single checkpoint."""
    print(f"\nEvaluating checkpoint at step {checkpoint['step']}...")

    cmd = [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        "run_evals.py",
        "--checkpoint-config-path", str(checkpoint["config"]),
        "--lighteval-override", str(eval_config_path),
    ]

    env = os.environ.copy()
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    try:
        result = subprocess.run(
            cmd,
            cwd=str(NANOTRON_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout
        )

        if result.returncode != 0:
            print(f"Evaluation failed for step {checkpoint['step']}")
            print(f"stderr: {result.stderr}")
            return None

        return {"success": True}

    except subprocess.TimeoutExpired:
        print(f"Evaluation timed out for step {checkpoint['step']}")
        return None
    except Exception as e:
        print(f"Error running evaluation: {e}")
        return None


def collect_results(eval_results_dir: Path) -> list:
    """Collect all evaluation results from the output directory."""
    results = []

    for result_dir in sorted(eval_results_dir.iterdir()):
        if result_dir.is_dir():
            for result_file in result_dir.glob("results*.json"):
                with open(result_file) as f:
                    data = json.load(f)
                    results.append(data)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run evaluations on all checkpoints")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be done")
    parser.add_argument("--checkpoint", type=int, help="Evaluate only this checkpoint step")
    args = parser.parse_args()

    # Create output directory
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Find checkpoints
    checkpoints = find_checkpoints()

    if not checkpoints:
        print("No checkpoints found!")
        return

    print(f"Found {len(checkpoints)} checkpoints:")
    for ckpt in checkpoints:
        epoch = get_epoch_for_step(ckpt["step"])
        stats = calculate_tokens_and_flops(ckpt["step"])
        print(f"  Step {ckpt['step']} (Epoch {epoch}): {stats['tokens_millions']}M tokens")

    if args.dry_run:
        print("\nDry run - would evaluate the above checkpoints")
        return

    # Filter to specific checkpoint if requested
    if args.checkpoint:
        checkpoints = [c for c in checkpoints if c["step"] == args.checkpoint]
        if not checkpoints:
            print(f"Checkpoint {args.checkpoint} not found")
            return

    # Create eval config
    eval_config_path = create_eval_config(EVAL_RESULTS_DIR, EVAL_TASKS)
    print(f"\nCreated eval config: {eval_config_path}")

    # Run evaluations
    all_results = []

    for checkpoint in checkpoints:
        result = run_evaluation(checkpoint, eval_config_path, args.num_gpus)

        if result:
            epoch = get_epoch_for_step(checkpoint["step"])
            stats = calculate_tokens_and_flops(checkpoint["step"])

            all_results.append({
                "step": checkpoint["step"],
                "epoch": epoch,
                "tokens": stats["tokens"],
                "tokens_millions": stats["tokens_millions"],
                "flops": stats["flops"],
                "flops_petaflops": stats["flops_petaflops"],
            })

    # Save metadata
    metadata_path = EVAL_RESULTS_DIR / "eval_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump({
            "checkpoints": all_results,
            "tasks": EVAL_TASKS,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    print(f"\nEvaluation metadata saved to: {metadata_path}")
    print(f"Results saved to: {EVAL_RESULTS_DIR}")


if __name__ == "__main__":
    main()
