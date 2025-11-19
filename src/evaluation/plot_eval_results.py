#!/usr/bin/env python3
"""
Plot evaluation results vs tokens, epochs, and FLOPs.
Reads results from LightEval output and creates performance curves.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

# Configuration
EVAL_RESULTS_DIR = Path("/home/matah/raising-an-llm/eval_results")
PLOTS_DIR = Path("/home/matah/raising-an-llm/plots")

# Training config for calculating tokens/flops
TRAINING_CONFIG = {
    "micro_batch_size": 10,
    "sequence_length": 1024,
    "global_batch_size": 10,
    "num_params": 18_000_000,  # Approximate model parameters
}

# Epoch to step mapping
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


def get_epoch_for_step(step: int) -> int:
    """Determine which epoch a step belongs to."""
    for epoch, epoch_end_step in sorted(EPOCH_STEPS.items()):
        if step <= epoch_end_step:
            return epoch
    return 10


def calculate_metrics(step: int) -> dict:
    """Calculate tokens and FLOPs for a given step."""
    tokens_per_step = TRAINING_CONFIG["global_batch_size"] * TRAINING_CONFIG["sequence_length"]
    total_tokens = step * tokens_per_step

    flops_per_token = 6 * TRAINING_CONFIG["num_params"]
    total_flops = total_tokens * flops_per_token

    return {
        "epoch": get_epoch_for_step(step),
        "tokens": total_tokens,
        "tokens_millions": total_tokens / 1e6,
        "tokens_billions": total_tokens / 1e9,
        "flops": total_flops,
        "flops_petaflops": total_flops / 1e15,
        "flops_exaflops": total_flops / 1e18,
    }


def load_eval_results() -> dict:
    """Load all evaluation results from the results directory."""
    results = {}

    if not EVAL_RESULTS_DIR.exists():
        print(f"Results directory not found: {EVAL_RESULTS_DIR}")
        return results

    # Look for result files in subdirectories
    for result_dir in EVAL_RESULTS_DIR.iterdir():
        if result_dir.is_dir():
            for result_file in result_dir.glob("results*.json"):
                with open(result_file) as f:
                    data = json.load(f)

                    # Extract step from the config
                    if "config_general" in data and "config" in data["config_general"]:
                        config = data["config_general"]["config"]
                        # Try to find consumed_train_samples or step
                        step = config.get("general", {}).get("step")
                        if step is None:
                            # Try to extract from path
                            parts = str(result_dir).split("/")
                            for part in parts:
                                try:
                                    step = int(part)
                                    break
                                except ValueError:
                                    continue

                        if step and "results" in data:
                            results[step] = data["results"]

    return results


def extract_task_scores(results: dict) -> dict:
    """Extract scores for each task across all checkpoints."""
    task_scores = defaultdict(lambda: {"steps": [], "scores": []})

    for step, task_results in sorted(results.items()):
        for task_name, metrics in task_results.items():
            # Get the main accuracy metric
            if isinstance(metrics, dict):
                # Try different accuracy keys
                score = None
                for key in ["acc", "acc_norm", "accuracy", "em"]:
                    if key in metrics:
                        score = metrics[key]
                        break

                if score is not None:
                    task_scores[task_name]["steps"].append(step)
                    task_scores[task_name]["scores"].append(score)

    return task_scores


def plot_performance_curves(task_scores: dict, save_dir: Path):
    """Create plots for performance vs tokens, epochs, and FLOPs."""
    save_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data
    all_steps = set()
    for task_data in task_scores.values():
        all_steps.update(task_data["steps"])
    all_steps = sorted(all_steps)

    if not all_steps:
        print("No evaluation data found!")
        return

    # Calculate metrics for each step
    epochs = [calculate_metrics(s)["epoch"] for s in all_steps]
    tokens_m = [calculate_metrics(s)["tokens_millions"] for s in all_steps]
    flops_pf = [calculate_metrics(s)["flops_petaflops"] for s in all_steps]

    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(task_scores)))

    # --- Plot 1: Performance vs Epochs ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for (task_name, task_data), color in zip(task_scores.items(), colors):
        task_epochs = [calculate_metrics(s)["epoch"] for s in task_data["steps"]]
        # Simplify task name for legend
        simple_name = task_name.replace("_cf", "").replace("custom|", "").split("|")[0]
        ax.plot(task_epochs, task_data["scores"], 'o-', label=simple_name, color=color, markersize=6)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Performance vs Training Epochs", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_epochs.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_epochs.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 2: Performance vs Tokens ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for (task_name, task_data), color in zip(task_scores.items(), colors):
        task_tokens = [calculate_metrics(s)["tokens_millions"] for s in task_data["steps"]]
        simple_name = task_name.replace("_cf", "").replace("custom|", "").split("|")[0]
        ax.plot(task_tokens, task_data["scores"], 'o-', label=simple_name, color=color, markersize=6)

    ax.set_xlabel("Tokens Seen (Millions)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Performance vs Tokens Seen", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_tokens.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_tokens.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 3: Performance vs FLOPs ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for (task_name, task_data), color in zip(task_scores.items(), colors):
        task_flops = [calculate_metrics(s)["flops_petaflops"] for s in task_data["steps"]]
        simple_name = task_name.replace("_cf", "").replace("custom|", "").split("|")[0]
        ax.plot(task_flops, task_data["scores"], 'o-', label=simple_name, color=color, markersize=6)

    ax.set_xlabel("FLOPs (PetaFLOPs)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Performance vs Compute (FLOPs)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_flops.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_flops.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 4: Average Performance ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Calculate average across tasks for each step
    avg_scores = {}
    for step in all_steps:
        scores = []
        for task_data in task_scores.values():
            if step in task_data["steps"]:
                idx = task_data["steps"].index(step)
                scores.append(task_data["scores"][idx])
        if scores:
            avg_scores[step] = np.mean(scores)

    avg_steps = sorted(avg_scores.keys())
    avg_values = [avg_scores[s] for s in avg_steps]
    avg_epochs = [calculate_metrics(s)["epoch"] for s in avg_steps]
    avg_tokens = [calculate_metrics(s)["tokens_millions"] for s in avg_steps]
    avg_flops = [calculate_metrics(s)["flops_petaflops"] for s in avg_steps]

    # Subplot 1: vs Epochs
    axes[0].plot(avg_epochs, avg_values, 'o-', color='blue', linewidth=2, markersize=8)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Average Accuracy", fontsize=12)
    axes[0].set_title("Avg Performance vs Epochs", fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1)

    # Subplot 2: vs Tokens
    axes[1].plot(avg_tokens, avg_values, 'o-', color='green', linewidth=2, markersize=8)
    axes[1].set_xlabel("Tokens (Millions)", fontsize=12)
    axes[1].set_ylabel("Average Accuracy", fontsize=12)
    axes[1].set_title("Avg Performance vs Tokens", fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    # Subplot 3: vs FLOPs
    axes[2].plot(avg_flops, avg_values, 'o-', color='red', linewidth=2, markersize=8)
    axes[2].set_xlabel("FLOPs (PetaFLOPs)", fontsize=12)
    axes[2].set_ylabel("Average Accuracy", fontsize=12)
    axes[2].set_title("Avg Performance vs FLOPs", fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_dir / "average_performance.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "average_performance.pdf", bbox_inches='tight')
    plt.close()

    print(f"Plots saved to: {save_dir}")


def save_results_table(task_scores: dict, save_dir: Path):
    """Save results as a JSON table for reference."""
    save_dir.mkdir(parents=True, exist_ok=True)

    table_data = []

    all_steps = set()
    for task_data in task_scores.values():
        all_steps.update(task_data["steps"])

    for step in sorted(all_steps):
        metrics = calculate_metrics(step)
        row = {
            "step": step,
            "epoch": metrics["epoch"],
            "tokens_millions": round(metrics["tokens_millions"], 2),
            "flops_petaflops": round(metrics["flops_petaflops"], 4),
        }

        for task_name, task_data in task_scores.items():
            if step in task_data["steps"]:
                idx = task_data["steps"].index(step)
                simple_name = task_name.replace("_cf", "").replace("custom|", "").split("|")[0]
                row[simple_name] = round(task_data["scores"][idx], 4)

        table_data.append(row)

    # Save as JSON
    with open(save_dir / "results_table.json", "w") as f:
        json.dump(table_data, f, indent=2)

    # Also save as CSV-like format
    if table_data:
        headers = list(table_data[0].keys())
        with open(save_dir / "results_table.csv", "w") as f:
            f.write(",".join(headers) + "\n")
            for row in table_data:
                values = [str(row.get(h, "")) for h in headers]
                f.write(",".join(values) + "\n")

    print(f"Results table saved to: {save_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot evaluation results")
    parser.add_argument("--results-dir", type=Path, default=EVAL_RESULTS_DIR,
                        help="Directory containing evaluation results")
    parser.add_argument("--output-dir", type=Path, default=PLOTS_DIR,
                        help="Directory to save plots")
    args = parser.parse_args()

    print(f"Loading results from: {args.results_dir}")

    # Load results
    results = load_eval_results()

    if not results:
        print("No results found! Make sure evaluations have been run.")
        print(f"Looking in: {args.results_dir}")
        return

    print(f"Found results for {len(results)} checkpoints")

    # Extract task scores
    task_scores = extract_task_scores(results)

    if not task_scores:
        print("No task scores could be extracted from results.")
        return

    print(f"Found scores for {len(task_scores)} tasks:")
    for task_name in task_scores:
        print(f"  - {task_name}")

    # Create plots
    plot_performance_curves(task_scores, args.output_dir)

    # Save results table
    save_results_table(task_scores, args.output_dir)


if __name__ == "__main__":
    main()
