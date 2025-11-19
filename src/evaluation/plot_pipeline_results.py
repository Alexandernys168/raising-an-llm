#!/usr/bin/env python3
"""
Plot evaluation results from evaluation-pipeline-2025.
Creates performance curves vs tokens, epochs, and FLOPs.
"""

import re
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
    "num_params": 18_000_000,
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
    }


def parse_report(report_path: Path) -> dict:
    """Parse a best_temperature_report.txt file and extract scores."""
    scores = {}

    with open(report_path) as f:
        content = f.read()

    # Extract average accuracy
    avg_match = re.search(r"### AVERAGE ACCURACY\n([\d.]+)", content)
    if avg_match:
        scores["average"] = float(avg_match.group(1))

    # Extract field accuracy
    field_section = re.search(r"### FIELD ACCURACY\n(.*?)(?=###|\Z)", content, re.DOTALL)
    if field_section:
        for line in field_section.group(1).strip().split("\n"):
            if ":" in line:
                name, value = line.split(":")
                scores[f"field_{name.strip()}"] = float(value.strip())

    # Extract linguistics term accuracy
    ling_section = re.search(r"### LINGUISTICS_TERM ACCURACY\n(.*?)(?=###|\Z)", content, re.DOTALL)
    if ling_section:
        for line in ling_section.group(1).strip().split("\n"):
            if ":" in line:
                name, value = line.split(":")
                scores[f"ling_{name.strip()}"] = float(value.strip())

    return scores


def load_all_results() -> dict:
    """Load all evaluation results from report files."""
    results = defaultdict(lambda: defaultdict(dict))

    for step_dir in EVAL_RESULTS_DIR.iterdir():
        if not step_dir.is_dir():
            continue

        try:
            step = int(step_dir.name)
        except ValueError:
            continue

        # Find report files
        for report_file in step_dir.rglob("best_temperature_report.txt"):
            # Extract task from path
            parts = report_file.parts
            for i, part in enumerate(parts):
                if part in ["blimp", "ewok", "entity_tracking", "wug_adj", "wug_past", "comps"]:
                    task = part
                    break
            else:
                task = "unknown"

            scores = parse_report(report_file)
            results[step][task] = scores

    return results


def plot_performance_curves(results: dict, save_dir: Path):
    """Create plots for performance vs tokens, epochs, and FLOPs."""
    save_dir.mkdir(parents=True, exist_ok=True)

    # Collect data
    steps = sorted(results.keys())
    if not steps:
        print("No results found!")
        return

    # Get all tasks
    tasks = set()
    for step_results in results.values():
        tasks.update(step_results.keys())
    tasks = sorted(tasks)

    # Calculate metrics for each step
    epochs = [calculate_metrics(s)["epoch"] for s in steps]
    tokens_m = [calculate_metrics(s)["tokens_millions"] for s in steps]
    flops_pf = [calculate_metrics(s)["flops_petaflops"] for s in steps]

    # --- Plot 1: Average accuracy per task vs Epochs ---
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(tasks)))

    for task, color in zip(tasks, colors):
        task_steps = []
        task_scores = []
        for step in steps:
            if task in results[step] and "average" in results[step][task]:
                task_steps.append(step)
                task_scores.append(results[step][task]["average"])

        if task_steps:
            task_epochs = [calculate_metrics(s)["epoch"] for s in task_steps]
            ax.plot(task_epochs, task_scores, 'o-', label=task, color=color, markersize=6)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Model Performance vs Training Epochs", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_epochs.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_epochs.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 2: Performance vs Tokens ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for task, color in zip(tasks, colors):
        task_steps = []
        task_scores = []
        for step in steps:
            if task in results[step] and "average" in results[step][task]:
                task_steps.append(step)
                task_scores.append(results[step][task]["average"])

        if task_steps:
            task_tokens = [calculate_metrics(s)["tokens_millions"] for s in task_steps]
            ax.plot(task_tokens, task_scores, 'o-', label=task, color=color, markersize=6)

    ax.set_xlabel("Tokens Seen (Millions)", fontsize=12)
    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Model Performance vs Tokens Seen", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_tokens.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_tokens.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 3: Performance vs FLOPs ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for task, color in zip(tasks, colors):
        task_steps = []
        task_scores = []
        for step in steps:
            if task in results[step] and "average" in results[step][task]:
                task_steps.append(step)
                task_scores.append(results[step][task]["average"])

        if task_steps:
            task_flops = [calculate_metrics(s)["flops_petaflops"] for s in task_steps]
            ax.plot(task_flops, task_scores, 'o-', label=task, color=color, markersize=6)

    ax.set_xlabel("FLOPs (PetaFLOPs)", fontsize=12)
    ax.set_ylabel("Average Accuracy (%)", fontsize=12)
    ax.set_title("Model Performance vs Compute (FLOPs)", fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "performance_vs_flops.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "performance_vs_flops.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 4: Combined average performance ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Calculate overall average across tasks
    avg_scores = {}
    for step in steps:
        scores = []
        for task in tasks:
            if task in results[step] and "average" in results[step][task]:
                scores.append(results[step][task]["average"])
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
    axes[0].set_ylabel("Average Accuracy (%)", fontsize=12)
    axes[0].set_title("Avg Performance vs Epochs", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Subplot 2: vs Tokens
    axes[1].plot(avg_tokens, avg_values, 'o-', color='green', linewidth=2, markersize=8)
    axes[1].set_xlabel("Tokens (Millions)", fontsize=12)
    axes[1].set_ylabel("Average Accuracy (%)", fontsize=12)
    axes[1].set_title("Avg Performance vs Tokens", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # Subplot 3: vs FLOPs
    axes[2].plot(avg_flops, avg_values, 'o-', color='red', linewidth=2, markersize=8)
    axes[2].set_xlabel("FLOPs (PetaFLOPs)", fontsize=12)
    axes[2].set_ylabel("Average Accuracy (%)", fontsize=12)
    axes[2].set_title("Avg Performance vs FLOPs", fontsize=12)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "average_performance.png", dpi=150, bbox_inches='tight')
    plt.savefig(save_dir / "average_performance.pdf", bbox_inches='tight')
    plt.close()

    # --- Plot 5: BLiMP field breakdown ---
    if "blimp" in tasks:
        fig, ax = plt.subplots(figsize=(12, 6))

        fields = ["field_syntax", "field_morphology", "field_syntax/semantics", "field_semantics"]
        field_labels = ["Syntax", "Morphology", "Syntax/Semantics", "Semantics"]
        colors = plt.cm.Set2(np.linspace(0, 1, len(fields)))

        for field, label, color in zip(fields, field_labels, colors):
            field_steps = []
            field_scores = []
            for step in steps:
                if "blimp" in results[step] and field in results[step]["blimp"]:
                    field_steps.append(step)
                    field_scores.append(results[step]["blimp"][field])

            if field_steps:
                field_epochs = [calculate_metrics(s)["epoch"] for s in field_steps]
                ax.plot(field_epochs, field_scores, 'o-', label=label, color=color, markersize=6)

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Accuracy (%)", fontsize=12)
        ax.set_title("BLiMP Performance by Linguistic Field", fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / "blimp_fields_vs_epochs.png", dpi=150, bbox_inches='tight')
        plt.savefig(save_dir / "blimp_fields_vs_epochs.pdf", bbox_inches='tight')
        plt.close()

    print(f"Plots saved to: {save_dir}")


def save_results_table(results: dict, save_dir: Path):
    """Save results as JSON and CSV tables."""
    save_dir.mkdir(parents=True, exist_ok=True)

    table_data = []
    steps = sorted(results.keys())

    for step in steps:
        metrics = calculate_metrics(step)
        row = {
            "step": step,
            "epoch": metrics["epoch"],
            "tokens_millions": round(metrics["tokens_millions"], 2),
            "flops_petaflops": round(metrics["flops_petaflops"], 4),
        }

        for task, scores in results[step].items():
            if "average" in scores:
                row[f"{task}_avg"] = round(scores["average"], 2)

        table_data.append(row)

    # Save as JSON
    with open(save_dir / "results_table.json", "w") as f:
        json.dump(table_data, f, indent=2)

    # Save as CSV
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

    parser = argparse.ArgumentParser(description="Plot evaluation pipeline results")
    parser.add_argument("--results-dir", type=Path, default=EVAL_RESULTS_DIR,
                        help="Directory containing evaluation results")
    parser.add_argument("--output-dir", type=Path, default=PLOTS_DIR,
                        help="Directory to save plots")
    args = parser.parse_args()

    print(f"Loading results from: {args.results_dir}")

    # Load results
    results = load_all_results()

    if not results:
        print("No results found!")
        return

    print(f"Found results for {len(results)} checkpoints")
    for step in sorted(results.keys()):
        tasks = list(results[step].keys())
        print(f"  Step {step}: {', '.join(tasks)}")

    # Create plots
    plot_performance_curves(results, args.output_dir)

    # Save results table
    save_results_table(results, args.output_dir)


if __name__ == "__main__":
    main()
