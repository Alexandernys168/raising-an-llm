import subprocess
import pathlib
import re

# -----------------------------
# CONFIG
# -----------------------------
MODEL_NAME = "gpt2"
BACKEND = "causal"
DATA_ROOT = pathlib.Path("evaluation_data/fast_eval")
OUTPUT_DIR = pathlib.Path("results_fast_eval")

# Map of tasks to folders
TASKS = {
    "blimp": "blimp_fast",
    "ewok": "ewok_fast",                  # unzip first
    "entity_tracking": "entity_tracking_fast",
    "wug_adj": "wug_adj_nominalization",
    "wug_past": "wug_past_tense",
}

# -----------------------------
# RUN FAST_EVAL TASKS
# -----------------------------
summary_results = []

for task, folder in TASKS.items():
    data_path = DATA_ROOT / folder
    if not data_path.exists():
        print(f"[WARNING] Folder not found: {data_path}, skipping {task}")
        continue

    print(f"\n=== Running task: {task} ===")

    # Run the evaluation script
    cmd = [
        "python", "-m", "evaluation_pipeline.sentence_zero_shot.run",
        "--data_path", str(data_path),
        "--task", task,
        "--model_path_or_name", MODEL_NAME,
        "--backend", BACKEND,
        "--output_dir", str(OUTPUT_DIR),
        "--save_predictions"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout
    print(output)  # prints all task output

    # Extract the final average score
    match = re.search(r"### AVERAGE [^\n]+\n([\d\.]+)", output)
    if match:
        avg_score = float(match.group(1))
    else:
        avg_score = None

    summary_results.append((task, avg_score))

# -----------------------------
# PRINT SIMPLE SUMMARY
# -----------------------------
print("\n=== FAST_EVAL SUMMARY ===")
for task, score in summary_results:
    print(f"{task}: {score if score is not None else 'N/A'}")
