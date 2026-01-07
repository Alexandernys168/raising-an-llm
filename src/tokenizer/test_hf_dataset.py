#!/usr/bin/env python3
"""Quick test script to check HF dataset format and splits."""
import os
from datasets import load_dataset

DATASET_NAME = "Raising-an-llm/babylm-10m-easy-medium-hard-split"
TOKEN = os.environ.get("HF_TOKEN")

print(f"Loading dataset: {DATASET_NAME}")
print(f"Using token: {'Yes' if TOKEN else 'No (set HF_TOKEN env var)'}\n")

# Load dataset info
dataset = load_dataset(DATASET_NAME, token=TOKEN)

print("Available splits:")
for split_name in dataset.keys():
    split = dataset[split_name]
    print(f"  - {split_name}: {len(split)} examples")

print("\nColumn names:", dataset[list(dataset.keys())[0]].column_names)

# Check bucket distribution
train_split = dataset["train"]
if "bucket" in train_split.column_names:
    from collections import Counter
    buckets = Counter(train_split["bucket"])
    print("\nBucket distribution:")
    for bucket, count in sorted(buckets.items()):
        print(f"  - {bucket}: {count} examples")

# Show sample from each bucket
print("\n" + "="*50)
print("Sample from each bucket:")
print("="*50)

if "bucket" in train_split.column_names:
    seen_buckets = set()
    for example in train_split:
        bucket = example.get("bucket", "unknown")
        if bucket not in seen_buckets:
            seen_buckets.add(bucket)
            text = example.get("text", str(example))
            preview = text[:200] + "..." if len(text) > 200 else text
            print(f"\n[{bucket}] Example preview:")
            print(preview)
else:
    sample = train_split[0]
    text = sample.get("text", str(sample))
    preview = text[:200] + "..." if len(text) > 200 else text
    print(f"\nFirst example preview:")
    print(preview)
