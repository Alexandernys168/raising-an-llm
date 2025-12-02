from datasets import load_dataset, DatasetDict
import os

ds = load_dataset(
    "Raising-an-llm/babylm-10m-easy-medium-hard-split",
    split="train",
    token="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",   # pass token explicitly (datasets>=2.14)
)
import numpy as np



ds_f = ds.sort("mnll")           # within-bucket ordering by difficulty


# 5) Export
#ds_f.to_csv("dataset_with_mnll_buckets.csv")
repo_id = "Raising-an-llm/babylm-10m-easy-medium-hard-sorted"
DatasetDict({"train": ds_f}).push_to_hub(
    repo_id,
    private=True,
    token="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",
    commit_message="Add filtered dataset with MNLL buckets which are sorted (Easy/Medium/Hard)"
)
