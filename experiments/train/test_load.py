from datasets import load_dataset

HF_TOKEN = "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"
REPO_ID = "Raising-an-llm/babylm-10m-easy-medium-hard-split"

# Load the dataset with auth token
ds = load_dataset(REPO_ID)

print(ds)
print(ds['train'][0])  # example first sample
