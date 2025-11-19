# pip install -U datasets huggingface_hub pyarrow pandas

from datasets import Dataset, DatasetDict, Features, Value
from huggingface_hub import login, create_repo, HfApi
import pandas as pd
import numpy as np
import os

# 0) Auth (prefer env var to avoid prompts)
# export HUGGINGFACE_HUB_TOKEN=hf_xxx
if "HUGGINGFACE_HUB_TOKEN" not in os.environ:
    login()  # or set env var above and skip

# 1) Choose repo id under your org
REPO_ID = "Raising-an-llm/babylm-10m-easy-medium-hard-split"  #

# 2) Create (or ensure) a *private* dataset repo
create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)

# 3) Load your CSV
csv_path = "combined_buckets.csv"      # or .csv.gz
df = pd.read_csv(csv_path)

# 4) (Optional) tidy dtypes
float_cols = ["ppl","mnll","parity_intra","avg_sent_len_words","quote_ratio","speaker_tag_ratio","alpha_frac"]
int_cols   = ["idx","char_len","token_len_model","num_lines","num_sents","num_words"]
for c in float_cols:
    if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
for c in int_cols:
    if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
for c in ["source","text"]:
    if c in df: df[c] = df[c].astype(str)

# 5) Define a schema (only the columns you actually have will be used)
features = Features({
    "idx": Value("int64"),
    "source": Value("string"),
    "ppl": Value("float32"),
    "mnll": Value("float32"),
    "parity_intra": Value("float32"),
    "char_len": Value("int64"),
    "token_len_model": Value("int64"),
    "num_lines": Value("int64"),
    "num_sents": Value("int64"),
    "num_words": Value("int64"),
    "avg_sent_len_words": Value("float32"),
    "quote_ratio": Value("float32"),
    "speaker_tag_ratio": Value("float32"),
    "alpha_frac": Value("float32"),
    "text": Value("string"),
    "bucket": Value("string")
})

use_cols = [c for c in features.keys() if c in df.columns]
ds = Dataset.from_pandas(
    df[use_cols],
    features=Features({k: features[k] for k in use_cols}),
    preserve_index=False
)
dds = DatasetDict({"train": ds})

# 6) Push privately (parquet shards are created automatically)
dds.push_to_hub(REPO_ID, private=True, commit_message="Initial private upload: PPL + parity + metadata")
print(f"Pushed to https://huggingface.co/datasets/{REPO_ID} (private)")
