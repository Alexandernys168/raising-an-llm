from datasets import load_dataset, DatasetDict
import os

ds = load_dataset(
    "Raising-an-llm/babylm-10m-ppl-parity",
    split="train",
    token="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",   # pass token explicitly (datasets>=2.14)
)
import numpy as np

# 1) Filtrera
def _keep(ex):
    m = ex.get("mnll", None)
    L = ex.get("token_len_model", None)
    return (
        L is not None and L > 8 and
        m is not None
    )

ds_f = ds.filter(_keep)
print("Efter filter:", len(ds_f))

# 2) Hämta mnll som numpy
mnll = np.array(ds_f["mnll"], dtype=float)
n_buckets = 3
edges = np.quantile(mnll, np.linspace(0, 1, n_buckets + 1))
buckets_num = np.searchsorted(edges, mnll, side="right") - 1
buckets_num = np.clip(buckets_num, 0, n_buckets - 1)

# 3) Map numbers -> labels
label_map = {0: "Easy", 1: "Medium", 2: "Hard"}
buckets_lbl = [label_map[int(b)] for b in buckets_num]

# 4) Add column + print stats
ds_f = ds_f.add_column("bucket", buckets_lbl)
print("Bucket edges (mnll):", edges.tolist())
# Show counts per label
unique, counts = np.unique(buckets_lbl, return_counts=True)
print(dict(zip(unique, counts)))

ds_f = ds_f.sort("mnll")           # within-bucket ordering by difficulty
ds_f = ds_f.sort("bucket")      # bucket order Easy->...->Hard

# 5) Export
#ds_f.to_csv("dataset_with_mnll_buckets.csv")
repo_id = "Raising-an-llm/mnll-buckets-sorted"
DatasetDict({"train": ds_f}).push_to_hub(
    repo_id,
    private=True,
    token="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",
    commit_message="Add filtered dataset with MNLL buckets which are sorted (Easy/Medium/Hard)"
)
