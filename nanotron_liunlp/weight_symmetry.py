from torch.nn import functional
from transformers import AutoModelForCausalLM
import polars as pl
import seaborn as sns
from matplotlib import pyplot as plt
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--HF_model", type=str, required=True, help="path to checkpoint")

hf_model = parser.parse_args().HF_model



model = AutoModelForCausalLM.from_pretrained(
    hf_model,
    trust_remote_code=True,
)

def cosine_similarities(weight, clone_dim):
    clone_size = weight.shape[clone_dim] // 2

    if clone_dim == 1:
        return functional.cosine_similarity(
            weight[:, :clone_size], weight[:, clone_size:]
        )
    else:
        return functional.cosine_similarity(
            weight[:clone_size], weight[clone_size:]
        )

print(model.model)

print(cosine_similarities(model.model.embed_tokens.weight, 1).mean())


_symmetries = []

for _layer in model.model.layers:
    _layer_symmetries = {}
    # TODO: Check if symmetry dimensions are correct!
    for _qkv in ("q_proj", "k_proj", "v_proj"):
        _layer_symmetries[_qkv] = cosine_similarities(
            getattr(_layer.self_attn, _qkv).weight, 0
        ).mean()

    _layer_symmetries["o_proj"] = cosine_similarities(_layer.self_attn.o_proj.weight, 0).mean()

    _layer_symmetries["gate_proj"] = cosine_similarities(
        _layer.mlp.gate_proj.weight, 0
    ).mean()
    _layer_symmetries["up_proj"] = cosine_similarities(
        _layer.mlp.up_proj.weight, 0
    ).mean()
    _layer_symmetries["down_proj"] = cosine_similarities(
        _layer.mlp.down_proj.weight, 0
    ).mean()

    _symmetries.append(_layer_symmetries)

symmetries = pl.from_dicts(_symmetries)
print("====Symmetries====\n", symmetries)

_fig, _ax = plt.subplots(3, 3, figsize=(8, 6), tight_layout=True, sharex=True)

for _axis, _column in zip(_ax.ravel(), symmetries.columns):
    sns.lineplot(symmetries[_column], ax=_axis)
    _axis.set_title(_column)

sns.lineplot(symmetries.select(pl.mean_horizontal("*")).to_series(), ax=_ax[2, 1])
_ax[2, 1].set_title("Mean")

for _axis in _ax[:, 0]:
    _axis.set_ylabel("Cosine similarity")

for _axis in _ax[-1]:
    _axis.set_xlabel("Layer")

#_fig
plt.savefig("symImg.png")

print(symmetries.select(total=pl.mean_horizontal("*")).mean())