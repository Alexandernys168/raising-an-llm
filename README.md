# Raising an LLM

## Tokenizer (BabyLM 10M, BPE 8k)
- **Fil**: `configs/babylm_bpe_8k.json` (Hugging Face Tokenizers JSON, byte_fallback + ByteLevel)
- **Adapter**: `configs/nanotron_tokenizer_adapter.json` (väg + specialtokens)
- **Validering**: kör `python scripts/validate_tokenizer.py --tokenizer configs/babylm_bpe_8k.json --sample dataset/*.train --out reports/tokenizer_stats.json`
- **Metrik**: avg pieces/word räknas **utan specialtokens** (`add_special_tokens=False`). Mål ≈ 1.2–1.6 på 10M.
- **Determinism**: använd **den incheckade JSON-filen** – **träna inte om** utan specifik anledning.


## Installation instruction

TODO


## Usage

TODO: Detailed instructions

First you need to build the Dockerfile:

`docker build ./ -t liunlp`

Then you can use the image to run torchrun commands:

`docker run --gpus all -v ./nanotron_liunlp:/root/nanotron_liunlp:z liunlp:latest torchrun --nproc_per_node=1 run_train.py --config-file examples/config_liunlp.yaml`

alternatively:

`docker run -it --gpus all -v ./nanotron_liunlp:/root/nanotron_liunlp:z liunlp:latest bash`

`torchrun --nproc_per_node=1 run_train.py --config-file examples/config_liunlp.yaml`

Do not forget to make nvidia accessible from docker image:
`https://docs.docker.com/engine/containers/resource_constraints/#access-an-nvidia-gpu`


## License
The project is licensed under the MIT license (https://opensource.org/license/mit).
