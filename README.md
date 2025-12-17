# Raising an LLM
In this project, we trained and evaluated small language models using a 10M-word dataset. The focus is on exploring how HyperCloning and curriculum learning can improve training efficiency and model performance. HyperCloning allows models to gradually increase in size during training, while curriculum learning helps maintain linguistic knowledge by structuring the data from easy to hard examples. The project demonstrates that combining these approaches can produce robust language models even with limited data and compute resources.

## Tokenizer (BabyLM 10M, BPE 8k)
- **Fil**: `configs/babylm_bpe_8k.json` (Hugging Face Tokenizers JSON, byte_fallback + ByteLevel)
- **Adapter**: `configs/nanotron_tokenizer_adapter.json` (väg + specialtokens)
- **Validering**: kör `python scripts/validate_tokenizer.py --tokenizer configs/babylm_bpe_8k.json --sample dataset/*.train --out reports/tokenizer_stats.json`
- **Metrik**: avg pieces/word räknas **utan specialtokens** (`add_special_tokens=False`). Mål ≈ 1.2–1.6 på 10M.
- **Determinism**: använd **den incheckade JSON-filen** – **träna inte om** utan specifik anledning.


## Installation instruction

This project assumes you have [uv](https://docs.astral.sh/uv/) installed. Please refer to the linked page for how to install it if you don't already have it.

Download text_data.zip from the [BabyLM 2025 challenge](https://osf.io/ryjfm/files) and put the file in the project root.

## Usage

Before training you need to setup access tokens for Huggingface so you can access our datasets. Using read-only tokens should work fine. Optionally you can also setup API keys for Weights&Biases so you can get informative plots from your training runs. Once you have the tokens, create an `env.list` file in the project root that looks like following:

```
HF_TOKEN=your_huggingface_token

# Uncomment either of these lines depending on if you want W&B integration or not:
# WANDB_API_KEY=your_wandb_api_key
# WANDB_MODE=disabled
```

Once you have done the above steps, run the following script from the project root in order to start training a model:

```
./src/training/train.sh nanotron_liunlp/examples/hypercloning/model1.yaml
```

Where the second parameter denotes the model you wish to train. After performing the installation instructions, this script extracts the training data, trains a tokenizer, builds a docker container for training models and runs the container with the specified model config.

Note that if you want to cancel the training after it has started, running Ctrl-C in the terminal will only detach you from the docker container, but not stop the running process. To stop the training, run `docker container ls` to find the running process and stop it with `docker container stop`.

If you later want to run the trained model in the evaluation pipeline, you first need to convert the trained checkpoints from nanotron format to huggingface format. To do so just run the following script:

```
./src/training/convert.sh <checkpoint path> <save path>
```

### Symmetry of weights 
If you want to list the symmetry of weights in the trained model, save the model to huggingface format as displayed above, then run the following script:

Note: You also must be in the nanotron uv venv with its dependencies.

```
./src/training/see_symmetry.sh <hf model path>
```

Measurements are both printed and graphs are saved to the root directory under the name "symImg.png".


### Prompting checkpoint models
If you want to prompt a checkpoint model, run the following command:
```
./src/training/prompt_model.sh checkpoint_path
```
Alternatively, you can specify the checkpoint path in prompt_model.sh


### Detailed usage instructions

If you want to jump into the docker container and work in it manually, first make sure that you have built the container:

```
pushd docker/training
docker build ./ -t liunlp
popd
```

Then you can use the image to run torchrun commands:

```
docker run --env-file env.list --gpus all -v ./:/root/raising-an-llm:z liunlp:latest torchrun --nproc_per_node=1 nanotron_liunlp/run_train.py --config-file nanotron_liunlp/examples/config_liunlp.yaml
```

Alternatively, if you want to enter a shell inside the container, run the following:

```
docker run -it --env-file env.list --gpus all -v ./:/root/raising-an-llm:z liunlp:latest bash
```

## License
The project is licensed under the MIT license (https://opensource.org/license/mit).
