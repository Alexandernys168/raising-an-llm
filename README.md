# Raising an LLM
In this project, we trained and evaluated small language models using a 10M-word dataset. The focus is on exploring how HyperCloning and curriculum learning can improve training efficiency and model performance. HyperCloning allows models to gradually increase in size during training, while curriculum learning helps maintain linguistic knowledge by structuring the data from easy to hard examples. The project demonstrates that combining these approaches can produce robust language models even with limited data and compute resources. See the [final presentation](final-presentation.pdf) for more details.

Pretraining dataset: [Raising-an-llm/babylm-10m-easy-medium-hard-sorted](https://huggingface.co/datasets/Raising-an-llm/babylm-10m-easy-medium-hard-sorted)

## Demo

The project includes an interactive web demo for comparing the base and instruction-tuned TinyStories models side-by-side. The demo runs a FastAPI server in Docker that loads both 30M parameter models and generates stories in parallel, streaming the output in real-time. Users can enter custom prompts or select from preset story templates (using words, from summary, or with features) and quick story buttons. The interface allows adjusting temperature and max tokens for generation. To run the demo, execute `./demo/run_demo.sh` and open http://localhost:8000 in your browser.

- Models: [tinystories-30m-base](https://huggingface.co/Raising-an-llm/tinystories-30m-base), [tinystories-30m-instruct](https://huggingface.co/Raising-an-llm/tinystories-30m-instruct)
- Datasets: [ltg/babylm-2024-baby-cosmo-fine-10m](https://huggingface.co/datasets/ltg/babylm-2024-baby-cosmo-fine-10m), [roneneldan/TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct)

![Demo Screenshot](demo/demo.png)

## Installation instruction

This project assumes you have [uv](https://docs.astral.sh/uv/) installed. Please refer to the linked page for how to install it if you don't already have it.

Download text_data.zip from the [BabyLM 2025 challenge](https://osf.io/ryjfm/files) and put the file in the project root.

The following instructions assumes you run this at the AI Academy lab computers. This project is runnable on other computers as long as you have a NVIDIA GPU and docker installed.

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

Where the second parameter denotes the model you wish to train. After performing the installation instructions, this script extracts the training data, trains a tokenizer, builds a docker container for training models and runs the container with the specified model config. The training saves checkpoints at regular intervals. Exactly when and where these checkpoints are saved are specified in the model config (see the `checkpoints` section in the config file).

Check model1.yaml and model2.yaml configurations as references for initializing a base model (model1.yaml) and for scaling a model through hypercloning (model2.yaml)

Note that if you want to cancel the training after it has started, running Ctrl-C in the terminal will only detach you from the docker container, but not stop the running process. To stop the training, run `docker container ls` to find the running process and stop it with `docker container stop`.

If you later want to run the trained model in the evaluation pipeline, you first need to convert the trained checkpoints from nanotron format to huggingface format. To do so run the following script:

```
./src/training/convert.sh <checkpoint path> <save path>

# Example usage:
# ./src/training/convert.sh checkpoints/experiments/baseline/10000 hf_model/experiments/baseline/10000
```

Then, to run some benchmark (for example BLiMP) against the trained model, `cd` into the evaluation-pipeline-2025 folder and run the following command:

```
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp --model_path_or_name <converted model path> --backend causal --output_dir results_fast_eval --save_predictions

# Example usage using the converted model from the last example:
# python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp --model_path_or_name ../hf_model/experiments/baseline/10000 --backend causal --output_dir results_fast_eval --save_predictions
```

Detailed usage instructions for the evaluation pipeline can be found in the `evaluation-pipeline-2025` folder.

## Models
The majority of models we trained and presented in the report can be located in the `nanotron_liunlp/examples/hypercloning` folder

## Prompting checkpoint models
If you want to prompt a checkpoint model, run the following command:
```
./src/training/prompt_model.sh checkpoint_path
```
Alternatively, you can specify the checkpoint path in prompt_model.sh


## Debugging instructions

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
