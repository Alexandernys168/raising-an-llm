# Raising an LLM

TODO: Overview and introduction to the project. What is it about, what does it consist of, what can it do?


## Installation instruction

TODO


## Usage

TODO: Detailed instructions

First you need to build the Dockerfile:

`docker build ./`

Then you can use the image to run torchrun commands:

`docker run -v ./nanotron_liunlp:/root/nanotron_liunlp:z <image_name> torchrun --nproc_per_node=1 run_train.py --config-file examples/config_tiny_llama.yaml`


## License
The project is licensed under the MIT license (https://opensource.org/license/mit).
