# Raising an LLM

TODO: Overview and introduction to the project. What is it about, what does it consist of, what can it do?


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
