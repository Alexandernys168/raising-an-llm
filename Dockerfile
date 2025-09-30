FROM ubuntu:22.04

WORKDIR /root

ENV CUDA_DEVICE_MAX_CONNECTIONS=1

RUN apt update
RUN apt install -y curl wget build-essential python3 python3-pip

RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
RUN mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
RUN wget https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda-repo-ubuntu2204-12-9-local_12.9.1-575.57.08-1_amd64.deb
RUN dpkg -i cuda-repo-ubuntu2204-12-9-local_12.9.1-575.57.08-1_amd64.deb
RUN cp /var/cuda-repo-ubuntu2204-12-9-local/cuda-*-keyring.gpg /usr/share/keyrings/
RUN apt-get update
RUN apt-get -y install cuda-toolkit-12-9
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-drivers

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY ./container_build.sh ./

RUN bash container_build.sh

COPY ./container_run.sh ./

ENTRYPOINT ["/bin/bash", "/root/container_run.sh"]
CMD ["torchrun"]
