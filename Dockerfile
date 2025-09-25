FROM ubuntu:22.04

WORKDIR /root

ENV CUDA_DEVICE_MAX_CONNECTIONS=1

RUN apt update
RUN apt install -y curl wget build-essential python3 python3-pip

RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
RUN dpkg -i cuda-keyring_1.1-1_all.deb

RUN apt update
RUN apt install -y cuda-toolkit nvidia-gds
RUN apt -V install -y libnvidia-compute-580 nvidia-dkms-580-open
RUN apt -V install -y libnvidia-compute-580 nvidia-dkms-580
# RUN apt install -y cuda-drivers
RUN apt install -y nvidia-container-runtime

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY ./container_build.sh ./

RUN bash container_build.sh

COPY ./container_run.sh ./

ENTRYPOINT ["/bin/bash", "/root/container_run.sh"]
CMD ["torchrun"]
