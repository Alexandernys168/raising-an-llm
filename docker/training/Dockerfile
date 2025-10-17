FROM pytorch/pytorch:2.8.0-cuda12.9-cudnn9-devel

WORKDIR /root

ENV CUDA_DEVICE_MAX_CONNECTIONS=1
ENV WANDB_MODE=disabled

RUN apt update
RUN apt install -y curl

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY ./container_build.sh ./

RUN bash container_build.sh

COPY ./container_run.sh ./

ENTRYPOINT ["/bin/bash", "/root/container_run.sh"]
CMD ["torchrun"]
