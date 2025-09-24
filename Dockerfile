FROM ubuntu:24.04

WORKDIR /root

ENV CUDA_DEVICE_MAX_CONNECTIONS=1

COPY ./container_build.sh ./

RUN bash container_build.sh

COPY ./container_run.sh ./

ENTRYPOINT ["/bin/bash", "/root/container_run.sh"]
CMD ["torchrun"]
