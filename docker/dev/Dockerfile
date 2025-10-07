FROM python:3.11

RUN apt-get update && \
    apt-get install -y python3-pip python3-dev poppler-utils git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy requirements and install dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements.txt && \

# The workspace will be mounted as a volume at runtime
CMD ["bash"]
