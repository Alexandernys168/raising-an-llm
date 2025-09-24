FROM python:3

RUN apt-get update && \
    apt-get install -y python3-pip python3-dev poppler-utils tesseract-ocr && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install -r requirements.txt
RUN pip install -i https://pypi.org/simple/ bitsandbytes

CMD ["bash"]
