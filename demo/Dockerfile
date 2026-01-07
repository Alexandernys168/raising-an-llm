FROM python:3.11-slim

WORKDIR /app

# Install PyTorch (CPU) and dependencies
RUN pip install --no-cache-dir \
    torch \
    fastapi \
    uvicorn \
    transformers \
    accelerate \
    huggingface_hub

# Copy server code
COPY server.py .

# Expose port
EXPOSE 8000

# Run server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
