FROM nvcr.io/nvidia/pytorch:24.03-py3

WORKDIR /app

# System deps for NCCL + IB
RUN apt-get update && apt-get install -y --no-install-recommends \
    ibverbs-utils libibverbs-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./

# Default: overridden by torchrun in K8s command
CMD ["python", "train.py"]
