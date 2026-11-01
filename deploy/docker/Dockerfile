# One image for every role (blob node, coordinator replica, client). CPU torch keeps it small;
# for GPU clients build FROM a CUDA base and install the cu124 wheel instead.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 iptables && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY dfl ./dfl
COPY scripts ./scripts
COPY experiments ./experiments
RUN pip install --no-cache-dir -e . && python scripts/gen_proto.py
ENV PYTHONUNBUFFERED=1
