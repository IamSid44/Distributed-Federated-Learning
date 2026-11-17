# OPTIONAL extra, Linux with root (Docker) only; not usable on SLURM (no Docker or root there: use
# scripts/slurm/deploy.sbatch). On plain LAN machines without Docker use python -m dfl.deploy.lan.
#
# One image for every machine: it runs that machine's node agent (dfl.deploy.agent), which spawns
# the blob nodes, coordinator replicas and clients the plan gives the machine, with a chaos proxy
# on every link. CPU torch keeps it small; for GPU clients build FROM a CUDA base and install the
# matching CUDA wheel instead.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY dfl ./dfl
COPY scripts ./scripts
COPY experiments ./experiments
RUN pip install --no-cache-dir -e ".[dash]" && python scripts/gen_proto.py
ENV PYTHONUNBUFFERED=1
