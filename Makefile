# Convenience targets for Linux / macOS / Git Bash (on Windows PowerShell run the python commands directly,
# or the scripts/demo/*.ps1 wrappers). Every target is a one-line python command; see README.md.
PY ?= .venv/bin/python
CONFIG ?= experiments/e1/iid.yaml
SCENARIO ?= experiments/chaos/smoke.yaml
OVERRIDES ?=

.PHONY: help test lint proto exp grid deploy chaos dashboard demo-prepare demo docker-up docker-down

help:
	@echo "make test | lint | proto"
	@echo "make exp ID=E8 [ARGS='--variant cifar --dry-run']        experiment by ID (experiments/registry.yaml)"
	@echo "make grid GRID=experiments/e2/grid.yaml [ARGS='--shard 0/4 --claim']"
	@echo "make deploy [CONFIG=..] [OVERRIDES='rounds=5']          one-machine deployment, 3 Raft replicas"
	@echo "make chaos [CONFIG=..] [SCENARIO=..]                    the same under a chaos scenario, 3 loopback hosts"
	@echo "make dashboard                                          live dashboard on :8080, ingest on :7900"
	@echo "make demo-prepare; make demo ACT=2 [ARGS=--no-pause]    live demo (ACT=1..6, all)"
	@echo "make docker-up HOST=<ip> | docker-down                 optional Docker extra (Linux, root)"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check dfl tests analysis scripts

proto:
	$(PY) scripts/gen_proto.py

exp:
	$(PY) -m dfl.exp $(ID) $(ARGS)

grid:
	$(PY) -m dfl.grid $(GRID) $(ARGS)

deploy:
	$(PY) -m dfl.deploy.local --config $(CONFIG) --replicas 3 $(OVERRIDES)

chaos:
	$(PY) -m dfl.deploy.local --config $(CONFIG) --replicas 3 --hosts 3 --scenario $(SCENARIO) $(OVERRIDES)

dashboard:
	$(PY) -m dfl.obs.dashboard --listen 127.0.0.1:8080 --ingest 127.0.0.1:7900

demo-prepare:
	$(PY) scripts/demo/demo.py prepare

# make demo ACT=4 ARGS=--deployed   (ACT=1..6 or all; each act starts a fresh deployment, safe to rerun)
demo:
	$(PY) scripts/demo/demo.py $(if $(filter all,$(ACT)),all,act$(ACT)) $(ARGS)

# Optional Docker extra (Linux with root only, not on SLURM): the plan comes from
#   python -m dfl.deploy.lan plan --config ... --hosts IP_A IP_B IP_C --out runs/_plans/lan.json
docker-up:
	HOST=$(HOST) docker compose -f deploy/docker/compose.yaml --profile agent up -d --build

docker-down:
	docker compose -f deploy/docker/compose.yaml --profile agent --profile driver down
