# Convenience targets for Linux / the lab server (on Windows run the python commands directly).
PY ?= python

.PHONY: test proto demo-prepare demo dashboard chaos up down

test:
	$(PY) -m pytest

proto:
	$(PY) scripts/gen_proto.py

demo-prepare:
	$(PY) -m dfl.demo prepare

# make demo ACT=1   (starts a fresh deployment from the act's checkpoint; safe to rerun)
demo:
	$(PY) -m dfl.demo act$(ACT)

dashboard:
	$(PY) -m dfl.dashboard --host 0.0.0.0

# make chaos SCENARIO=experiments/chaos/mixed.yaml
chaos:
	$(PY) -m dfl.chaos.engine $(SCENARIO)

# Three-machine deployment (deploy/docker). Once: python -m dfl.deploy.multi --hosts A B C --config ... --name ...
# then on each machine: make up MACHINE=a   (b, c on the others)
up:
	docker compose -f deploy/docker/compose.yaml --env-file deploy/docker/.env --profile $(MACHINE) up -d --build

down:
	docker compose -f deploy/docker/compose.yaml --env-file deploy/docker/.env --profile $(MACHINE) down
