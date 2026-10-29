from dfl.interfaces import Aggregator
from dfl.plugins.aggregators.fedavg import FedAvg

AGGREGATORS: dict[str, type[Aggregator]] = {
    "fedavg": FedAvg,
    "fedprox": FedAvg,  # FedProx changes the client objective, not the server rule
}


def build_aggregator(cfg: dict) -> Aggregator:
    name = cfg["aggregator"]
    if name not in AGGREGATORS:
        raise KeyError(f"unknown aggregator {name!r}; known: {sorted(AGGREGATORS)}")
    if AGGREGATORS[name] is FedAvg:
        return FedAvg(fixed_point_bits=cfg.get("fixed_point_bits", 24))
    return AGGREGATORS[name]()
