from dfl.interfaces import Aggregator
from dfl.plugins.aggregators.fedavg import FedAvg
from dfl.plugins.aggregators.robust import CoordinateMedian, FLTrust, Krum, NormClip, TrimmedMean

AGGREGATORS: dict[str, type[Aggregator]] = {
    "fedavg": FedAvg,
    "fedprox": FedAvg,  # FedProx changes the client objective, not the server rule
    "median": CoordinateMedian,
    "trimmed_mean": TrimmedMean,
    "krum": Krum,
    "multikrum": Krum,
    "normclip": NormClip,
    "fltrust": FLTrust,
}


def build_aggregator(cfg: dict) -> Aggregator:
    """cfg is the `aggregation` config block; robust-aggregator parameters live under `params`."""
    name = cfg["aggregator"]
    p = dict(cfg.get("params") or {})
    if name not in AGGREGATORS:
        raise KeyError(f"unknown aggregator {name!r}; known: {sorted(AGGREGATORS)}")
    if name in ("fedavg", "fedprox"):
        return FedAvg(fixed_point_bits=cfg.get("fixed_point_bits", 24))
    if name == "trimmed_mean":
        return TrimmedMean(beta=float(p.get("beta", 0.1)))
    if name == "krum":
        return Krum(f=p.get("f"), multi=1, f_frac=float(p.get("f_frac", 0.3)))
    if name == "multikrum":
        return Krum(f=p.get("f"), multi=int(p.get("multi", 3)), f_frac=float(p.get("f_frac", 0.3)))
    if name == "normclip":
        return NormClip(bound=p.get("bound"))
    return AGGREGATORS[name]()
