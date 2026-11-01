"""Client-level privacy loss of DP-FedAvg, from the Opacus RDP accountant (a library primitive).

Each round samples a cohort of q*N clients and releases one Gaussian-noised sum of updates
clipped to C, with noise multiplier sigma: the subsampled Gaussian mechanism at the client level.
The accountant assumes Poisson sampling; we sample a fixed-size cohort without replacement,
the usual approximation, which the report states.
"""

from __future__ import annotations


def epsilon(sigma: float, sample_rate: float, steps: int, delta: float) -> float:
    if sigma <= 0 or steps <= 0:
        return float("inf") if steps > 0 else 0.0
    from opacus.accountants import RDPAccountant

    acc = RDPAccountant()
    acc.history = [(float(sigma), float(sample_rate), int(steps))]
    return float(acc.get_epsilon(delta=float(delta)))
