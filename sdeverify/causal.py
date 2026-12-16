"""Checks whether a trading signal peeks at the future.

We change the prices after some day and run the signal again. If anything before that day moved,
the signal was using data it couldn't have had.

This trick isn't new, it's just handy to have here. It only finds leaks that show up in the data
you give it, so a pass means "we didn't find a leak", not "there is no leak". Nobody can promise
the second one for every program (see arXiv:2607.04958).
"""
import numpy as np


def check_causal(signal, data, trials=20, seed=0, warmup=30):
    """signal takes the price table and returns one number per day. Day t may only use rows up to t."""
    rng = np.random.default_rng(seed)
    base = np.asarray(signal(data.copy()), dtype=float)
    for _ in range(trials):
        cut = int(rng.integers(warmup, len(data) - 1))
        alt = data.copy()
        alt[cut + 1:] *= np.exp(rng.normal(0, 0.2, alt[cut + 1:].shape))
        new = np.asarray(signal(alt), dtype=float)
        moved = np.flatnonzero(~np.isclose(base[:cut + 1], new[:cut + 1], rtol=1e-9, atol=1e-12, equal_nan=True))
        if len(moved):
            return False, f"signal[{moved[0]}] changed when only data after t={cut} changed"
    return True, "no leak found"
