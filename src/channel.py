import numpy as np


def rayleigh_multipath(n_taps=4, decay=1.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    p = np.exp(-decay * np.arange(n_taps))
    p /= p.sum()
    h = np.sqrt(p / 2.0) * (rng.standard_normal(n_taps) + 1j * rng.standard_normal(n_taps))
    return h


def apply_channel(x, h):
    return np.convolve(x, h)[: len(x)]