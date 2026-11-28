import numpy as np
from src.ofdm import N_FFT, N_CP


def build_sc_preamble(n_cp=N_CP, seed=123):
    rng = np.random.default_rng(seed)
    X = np.zeros(N_FFT, dtype=complex)
    even_bins = np.arange(2, N_FFT, 2)
    X[even_bins] = rng.choice([-1.0, 1.0], size=len(even_bins)) * np.sqrt(2.0)
    x = np.fft.ifft(X) * np.sqrt(N_FFT)
    if n_cp > 0:
        x = np.concatenate([x[-n_cp:], x])
    return x


def add_cfo(x, eps):
    n = np.arange(len(x))
    return x * np.exp(1j * 2.0 * np.pi * eps * n / N_FFT)


def add_timing_offset(x, delay, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    pad = 0.01 * (rng.standard_normal(delay) + 1j * rng.standard_normal(delay))
    return np.concatenate([pad, x])


def schmidl_cox_sync(rx, n_cp=N_CP):
    L = N_FFT // 2
    max_d = len(rx) - 2 * L
    P = np.zeros(max_d, dtype=complex)
    R = np.zeros(max_d, dtype=float)

    for d in range(max_d):
        r1 = rx[d : d + L]
        r2 = rx[d + L : d + 2 * L]
        P[d] = np.vdot(r1, r2)
        R[d] = np.sum(np.abs(r2) ** 2) + 1e-12

    M = (np.abs(P) ** 2) / (R ** 2)
    peak = np.max(M)
    above = np.where(M >= 0.9 * peak)[0]
    d_start = above[0] if len(above) > 0 else int(np.argmax(M))
    # d_start points roughly to start of SC symbol (after CP), frame starts at d_start - n_cp
    frame_start = max(0, d_start - n_cp)
    eps_hat = np.angle(P[d_start]) / np.pi
    return frame_start, eps_hat, M


def correct_cfo(x, eps_hat):
    n = np.arange(len(x))
    return x * np.exp(-1j * 2.0 * np.pi * eps_hat * n / N_FFT)