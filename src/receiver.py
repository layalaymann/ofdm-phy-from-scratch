import numpy as np
from src.ofdm import N_FFT, N_CP, USED_IDX, _bin

PREAMBLE_BITS = np.array(
    [1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1,
     1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1]
)
PREAMBLE_SYMS = (1 - 2 * PREAMBLE_BITS).astype(complex)


def build_ce_preamble(n_cp=N_CP):
    X = np.zeros(N_FFT, dtype=complex)
    X[_bin(USED_IDX)] = PREAMBLE_SYMS
    x = np.fft.ifft(X) * np.sqrt(N_FFT)
    if n_cp > 0:
        x = np.concatenate([x[-n_cp:], x])
    return x


def ls_channel_estimate(Y_pre):
    return Y_pre[_bin(USED_IDX)] / PREAMBLE_SYMS


def equalize_zf(Y_used, H_used):
    return Y_used / H_used


def equalize_mmse(Y_used, H_used, snr_db, unbiased=True):
    snr = 10.0 ** (snr_db / 10.0)
    H_abs2 = np.abs(H_used) ** 2
    W = np.conj(H_used) / (H_abs2 + 1.0 / snr)
    eq = W * Y_used
    if unbiased:
        gain = H_abs2 / (H_abs2 + 1.0 / snr)
        eq = eq / gain
    return eq