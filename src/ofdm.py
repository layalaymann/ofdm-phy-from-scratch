import numpy as np

N_FFT = 64
N_CP = 16
PILOT_IDX = np.array([-21, -7, 7, 21])
USED_IDX = np.r_[-26:0, 1:27]
DATA_IDX = np.array([k for k in USED_IDX if k not in PILOT_IDX])
PILOT_VAL = np.array([1, 1, 1, -1], dtype=complex)


def _bin(k):
    return np.mod(k, N_FFT)


def ofdm_mod(data_syms, n_cp=N_CP):
    d = np.asarray(data_syms, dtype=complex).reshape(-1, len(DATA_IDX))
    X = np.zeros((d.shape[0], N_FFT), dtype=complex)
    X[:, _bin(DATA_IDX)] = d
    X[:, _bin(PILOT_IDX)] = PILOT_VAL
    x = np.fft.ifft(X, axis=1) * np.sqrt(N_FFT)
    if n_cp > 0:
        x = np.hstack([x[:, -n_cp:], x])
    return x.reshape(-1)


def ofdm_demod(rx, n_cp=N_CP):
    r = np.asarray(rx, dtype=complex).reshape(-1, N_FFT + n_cp)[:, n_cp:]
    return np.fft.fft(r, axis=1) / np.sqrt(N_FFT)


def extract_data(Y):
    return Y[:, _bin(DATA_IDX)]


def extract_pilots(Y):
    return Y[:, _bin(PILOT_IDX)]


def extract_used(Y):
    return Y[:, _bin(USED_IDX)]


def awgn_ofdm(x, snr_db, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    sigma2 = 10.0 ** (-snr_db / 10.0)
    n = np.sqrt(sigma2 / 2.0) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + n