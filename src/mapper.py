import numpy as np
from scipy.special import erfc


def qpsk_map(bits):
    bits = np.asarray(bits, dtype=int)
    if bits.size % 2 != 0:
        raise ValueError("Number of bits for QPSK must be divisible by 2.")
    b = bits.reshape(-1, 2)
    real_part = 1 - 2 * b[:, 0]
    imag_part = 1 - 2 * b[:, 1]
    return (real_part + 1j * imag_part) / np.sqrt(2)


def qpsk_demap(symbols):
    symbols = np.asarray(symbols)
    b0 = (np.real(symbols) < 0).astype(int)
    b1 = (np.imag(symbols) < 0).astype(int)
    return np.column_stack((b0, b1)).ravel()


def qpsk_ber_theory(eb_n0_db):
    eb_n0 = 10 ** (np.asarray(eb_n0_db, dtype=float) / 10)
    return 0.5 * erfc(np.sqrt(eb_n0))


def _gray_code_levels(k):
    n_levels = 2**k
    raw_levels = np.arange(-(n_levels - 1), n_levels, 2, dtype=float)
    gray_indices = [idx ^ (idx >> 1) for idx in range(n_levels)]
    return raw_levels[gray_indices]


def _bits_to_int(bits_2d):
    k = bits_2d.shape[1]
    weights = 2 ** np.arange(k - 1, -1, -1)
    return bits_2d @ weights


def _int_to_bits(ints, k):
    ints = np.asarray(ints, dtype=int)
    shifts = np.arange(k - 1, -1, -1)
    return ((ints[:, None] >> shifts[None, :]) & 1).astype(int)


def qam_map(bits, order=16):
    if order not in (4, 16, 64):
        raise ValueError("Supported QAM orders are currently 4, 16, or 64.")

    bits = np.asarray(bits, dtype=int)
    bps = int(np.log2(order))
    if bits.size % bps != 0:
        raise ValueError(f"Number of bits must be divisible by {bps} for {order}-QAM.")

    k = bps // 2
    b = bits.reshape(-1, bps)
    i_bits = b[:, :k]
    q_bits = b[:, k:]

    levels = _gray_code_levels(k)
    scale = np.sqrt(np.mean(levels**2))

    i_idx = _bits_to_int(i_bits)
    q_idx = _bits_to_int(q_bits)

    i_val = levels[i_idx] / scale
    q_val = levels[q_idx] / scale
    return i_val + 1j * q_val


def qam_demap(symbols, order=16):
    if order not in (4, 16, 64):
        raise ValueError("Supported QAM orders are currently 4, 16, or 64.")

    symbols = np.asarray(symbols, dtype=complex)
    bps = int(np.log2(order))
    k = bps // 2

    levels = _gray_code_levels(k)
    scale = np.sqrt(np.mean(levels**2))
    norm_levels = levels / scale

    i_idx = np.argmin(np.abs(np.real(symbols)[:, None] - norm_levels[None, :]), axis=1)
    q_idx = np.argmin(np.abs(np.imag(symbols)[:, None] - norm_levels[None, :]), axis=1)

    i_bits = _int_to_bits(i_idx, k)
    q_bits = _int_to_bits(q_idx, k)
    return np.hstack((i_bits, q_bits)).ravel()


def qam_ber_theory_awgn(order, eb_n0_db):
    if order not in (4, 16, 64):
        raise ValueError("Supported QAM orders are currently 4, 16, or 64.")

    k_bps = float(np.log2(order))
    eb_n0_lin = 10 ** (np.asarray(eb_n0_db, dtype=float) / 10)
    snr_lin = k_bps * eb_n0_lin

    if order == 4:
        return 0.5 * erfc(np.sqrt(eb_n0_lin))

    m = float(order)
    arg = np.sqrt((3.0 * k_bps / (m - 1.0)) * eb_n0_lin)
    return (2.0 / k_bps) * (1.0 - 1.0 / np.sqrt(m)) * erfc(arg / np.sqrt(2.0))


def awgn(x, snr_db):
    x = np.asarray(x, dtype=complex)
    snr_linear = 10 ** (snr_db / 10)
    sig_power = np.mean(np.abs(x) ** 2)
    noise_power = sig_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*x.shape) + 1j * np.random.randn(*x.shape)
    )
    return x + noise