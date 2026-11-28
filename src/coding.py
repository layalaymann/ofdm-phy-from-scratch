import numpy as np


def encode_bits(bits, rep=3):
    bits = np.asarray(bits, dtype=int)
    coded = np.repeat(bits, rep)
    # Block interleaver
    cols = 16
    pad_len = (-len(coded)) % cols
    if pad_len:
        coded = np.pad(coded, (0, pad_len))
    interleaved = coded.reshape(-1, cols).T.reshape(-1)
    return interleaved, pad_len


def decode_bits(rx_bits, pad_len, rep=3):
    rx_bits = np.asarray(rx_bits, dtype=int)
    cols = 16
    rows = len(rx_bits) // cols
    deinterleaved = rx_bits.reshape(cols, rows).T.reshape(-1)
    if pad_len:
        deinterleaved = deinterleaved[:-pad_len]
    grouped = deinterleaved.reshape(-1, rep)
    return (np.sum(grouped, axis=1) >= (rep / 2.0)).astype(int)