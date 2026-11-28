import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mapper import qam_map, qam_demap
from src.ofdm import ofdm_mod, ofdm_demod, extract_data


def test_ofdm_roundtrip():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=48 * 10 * 4)
    syms = qam_map(bits, order=16)
    tx = ofdm_mod(syms)
    rx_grid = ofdm_demod(tx)
    rx_syms = extract_data(rx_grid).reshape(-1)
    rx_bits = qam_demap(rx_syms, order=16)
    assert np.array_equal(bits, rx_bits)