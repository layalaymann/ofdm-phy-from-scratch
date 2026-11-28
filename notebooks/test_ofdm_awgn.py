import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mapper import qam_map, qam_demap, qam_ber_theory_awgn
from src.ofdm import ofdm_mod, ofdm_demod, extract_data, awgn_ofdm


def run_ofdm_awgn():
    rng = np.random.default_rng(42)
    eb_n0_range = np.arange(0, 17, 2)
    n_ofdm_syms = 2000

    plt.figure(figsize=(8, 5))
    for order, marker in [(4, "o"), (16, "s")]:
        bps = int(np.log2(order))
        bits = rng.integers(0, 2, size=n_ofdm_syms * 48 * bps)
        syms = qam_map(bits, order=order)
        tx = ofdm_mod(syms)

        ber_sim = []
        for eb in eb_n0_range:
            snr_db = eb + 10 * np.log10(bps)
            rx = awgn_ofdm(tx, snr_db, rng=rng)
            rx_syms = extract_data(ofdm_demod(rx)).reshape(-1)
            rx_bits = qam_demap(rx_syms, order=order)
            ber_sim.append(np.mean(bits != rx_bits))

        plt.semilogy(eb_n0_range, qam_ber_theory_awgn(order, eb_n0_range), "-", label=f"{order}-QAM Theory")
        plt.semilogy(eb_n0_range, ber_sim, f"--{marker}", label=f"{order}-QAM OFDM Sim")

    plt.ylim(1e-5, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER")
    plt.title("OFDM BER over AWGN Channel")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "ofdm_awgn_ber.png", dpi=200)
    plt.close()

    # Power Spectral Density (PSD)
    tx_psd = ofdm_mod(qam_map(rng.integers(0, 2, size=500 * 48 * 2), order=4))
    f, Pxx = welch(tx_psd, fs=20e6, nperseg=512, return_onesided=False)
    idx = np.argsort(f)
    plt.figure(figsize=(8, 4))
    plt.plot(f[idx] / 1e6, 10 * np.log10(Pxx[idx] + 1e-15))
    plt.grid(True, linestyle=":")
    plt.xlabel("Frequency (MHz)")
    plt.ylabel("PSD (dB/Hz)")
    plt.title("OFDM Power Spectral Density (Guard Bands & Empty DC)")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "ofdm_psd.png", dpi=200)
    plt.close()
    print("Step 1 completed! Saved ofdm_awgn_ber.png and ofdm_psd.png")


if __name__ == "__main__":
    run_ofdm_awgn()