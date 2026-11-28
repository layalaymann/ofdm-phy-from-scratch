import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.mapper import qam_map, qam_demap, qam_ber_theory_awgn, awgn


def run_qam_comparison(
    orders=(4, 16, 64),
    eb_n0_db_range=np.arange(0, 21, 2),
    n_symbols=100_000,
    seed=42,
):
    rng = np.random.default_rng(seed)
    results_sim = {}
    results_theory = {}

    for order in orders:
        bps = int(np.log2(order))
        n_bits = n_symbols * bps
        tx_bits = rng.integers(0, 2, size=n_bits)
        tx_symbols = qam_map(tx_bits, order=order)

        ber_sim_list = []
        for eb_n0_db in eb_n0_db_range:
            snr_db = eb_n0_db + 10.0 * np.log10(bps)
            rx_symbols = awgn(tx_symbols, snr_db)
            rx_bits = qam_demap(rx_symbols, order=order)
            ber = np.mean(tx_bits != rx_bits)
            ber_sim_list.append(ber)

        results_sim[order] = np.asarray(ber_sim_list, dtype=float)
        results_theory[order] = qam_ber_theory_awgn(order, eb_n0_db_range)

        print(f"=== {order}-QAM ({bps} bits/symbol) ===")
        for eb, sim_b, th_b in zip(eb_n0_db_range, results_sim[order], results_theory[order]):
            print(f"Eb/N0 = {eb:2d} dB | Sim BER = {sim_b:.6e} | Theory BER = {th_b:.6e}")
        print()

    plt.figure(figsize=(9, 6))
    markers = {4: "o", 16: "s", 64: "^"}
    colors = {4: "tab:blue", 16: "tab:orange", 64: "tab:green"}

    for order in orders:
        plt.semilogy(
            eb_n0_db_range,
            results_theory[order],
            linestyle="-",
            color=colors[order],
            linewidth=2,
            label=f"{order}-QAM Theory",
        )
        plt.semilogy(
            eb_n0_db_range,
            results_sim[order],
            linestyle="--",
            marker=markers[order],
            markersize=6,
            color=colors[order],
            label=f"{order}-QAM Sim",
        )

    plt.ylim(1e-6, 1.0)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("Gray-Coded M-QAM BER Performance over AWGN Channel")
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "qam_ber_comparison.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved comparison figure to: {out_path}")
    plt.show()


if __name__ == "__main__":
    run_qam_comparison()