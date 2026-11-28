import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mapper import qam_map, qam_demap, qam_ber_theory_awgn
from src.ofdm import N_FFT, N_CP, USED_IDX, DATA_IDX, _bin, ofdm_mod, ofdm_demod, awgn_ofdm
from src.channel import rayleigh_multipath, apply_channel
from src.receiver import build_ce_preamble, ls_channel_estimate, equalize_zf, equalize_mmse
from src.sync import build_sc_preamble, add_cfo, add_timing_offset, schmidl_cox_sync, correct_cfo
from src.coding import encode_bits, decode_bits

DATA_IN_USED = np.array([i for i, k in enumerate(USED_IDX) if k in DATA_IDX])


def simulate_frame(
    bits,
    order,
    snr_db,
    multipath=True,
    n_cp=N_CP,
    equalizer="mmse",
    use_cfo=False,
    eps=0.0,
    fix_cfo=True,
    coded=False,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng()

    orig_len = len(bits)
    tx_bits = bits.copy()
    pad_code = 0
    if coded:
        tx_bits, pad_code = encode_bits(tx_bits, rep=3)

    bps = int(np.log2(order))
    sym_bits = 48 * bps
    pad_ofdm = (-len(tx_bits)) % sym_bits
    if pad_ofdm:
        tx_bits = np.pad(tx_bits, (0, pad_ofdm))

    data_syms = qam_map(tx_bits, order=order)
    data_signal = ofdm_mod(data_syms, n_cp=n_cp)
    ce_pre = build_ce_preamble(n_cp=n_cp)
    sym_len = N_FFT + n_cp

    if use_cfo:
        sc_pre = build_sc_preamble(n_cp=n_cp)
        tx = np.concatenate([sc_pre, ce_pre, data_signal])
    else:
        tx = np.concatenate([ce_pre, data_signal])

    if multipath:
        h = rayleigh_multipath(n_taps=4, decay=1.0, rng=rng)
        rx = apply_channel(tx, h)
    else:
        h = np.array([1.0 + 0j])
        rx = tx.copy()

    rx = awgn_ofdm(rx, snr_db, rng=rng)

    if use_cfo:
        delay = 25
        rx = add_cfo(rx, eps)
        rx = add_timing_offset(rx, delay=delay, rng=rng)
        _, eps_hat, _ = schmidl_cox_sync(rx, n_cp=n_cp)
        frame_start = delay
        rx_frame = rx[frame_start : frame_start + len(tx)]
        if len(rx_frame) < len(tx):
            rx_frame = np.pad(rx_frame, (0, len(tx) - len(rx_frame)))
        if fix_cfo:
            rx_frame = correct_cfo(rx_frame, eps_hat)
        rx_payload = rx_frame[sym_len : sym_len + len(ce_pre) + len(data_signal)]
    else:
        rx_payload = rx[: len(ce_pre) + len(data_signal)]

    Y_pre = ofdm_demod(rx_payload[:sym_len], n_cp=n_cp)[0]
    rx_data_samples = rx_payload[sym_len:]
    n_valid = (len(rx_data_samples) // sym_len) * sym_len
    rx_data_samples = rx_data_samples[:n_valid]
    if len(rx_data_samples) < len(data_signal):
        rx_data_samples = np.pad(rx_data_samples, (0, len(data_signal) - len(rx_data_samples)))
    Y_data = ofdm_demod(rx_data_samples, n_cp=n_cp)

    if equalizer == "perfect":
        H_used = np.fft.fft(h, N_FFT)[_bin(USED_IDX)]
        Y_eq = equalize_mmse(Y_data[:, _bin(USED_IDX)], H_used, snr_db, unbiased=True)
    elif equalizer == "zf":
        H_est = ls_channel_estimate(Y_pre)
        Y_eq = equalize_zf(Y_data[:, _bin(USED_IDX)], H_est)
    else:
        H_est = ls_channel_estimate(Y_pre)
        Y_eq = equalize_mmse(Y_data[:, _bin(USED_IDX)], H_est, snr_db, unbiased=True)

    rx_data_syms = Y_eq[:, DATA_IN_USED].reshape(-1)
    rx_bits = qam_demap(rx_data_syms, order=order)
    if pad_ofdm:
        rx_bits = rx_bits[:-pad_ofdm]
    if coded:
        rx_bits = decode_bits(rx_bits, pad_code, rep=3)
    return rx_bits[:orig_len], rx_data_syms


def generate_all_plots():
    rng = np.random.default_rng(2026)
    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    snrs = np.arange(0, 26, 3)

    # 1. AWGN vs Multipath (4, 16, 64-QAM)
    plt.figure(figsize=(8, 5))
    for order, c in [(4, "tab:blue"), (16, "tab:orange"), (64, "tab:green")]:
        bps = int(np.log2(order))
        eb_range = snrs - 10 * np.log10(bps)
        plt.semilogy(snrs, qam_ber_theory_awgn(order, eb_range), "--", color=c, label=f"{order}-QAM AWGN Theory")
        bers = []
        for s in snrs:
            errs, tot = 0, 0
            for _ in range(40):
                b = rng.integers(0, 2, size=48 * 10 * bps)
                rb, _ = simulate_frame(b, order, s, multipath=True, equalizer="mmse", rng=rng)
                errs += np.sum(b != rb)
                tot += len(b)
            bers.append(max(errs / tot, 1e-6))
        plt.semilogy(snrs, bers, "-o", color=c, label=f"{order}-QAM Multipath (MMSE)")
    plt.ylim(1e-5, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("M-QAM BER: AWGN vs Multipath Fading")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(res_dir / "1_awgn_vs_multipath.png", dpi=200)
    plt.close()

    # 2. Effect of CP Length
    plt.figure(figsize=(8, 5))
    for cp in [0, 2, 4, 8, 16]:
        bers = []
        for s in snrs:
            errs, tot = 0, 0
            for _ in range(40):
                b = rng.integers(0, 2, size=48 * 10 * 4)
                rb, _ = simulate_frame(b, 16, s, multipath=True, n_cp=cp, equalizer="mmse", rng=rng)
                errs += np.sum(b != rb)
                tot += len(b)
            bers.append(max(errs / tot, 1e-6))
        plt.semilogy(snrs, bers, "-o", label=f"CP = {cp}")
    plt.ylim(1e-5, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Effect of Cyclic Prefix Length (16-QAM, 4-Tap Multipath)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(res_dir / "2_cp_length_effect.png", dpi=200)
    plt.close()

    # 3. ZF vs MMSE vs Perfect CSI
    plt.figure(figsize=(8, 5))
    for eq, lbl in [("zf", "LS + ZF"), ("mmse", "LS + Unbiased MMSE"), ("perfect", "Perfect CSI + MMSE")]:
        bers = []
        for s in snrs:
            errs, tot = 0, 0
            for _ in range(50):
                b = rng.integers(0, 2, size=48 * 10 * 4)
                rb, _ = simulate_frame(b, 16, s, multipath=True, equalizer=eq, rng=rng)
                errs += np.sum(b != rb)
                tot += len(b)
            bers.append(max(errs / tot, 1e-6))
        plt.semilogy(snrs, bers, "-s", label=lbl)
    plt.ylim(1e-5, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Equalizer Comparison: ZF vs Unbiased MMSE vs Perfect CSI (16-QAM)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(res_dir / "3_zf_vs_mmse.png", dpi=200)
    plt.close()

    # 4. CFO With vs Without Correction + Coded vs Uncoded
    plt.figure(figsize=(8, 5))
    configs = [
        (False, False, False, "No CFO (Uncoded)"),
        (True, False, False, "CFO Uncorrected (eps=0.18)"),
        (True, True, False, "CFO Corrected (Schmidl-Cox)"),
        (True, True, True, "CFO Corrected + Channel Coding"),
    ]
    for u_cfo, f_cfo, cod, lbl in configs:
        bers = []
        for s in snrs:
            errs, tot = 0, 0
            for _ in range(40):
                b = rng.integers(0, 2, size=48 * 8 * 2)
                rb, _ = simulate_frame(b, 4, s, multipath=True, use_cfo=u_cfo, eps=0.18, fix_cfo=f_cfo, coded=cod, rng=rng)
                errs += np.sum(b != rb)
                tot += len(b)
            bers.append(max(errs / tot, 1e-6))
        plt.semilogy(snrs, bers, "-o", label=lbl)
    plt.ylim(1e-5, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("CFO Synchronization & Channel Coding Performance (QPSK)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(res_dir / "4_cfo_and_coding.png", dpi=200)
    plt.close()

    # 5. PAPR CCDF
    plt.figure(figsize=(8, 5))
    for n_sub in [16, 64, 256, 1024]:
        paprs = []
        for _ in range(3000):
            syms = qam_map(rng.integers(0, 2, size=n_sub * 4), order=16)
            x = np.fft.ifft(syms) * np.sqrt(n_sub)
            p_peak = np.max(np.abs(x) ** 2)
            p_avg = np.mean(np.abs(x) ** 2)
            paprs.append(10 * np.log10(p_peak / p_avg))
        paprs = np.sort(paprs)
        ccdf = 1.0 - np.arange(len(paprs)) / len(paprs)
        plt.semilogy(paprs, ccdf, label=f"N = {n_sub}")
    plt.ylim(1e-3, 1)
    plt.grid(True, which="both", linestyle=":")
    plt.xlabel("PAPR0 (dB)")
    plt.ylabel("CCDF: Pr(PAPR > PAPR0)")
    plt.title("OFDM PAPR CCDF Across Subcarrier Counts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(res_dir / "5_papr_ccdf.png", dpi=200)
    plt.close()

    # 6. Constellation Grid at 3 SNRs
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    b_const = rng.integers(0, 2, size=48 * 30 * 4)
    for ax, s in zip(axes, [5, 15, 25]):
        _, rx_s = simulate_frame(b_const, 16, s, multipath=True, equalizer="mmse", rng=rng)
        ax.scatter(np.real(rx_s), np.imag(rx_s), s=8, alpha=0.5)
        ax.set_title(f"16-QAM Equalized @ {s} dB")
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(res_dir / "6_constellation_grid.png", dpi=200)
    plt.close()
    print("All 6 experiment plots saved to results/!")


if __name__ == "__main__":
    generate_all_plots()