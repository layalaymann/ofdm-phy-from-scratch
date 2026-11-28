# OFDM Physical-Layer Transceiver from Scratch

A complete, modular Python implementation of an IEEE 802.11-style **OFDM physical-layer transceiver** built from first principles using NumPy and SciPy.

## System Architecture

```text
Bits -> [Channel Coding & Interleaver] -> [Gray QAM Mapper] -> [Pilot Insertion & IFFT + CP]
                                                                           |
                                                            [Multipath Rayleigh + AWGN + CFO]
                                                                           |
Bits <- [Majority/Viterbi Decoder]    <- [QAM Demapper]    <- [ZF/MMSE Eq] <- [Schmidl-Cox Sync & FFT]