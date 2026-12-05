
import numpy as np

from transmitter import generate_bits, qpsk_modulator

from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)

from receivers.zf import zf_detect
from receivers.demodulator import qpsk_demodulator
from evaluation.metrics import calculate_ber


# ---------------------------------------------
# 1. Simulation configuration
# ---------------------------------------------

num_tx = 4
num_rx = 4

num_symbols = 1000
num_blocks = 100

snr_db = 10

Es = 1.0
snr_linear = 10 ** (snr_db / 10)
N0 = Es / snr_linear

rng = np.random.default_rng(42)


# ---------------------------------------------
# 2. Initialize error counters
# ---------------------------------------------

total_errors = 0
total_bits = 0


# ---------------------------------------------
# 3. Run simulation
# ---------------------------------------------

for block in range(num_blocks):

    # Generate information bits
    bits = generate_bits(
        num_tx,
        num_symbols,
        rng
    )

    # QPSK modulation
    A = qpsk_modulator(bits)

    # Generate independent channel realization
    H = generate_rayleigh_channel(
        num_rx,
        num_tx,
        rng
    )

    # Generate AWGN
    V = generate_awgn(
        num_rx,
        num_symbols,
        N0,
        rng
    )

    # Received signal
    R = generate_received_signal(H, A, V)

    # ZF detection
    A_hat = zf_detect(H, R)

    # QPSK hard-decision demodulation
    detected_bits = qpsk_demodulator(A_hat)

    # Count bit errors
    block_errors = np.count_nonzero(
        bits != detected_bits
    )

    total_errors += block_errors
    total_bits += bits.size


# ---------------------------------------------
# 4. Calculate final BER
# ---------------------------------------------

ber = total_errors / total_bits


# ---------------------------------------------
# 5. Display results
# ---------------------------------------------

print("ZF RECEIVER PERFORMANCE")
print("------------------------")

print("Transmit antennas:", num_tx)
print("Receive antennas:", num_rx)
print("SNR (dB):", snr_db)
print("Noise variance:", N0)

print("Number of blocks:", num_blocks)
print("Symbols per antenna per block:", num_symbols)

print("Total transmitted bits:", total_bits)
print("Total bit errors:", total_errors)

print("\nZF BER:", ber)

print("\nNOISY ZF SIMULATION COMPLETED.")
