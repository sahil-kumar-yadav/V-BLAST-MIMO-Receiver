
import numpy as np

from transmitter import generate_bits, qpsk_modulator

from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)

from receivers.zf import zf_detect
from receivers.fixed_sic import fixed_order_zf_sic
from receivers.demodulator import qpsk_demodulator


# --------------------------------------------------
# 1. Simulation configuration
# --------------------------------------------------

num_tx = 4
num_rx = 4

num_symbols = 1000
num_blocks = 100

snr_db = 10

Es = 1.0
snr_linear = 10 ** (snr_db / 10)
N0 = Es / snr_linear

# Fixed detection order for SIC
detection_order = [0, 1, 2, 3]

# Reproducible random-number generator
rng = np.random.default_rng(42)


# --------------------------------------------------
# 2. Initialize error counters
# --------------------------------------------------

zf_errors = 0
sic_errors = 0

total_bits = 0


# --------------------------------------------------
# 3. Run simulation
# --------------------------------------------------

for block in range(num_blocks):

    # Generate information bits
    bits = generate_bits(
        num_tx,
        num_symbols,
        rng
    )

    # QPSK modulation
    A = qpsk_modulator(bits)

    # Generate one channel realization
    H = generate_rayleigh_channel(
        num_rx,
        num_tx,
        rng
    )

    # Generate one noise realization
    V = generate_awgn(
        num_rx,
        num_symbols,
        N0,
        rng
    )

    # Received signal
    R = generate_received_signal(H, A, V)

    # --------------------------------------------------
    # Receiver 1: Zero-Forcing
    # --------------------------------------------------

    A_hat_zf = zf_detect(H, R)

    bits_hat_zf = qpsk_demodulator(A_hat_zf)

    block_zf_errors = np.count_nonzero(
        bits != bits_hat_zf
    )

    zf_errors += block_zf_errors

    # --------------------------------------------------
    # Receiver 2: Fixed-Order ZF-SIC
    # --------------------------------------------------

    A_hat_sic = fixed_order_zf_sic(
        H,
        R,
        detection_order=detection_order
    )

    bits_hat_sic = qpsk_demodulator(A_hat_sic)

    block_sic_errors = np.count_nonzero(
        bits != bits_hat_sic
    )

    sic_errors += block_sic_errors

    # Total transmitted bits
    total_bits += bits.size


# --------------------------------------------------
# 4. Calculate BER
# --------------------------------------------------

zf_ber = zf_errors / total_bits
sic_ber = sic_errors / total_bits


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("ZF vs FIXED-ORDER ZF-SIC PERFORMANCE")
print("-------------------------------------")

print("Transmit antennas:", num_tx)
print("Receive antennas:", num_rx)

print("Modulation: QPSK")
print("SNR (dB):", snr_db)
print("Noise variance:", N0)

print("Number of blocks:", num_blocks)
print("Symbols per antenna per block:", num_symbols)

print("Detection order:", detection_order)

print("\nTotal transmitted bits:", total_bits)

print("\nZF RECEIVER")
print("Total bit errors:", zf_errors)
print("ZF BER:", zf_ber)

print("\nFIXED-ORDER ZF-SIC RECEIVER")
print("Total bit errors:", sic_errors)
print("Fixed-order SIC BER:", sic_ber)

print("\nPERFORMANCE COMPARISON")

if sic_ber < zf_ber:
    print("Fixed-order SIC performs better than ZF.")

elif sic_ber > zf_ber:
    print("ZF performs better than fixed-order SIC.")

else:
    print("Both receivers have equal BER.")

print("\nSIMULATION COMPLETED.")
