
import numpy as np

from transmitter import generate_bits, qpsk_modulator

from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)

from receivers.zf import zf_detect
from receivers.fixed_sic import fixed_order_zf_sic
from receivers.ordered_vblast import ordered_zf_sic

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

fixed_detection_order = [0, 1, 2, 3]

rng = np.random.default_rng(42)


# --------------------------------------------------
# 2. Initialize error counters
# --------------------------------------------------

zf_errors = 0
fixed_sic_errors = 0
ordered_sic_errors = 0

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

    # Generate channel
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

    # --------------------------------------------------
    # Receiver 1: Conventional ZF
    # --------------------------------------------------

    A_hat_zf = zf_detect(H, R)

    bits_hat_zf = qpsk_demodulator(A_hat_zf)

    zf_errors += np.count_nonzero(
        bits != bits_hat_zf
    )

    # --------------------------------------------------
    # Receiver 2: Fixed-order ZF-SIC
    # --------------------------------------------------

    A_hat_fixed = fixed_order_zf_sic(
        H,
        R,
        detection_order=fixed_detection_order
    )

    bits_hat_fixed = qpsk_demodulator(A_hat_fixed)

    fixed_sic_errors += np.count_nonzero(
        bits != bits_hat_fixed
    )

    # --------------------------------------------------
    # Receiver 3: Ordered ZF-SIC (V-BLAST)
    # --------------------------------------------------

    A_hat_ordered, detection_order = ordered_zf_sic(
        H,
        R
    )

    bits_hat_ordered = qpsk_demodulator(A_hat_ordered)

    ordered_sic_errors += np.count_nonzero(
        bits != bits_hat_ordered
    )

    # Total transmitted bits
    total_bits += bits.size


# --------------------------------------------------
# 4. Calculate BER
# --------------------------------------------------

zf_ber = zf_errors / total_bits

fixed_sic_ber = fixed_sic_errors / total_bits

ordered_sic_ber = ordered_sic_errors / total_bits


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("THREE-RECEIVER BER PERFORMANCE COMPARISON")
print("-----------------------------------------")

print("Transmit antennas:", num_tx)
print("Receive antennas:", num_rx)
print("Modulation: QPSK")

print("SNR (dB):", snr_db)
print("Noise variance:", N0)

print("Number of blocks:", num_blocks)
print("Symbols per antenna per block:", num_symbols)

print("Total transmitted bits:", total_bits)


print("\n1. CONVENTIONAL ZF")
print("Bit errors:", zf_errors)
print("BER:", zf_ber)


print("\n2. FIXED-ORDER ZF-SIC")
print("Detection order:", fixed_detection_order)
print("Bit errors:", fixed_sic_errors)
print("BER:", fixed_sic_ber)


print("\n3. ORDERED ZF-SIC (V-BLAST)")
print("Bit errors:", ordered_sic_errors)
print("BER:", ordered_sic_ber)


# --------------------------------------------------
# 6. Relative BER reduction
# --------------------------------------------------

print("\nRELATIVE BER REDUCTION")

if zf_ber > 0:
    reduction_fixed = (
        (zf_ber - fixed_sic_ber) / zf_ber
    ) * 100

    reduction_ordered = (
        (zf_ber - ordered_sic_ber) / zf_ber
    ) * 100

    print(
        "Fixed SIC vs ZF:",
        f"{reduction_fixed:.2f}%"
    )

    print(
        "Ordered SIC vs ZF:",
        f"{reduction_ordered:.2f}%"
    )


if fixed_sic_ber > 0:
    reduction_ordered_vs_fixed = (
        (fixed_sic_ber - ordered_sic_ber)
        / fixed_sic_ber
    ) * 100

    print(
        "Ordered SIC vs Fixed SIC:",
        f"{reduction_ordered_vs_fixed:.2f}%"
    )


# --------------------------------------------------
# 7. Identify the best measured receiver
# --------------------------------------------------

results = {
    "Conventional ZF": zf_ber,
    "Fixed-order ZF-SIC": fixed_sic_ber,
    "Ordered ZF-SIC (V-BLAST)": ordered_sic_ber
}

best_receiver = min(results, key=results.get)

print("\nBEST MEASURED RECEIVER")
print(best_receiver)
print("BER:", results[best_receiver])

print("\nTHREE-RECEIVER SIMULATION COMPLETED.")
