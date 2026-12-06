
import numpy as np

from transmitter import generate_bits, qpsk_modulator
from channel import generate_rayleigh_channel, generate_received_signal
from receivers.fixed_sic import fixed_order_zf_sic


# --------------------------------------------------
# Simulation configuration
# --------------------------------------------------

NUM_TX = 4
NUM_RX = 4
NUM_SYMBOLS = 1000

rng = np.random.default_rng(42)


# --------------------------------------------------
# Generate transmitted signal
# --------------------------------------------------

bits = generate_bits(NUM_TX, NUM_SYMBOLS, rng)

A = qpsk_modulator(bits)

# Generate channel
H = generate_rayleigh_channel(NUM_RX, NUM_TX, rng)

# Noiseless received signal: R = H A
V = np.zeros((NUM_RX, NUM_SYMBOLS), dtype=complex)

R = generate_received_signal(H, A, V)


# --------------------------------------------------
# TEST 1: Default detection order
# --------------------------------------------------

A_hat = fixed_order_zf_sic(H, R)

mse = np.mean(np.abs(A - A_hat) ** 2)

print("TEST 1: Default detection order")
print("Channel shape:", H.shape)
print("Received signal shape:", R.shape)
print("Estimated symbols shape:", A_hat.shape)
print("Detection order: [0, 1, 2, 3]")
print("Mean Squared Error:", mse)

assert np.allclose(A_hat, A, atol=1e-10)

print("PASS: Default detection order recovered all symbols.")


# --------------------------------------------------
# TEST 2: Alternative detection order
# --------------------------------------------------

custom_order = [2, 0, 3, 1]

A_hat_2 = fixed_order_zf_sic(
    H,
    R,
    detection_order=custom_order
)

mse_2 = np.mean(np.abs(A - A_hat_2) ** 2)

print("\nTEST 2: Alternative detection order")
print("Detection order:", custom_order)
print("Mean Squared Error:", mse_2)

assert np.allclose(A_hat_2, A, atol=1e-10)

print("PASS: Alternative detection order recovered all symbols.")


# --------------------------------------------------
# TEST 3: Invalid detection order
# --------------------------------------------------

print("\nTEST 3: Invalid detection order")

try:
    fixed_order_zf_sic(
        H,
        R,
        detection_order=[0, 1, 2, 2]
    )

    raise AssertionError("Invalid detection order was not rejected.")

except ValueError:
    print("PASS: Invalid detection order correctly rejected.")


# --------------------------------------------------
# Final result
# --------------------------------------------------

print("\nALL FIXED SIC TESTS PASSED.")
