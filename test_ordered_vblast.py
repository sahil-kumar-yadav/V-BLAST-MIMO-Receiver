
import numpy as np

from transmitter import generate_bits, qpsk_modulator
from channel import (
    generate_rayleigh_channel,
    generate_received_signal
)

from receivers.ordered_vblast import (
    get_vblast_order,
    ordered_zf_sic
)


# --------------------------------------------------
# Simulation configuration
# --------------------------------------------------

NUM_TX = 4
NUM_RX = 4
NUM_SYMBOLS = 1000

rng = np.random.default_rng(42)


# --------------------------------------------------
# Generate transmitted signal and channel
# --------------------------------------------------

bits = generate_bits(NUM_TX, NUM_SYMBOLS, rng)

A = qpsk_modulator(bits)

H = generate_rayleigh_channel(
    NUM_RX,
    NUM_TX,
    rng
)

# Noiseless received signal
V = np.zeros(
    (NUM_RX, NUM_SYMBOLS),
    dtype=complex
)

R = generate_received_signal(H, A, V)


# --------------------------------------------------
# TEST 1: Verify V-BLAST detection ordering
# --------------------------------------------------

print("TEST 1: V-BLAST detection ordering")

detection_order = get_vblast_order(H)

print("Calculated detection order:", detection_order)

# Check that every antenna appears exactly once
assert sorted(detection_order) == list(range(NUM_TX))

# Independently verify the greedy selection at every stage
remaining = list(range(NUM_TX))

for stage, selected_antenna in enumerate(detection_order):

    H_remaining = H[:, remaining]

    G = np.linalg.pinv(H_remaining)

    noise_enhancement = np.sum(
        np.abs(G) ** 2,
        axis=1
    )

    expected_position = int(np.argmin(noise_enhancement))

    expected_antenna = remaining[expected_position]

    print(
        f"Stage {stage + 1}: "
        f"Selected antenna = {selected_antenna}, "
        f"Minimum-noise-enhancement antenna = {expected_antenna}"
    )

    assert selected_antenna == expected_antenna

    remaining.remove(selected_antenna)

print("PASS: Greedy V-BLAST ordering verified.")


# --------------------------------------------------
# TEST 2: Noiseless ordered ZF-SIC detection
# --------------------------------------------------

print("\nTEST 2: Noiseless ordered ZF-SIC detection")

A_hat, receiver_order = ordered_zf_sic(H, R)

mse = np.mean(
    np.abs(A - A_hat) ** 2
)

print("Channel shape:", H.shape)
print("Received signal shape:", R.shape)
print("Estimated symbols shape:", A_hat.shape)

print("Detection order:", receiver_order)
print("Mean Squared Error:", mse)

assert receiver_order == detection_order

assert np.allclose(
    A_hat,
    A,
    atol=1e-10
)

print("PASS: Ordered ZF-SIC recovered all transmitted symbols.")


# --------------------------------------------------
# TEST 3: Invalid channel dimensions
# --------------------------------------------------

print("\nTEST 3: Invalid channel dimensions")

try:

    invalid_H = np.ones((3, 4), dtype=complex)

    get_vblast_order(invalid_H)

    raise AssertionError(
        "Underdetermined channel was not rejected."
    )

except ValueError:

    print("PASS: Invalid channel dimensions correctly rejected.")


# --------------------------------------------------
# Final result
# --------------------------------------------------

print("\nALL ORDERED V-BLAST TESTS PASSED.")
