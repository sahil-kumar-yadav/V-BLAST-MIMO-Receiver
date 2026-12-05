
import numpy as np

from transmitter import qpsk_modulator
from receivers.demodulator import qpsk_demodulator


# ---------------------------------------------
# TEST 1: Verify all four QPSK combinations
# ---------------------------------------------

bits = np.array([
    [0, 0, 0, 1, 1, 0, 1, 1]
])

symbols = qpsk_modulator(bits)

estimated_bits = qpsk_demodulator(symbols)

print("TEST 1: QPSK Demodulation")
print("-------------------------")

print("Original bits: ", bits)
print("Estimated bits:", estimated_bits)

assert np.array_equal(bits, estimated_bits)

print("PASS: All four QPSK combinations recovered.")


# ---------------------------------------------
# TEST 2: Verify noisy symbol decisions
# ---------------------------------------------

noisy_symbols = np.array([[
    0.7 + 0.6j,
    0.8 - 0.5j,
    -0.6 + 0.9j,
    -0.8 - 0.7j
]])

expected_bits = np.array([
    [0, 0, 0, 1, 1, 0, 1, 1]
])

detected_bits = qpsk_demodulator(noisy_symbols)

print("\nTEST 2: Hard Decisions")
print("----------------------")

print("Estimated bits:", detected_bits)

assert np.array_equal(detected_bits, expected_bits)

print("PASS: Correct hard decisions for all four quadrants.")


# ---------------------------------------------
# TEST 3: Verify matrix dimensions
# ---------------------------------------------

rng = np.random.default_rng(42)

random_bits = rng.integers(
    0, 2, size=(4, 2000)
)

random_symbols = qpsk_modulator(random_bits)

recovered_bits = qpsk_demodulator(random_symbols)

print("\nTEST 3: Matrix Dimensions")
print("-------------------------")

print("Input symbol shape:", random_symbols.shape)
print("Output bit shape:", recovered_bits.shape)

assert random_symbols.shape == (4, 1000)
assert recovered_bits.shape == (4, 2000)

assert np.array_equal(random_bits, recovered_bits)

print("PASS: Dimensions and bit recovery are correct.")


print("\nALL DEMODULATOR TESTS PASSED.")
