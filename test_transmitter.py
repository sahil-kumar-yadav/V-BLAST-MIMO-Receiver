
import numpy as np

from transmitter import generate_bits, qpsk_modulator


# ------------------------------------------------
# TEST 1: Verify all four QPSK combinations
# ------------------------------------------------

test_bits = np.array([
    [0, 0, 0, 1, 1, 0, 1, 1]
])

symbols = qpsk_modulator(test_bits)

print("Test 1: QPSK Mapping")
print("--------------------")

print("Input bits:", test_bits)
print("Output symbols:", symbols)

print("\nExpected mapping:")

expected = np.array([[
    (1 + 1j) / np.sqrt(2),
    (1 - 1j) / np.sqrt(2),
    (-1 + 1j) / np.sqrt(2),
    (-1 - 1j) / np.sqrt(2)
]])

print(expected)

assert np.allclose(symbols, expected)

print("\nPASS: All four QPSK mappings are correct.")


# ------------------------------------------------
# TEST 2: Verify symbol energy
# ------------------------------------------------

energy = np.abs(symbols) ** 2

print("\nTest 2: Symbol Energy")
print("--------------------")

print("Symbol energies:", energy)

assert np.allclose(energy, 1.0)

print("PASS: Every QPSK symbol has unit energy.")


# ------------------------------------------------
# TEST 3: Verify random bit generation
# ------------------------------------------------

rng = np.random.default_rng(42)

bits = generate_bits(
    num_streams=4,
    num_symbols=1000,
    rng=rng
)

symbols = qpsk_modulator(bits)

print("\nTest 3: Matrix Dimensions")
print("-------------------------")

print("Bits shape:", bits.shape)
print("Symbols shape:", symbols.shape)

assert bits.shape == (4, 2000)
assert symbols.shape == (4, 1000)

print("PASS: Matrix dimensions are correct.")


# ------------------------------------------------
# TEST 4: Verify average symbol energy
# ------------------------------------------------

average_energy = np.mean(np.abs(symbols) ** 2)

print("\nTest 4: Average Symbol Energy")
print("-----------------------------")

print("Average energy:", average_energy)

assert np.isclose(average_energy, 1.0)

print("PASS: Average symbol energy is 1.")
