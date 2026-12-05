
import numpy as np

from evaluation.metrics import calculate_ber


# ---------------------------------------------
# TEST 1: No bit errors
# ---------------------------------------------

original = np.array([[0, 0, 1, 1]])

detected = np.array([[0, 0, 1, 1]])

ber = calculate_ber(original, detected)

assert ber == 0.0

print("TEST 1: Zero errors")
print("BER:", ber)
print("PASS")


# ---------------------------------------------
# TEST 2: Known number of errors
# ---------------------------------------------

original = np.array([[0, 0, 1, 1, 0, 1]])

detected = np.array([[0, 1, 1, 0, 0, 1]])

ber = calculate_ber(original, detected)

# Two errors out of six bits
expected_ber = 2 / 6

assert np.isclose(ber, expected_ber)

print("\nTEST 2: Known errors")
print("BER:", ber)
print("Expected BER:", expected_ber)
print("PASS")


# ---------------------------------------------
# TEST 3: Dimension mismatch
# ---------------------------------------------

try:
    calculate_ber(
        np.array([[0, 1]]),
        np.array([[0, 1, 0]])
    )

    raise AssertionError("Expected ValueError was not raised.")

except ValueError:
    print("\nTEST 3: Dimension mismatch")
    print("PASS: Invalid dimensions correctly rejected.")


print("\nALL BER METRIC TESTS PASSED.")
