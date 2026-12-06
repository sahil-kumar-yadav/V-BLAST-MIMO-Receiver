
import numpy as np

from transmitter import qpsk_modulator
from receivers.demodulator import qpsk_demodulator


# --------------------------------------------------
# 1. Construct a deterministic 4x4 channel
# --------------------------------------------------

H = np.array([
    [1, 1,   0, 0],
    [0, 0.1, 0, 0],
    [0, 0,   0, 1],
    [0, 0,   1, 0]
], dtype=complex)


# --------------------------------------------------
# 2. Generate known QPSK symbols
# --------------------------------------------------

# Antenna 0: 10 -> (-1 + j)/sqrt(2)
# Antennas 1, 2, 3: 00 -> (1 + j)/sqrt(2)

transmitted_bits = np.array([
    [1, 0],
    [0, 0],
    [0, 0],
    [0, 0]
])

A = qpsk_modulator(transmitted_bits)

# Noiseless received signal
R = H @ A


# --------------------------------------------------
# 3. Correct cancellation of antenna 0
# --------------------------------------------------

correct_decision = A[[0], :]

residual_correct = (
    R - H[:, [0]] @ correct_decision
)


# --------------------------------------------------
# 4. Deliberately introduce an incorrect decision
# --------------------------------------------------

# Actual symbol: 10
# Incorrect detected symbol: 00

wrong_bits = np.array([[0, 0]])
wrong_decision = qpsk_modulator(wrong_bits)

residual_wrong = (
    R - H[:, [0]] @ wrong_decision
)


# --------------------------------------------------
# 5. Detect the remaining antennas
# --------------------------------------------------

remaining_antennas = [1, 2, 3]

H_remaining = H[:, remaining_antennas]

# Case A: Correct cancellation
estimated_correct = (
    np.linalg.pinv(H_remaining) @ residual_correct
)

# Case B: Incorrect cancellation
estimated_wrong = (
    np.linalg.pinv(H_remaining) @ residual_wrong
)


# --------------------------------------------------
# 6. Make QPSK hard decisions
# --------------------------------------------------

bits_correct = qpsk_demodulator(estimated_correct)
bits_wrong = qpsk_demodulator(estimated_wrong)

# Original bits belonging to antennas 1, 2, 3
actual_remaining_bits = transmitted_bits[remaining_antennas, :]

errors_correct = np.count_nonzero(
    bits_correct != actual_remaining_bits
)

errors_wrong = np.count_nonzero(
    bits_wrong != actual_remaining_bits
)


# --------------------------------------------------
# 7. Verify the residual interference equation
# --------------------------------------------------

expected_residual_difference = (
    H[:, [0]] @ (A[[0], :] - wrong_decision)
)

measured_residual_difference = (
    residual_wrong - residual_correct
)

assert np.allclose(
    measured_residual_difference,
    expected_residual_difference
)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("SIC ERROR PROPAGATION EXPERIMENT")
print("--------------------------------")

print("\nChannel matrix H:")
print(H)

print("\nTransmitted symbols:")
print(A.ravel())

print("\nActual symbol of antenna 0:")
print(A[0, 0])

print("Incorrect decision for antenna 0:")
print(wrong_decision[0, 0])

print("\nCorrect cancellation:")
print("Estimated remaining symbols:")
print(estimated_correct.ravel())
print("Bit errors in remaining streams:", errors_correct)

print("\nIncorrect cancellation:")
print("Estimated remaining symbols:")
print(estimated_wrong.ravel())
print("Bit errors in remaining streams:", errors_wrong)

print("\nResidual interference:")
print(measured_residual_difference.ravel())

print(
    "\nResidual interference norm:",
    np.linalg.norm(measured_residual_difference)
)

assert errors_correct == 0
assert errors_wrong > 0

print("\nPASS: Incorrect cancellation caused downstream detection errors.")
