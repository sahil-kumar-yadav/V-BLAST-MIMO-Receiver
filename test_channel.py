
import numpy as np

from transmitter import generate_bits, qpsk_modulator

from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)


# ------------------------------------------------
# 1. System configuration
# ------------------------------------------------

num_tx = 4
num_rx = 4
num_symbols = 100000

snr_db = 10

rng = np.random.default_rng(42)


# ------------------------------------------------
# 2. Generate transmitted QPSK symbols
# ------------------------------------------------

bits = generate_bits(
    num_tx,
    num_symbols,
    rng
)

A = qpsk_modulator(bits)


# ------------------------------------------------
# 3. Generate Rayleigh channel
# ------------------------------------------------

H = generate_rayleigh_channel(
    num_rx,
    num_tx,
    rng
)


# ------------------------------------------------
# 4. Calculate noise variance
# ------------------------------------------------

Es = 1.0

snr_linear = 10 ** (snr_db / 10)

N0 = Es / snr_linear


# ------------------------------------------------
# 5. Generate complex AWGN
# ------------------------------------------------

V = generate_awgn(
    num_rx,
    num_symbols,
    N0,
    rng
)


# ------------------------------------------------
# 6. Calculate received signal
# ------------------------------------------------

R = generate_received_signal(H, A, V)


# ------------------------------------------------
# 7. Display results
# ------------------------------------------------

print("TRANSMITTER")
print("Bits shape:", bits.shape)
print("Symbols shape:", A.shape)

print("\nCHANNEL")
print("Channel matrix shape:", H.shape)
print("Channel average power:", np.mean(np.abs(H)**2))

print("\nNOISE")
print("Noise matrix shape:", V.shape)
print("Noise variance:", N0)
print("Measured noise power:", np.mean(np.abs(V)**2))

print("\nRECEIVER INPUT")
print("Received signal shape:", R.shape)

print("\nTRANSMITTED SYMBOL ENERGY:",
      np.mean(np.abs(A)**2))


# ------------------------------------------------
# 8. Verification
# ------------------------------------------------

assert H.shape == (4, 4)
assert A.shape == (4, num_symbols)
assert V.shape == (4, num_symbols)
assert R.shape == (4, num_symbols)

assert np.isclose(np.mean(np.abs(A)**2), 1.0)

assert np.isclose(
    np.mean(np.abs(V)**2),
    N0,
    rtol=0.02
)

assert np.allclose(R, H @ A + V)

print("\nALL CHANNEL TESTS PASSED.")
