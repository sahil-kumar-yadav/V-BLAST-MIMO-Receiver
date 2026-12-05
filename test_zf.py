
import numpy as np

from transmitter import generate_bits, qpsk_modulator
from channel import generate_rayleigh_channel
from receivers.zf import zf_detect


# ---------------------------------------------
# 1. System configuration
# ---------------------------------------------

num_tx = 4
num_rx = 4
num_symbols = 1000

rng = np.random.default_rng(42)


# ---------------------------------------------
# 2. Generate transmitted QPSK symbols
# ---------------------------------------------

bits = generate_bits(num_tx, num_symbols, rng)
A = qpsk_modulator(bits)


# ---------------------------------------------
# 3. Generate channel
# ---------------------------------------------

H = generate_rayleigh_channel(num_rx, num_tx, rng)


# ---------------------------------------------
# 4. Generate received signal without noise
# ---------------------------------------------

V = np.zeros((num_rx, num_symbols), dtype=complex)

R = H @ A + V


# ---------------------------------------------
# 5. Perform ZF detection
# ---------------------------------------------

A_hat = zf_detect(H, R)


# ---------------------------------------------
# 6. Verify dimensions
# ---------------------------------------------

print("Channel shape:", H.shape)
print("Received signal shape:", R.shape)
print("Estimated symbols shape:", A_hat.shape)

assert A_hat.shape == A.shape


# ---------------------------------------------
# 7. Calculate detection error
# ---------------------------------------------

error = A - A_hat

mse = np.mean(np.abs(error) ** 2)

print("\nMean Squared Error:", mse)


# ---------------------------------------------
# 8. Verify noiseless detection
# ---------------------------------------------

assert np.allclose(A_hat, A, atol=1e-10)

print("\nPASS: ZF correctly recovered all transmitted symbols.")
