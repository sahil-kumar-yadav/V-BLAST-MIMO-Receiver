
import numpy as np


def generate_rayleigh_channel(num_rx, num_tx, rng=None):
    """
    Generate an independent Rayleigh flat-fading MIMO channel.

    Model:
        H_ij ~ CN(0, 1)

    Parameters
    ----------
    num_rx : int
        Number of receive antennas.

    num_tx : int
        Number of transmit antennas.

    rng : numpy.random.Generator, optional
        Random generator for reproducibility.

    Returns
    -------
    H : ndarray
        Complex channel matrix of shape (num_rx, num_tx).
    """

    if num_rx <= 0 or num_tx <= 0:
        raise ValueError("Number of antennas must be positive.")

    if rng is None:
        rng = np.random.default_rng()

    real_part = rng.standard_normal((num_rx, num_tx))
    imag_part = rng.standard_normal((num_rx, num_tx))

    H = (real_part + 1j * imag_part) / np.sqrt(2)

    return H


def generate_awgn(num_rx, num_symbols, noise_variance, rng=None):
    """
    Generate complex additive white Gaussian noise.

    Model:
        V_ij ~ CN(0, N0)

    Parameters
    ----------
    num_rx : int
        Number of receive antennas.

    num_symbols : int
        Number of symbol intervals.

    noise_variance : float
        Complex noise variance N0.

    rng : numpy.random.Generator, optional
        Random generator for reproducibility.

    Returns
    -------
    V : ndarray
        Complex noise matrix of shape (num_rx, num_symbols).
    """

    if num_rx <= 0 or num_symbols <= 0:
        raise ValueError("Dimensions must be positive.")

    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("Noise variance must be finite and non-negative.")

    if rng is None:
        rng = np.random.default_rng()

    real_noise = rng.standard_normal((num_rx, num_symbols))
    imag_noise = rng.standard_normal((num_rx, num_symbols))

    V = np.sqrt(noise_variance / 2) * (
        real_noise + 1j * imag_noise
    )

    return V


def generate_received_signal(H, A, V):
    """
    Calculate the received MIMO signal.

    System model:
        R = H @ A + V

    Parameters
    ----------
    H : ndarray
        Channel matrix (num_rx, num_tx).

    A : ndarray
        Transmitted symbols (num_tx, num_symbols).

    V : ndarray
        Noise matrix (num_rx, num_symbols).

    Returns
    -------
    R : ndarray
        Received signal matrix (num_rx, num_symbols).
    """

    if H.ndim != 2 or A.ndim != 2 or V.ndim != 2:
        raise ValueError("H, A and V must be two-dimensional matrices.")

    if H.shape[1] != A.shape[0]:
        raise ValueError("Incompatible dimensions of H and A.")

    expected_noise_shape = (H.shape[0], A.shape[1])

    if V.shape != expected_noise_shape:
        raise ValueError("Incorrect noise matrix dimensions.")

    R = H @ A + V

    return R
