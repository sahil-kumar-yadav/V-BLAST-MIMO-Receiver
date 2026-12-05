
import numpy as np


def zf_detect(H, R):
    """
    Perform Zero-Forcing (ZF) detection.

    Mathematical model:
        A_hat = pinv(H) @ R

    Parameters
    ----------
    H : ndarray
        Channel matrix of shape (num_rx, num_tx).

    R : ndarray
        Received signal matrix of shape (num_rx, num_symbols).

    Returns
    -------
    A_hat : ndarray
        Estimated transmitted symbols before QPSK slicing.
        Shape: (num_tx, num_symbols).
    """

    H = np.asarray(H)
    R = np.asarray(R)

    if H.ndim != 2 or R.ndim != 2:
        raise ValueError("H and R must be two-dimensional matrices.")

    if H.shape[0] != R.shape[0]:
        raise ValueError(
            "Number of receive antennas must match between H and R."
        )

    if H.shape[1] == 0 or H.shape[0] == 0:
        raise ValueError("Channel matrix must not be empty.")

    if R.shape[1] == 0:
        raise ValueError("Received signal matrix must not be empty.")

    # Calculate the Moore-Penrose pseudo-inverse
    H_pinv = np.linalg.pinv(H)

    # Estimate the transmitted symbols
    A_hat = H_pinv @ R

    return A_hat
