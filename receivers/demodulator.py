
import numpy as np


def qpsk_demodulator(symbols):
    """
    Perform hard-decision QPSK demodulation.

    Mapping:
        00 -> (+1 + j)/sqrt(2)
        01 -> (+1 - j)/sqrt(2)
        10 -> (-1 + j)/sqrt(2)
        11 -> (-1 - j)/sqrt(2)

    Parameters
    ----------
    symbols : ndarray
        Estimated complex symbol matrix.
        Shape: (num_streams, num_symbols).

    Returns
    -------
    bits : ndarray
        Estimated binary information matrix.
        Shape: (num_streams, 2*num_symbols).
    """

    symbols = np.asarray(symbols)

    if symbols.ndim != 2:
        raise ValueError("Input symbols must be a 2D matrix.")

    if symbols.shape[0] == 0 or symbols.shape[1] == 0:
        raise ValueError("Input symbol matrix must not be empty.")

    # Detect the first bit using the real component
    b1 = (np.real(symbols) < 0).astype(int)

    # Detect the second bit using the imaginary component
    b2 = (np.imag(symbols) < 0).astype(int)

    # Combine the two bits of every QPSK symbol
    bits = np.empty(
        (symbols.shape[0], 2 * symbols.shape[1]),
        dtype=int
    )

    bits[:, 0::2] = b1
    bits[:, 1::2] = b2

    return bits
