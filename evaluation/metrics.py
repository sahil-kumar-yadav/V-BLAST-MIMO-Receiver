
import numpy as np


def calculate_ber(transmitted_bits, detected_bits):
    """
    Calculate Bit Error Rate (BER).

    BER = Number of erroneous bits / Total number of bits

    Parameters
    ----------
    transmitted_bits : ndarray
        Original binary information matrix.

    detected_bits : ndarray
        Estimated binary information matrix.

    Returns
    -------
    ber : float
        Bit Error Rate.
    """

    transmitted_bits = np.asarray(transmitted_bits)
    detected_bits = np.asarray(detected_bits)

    if transmitted_bits.shape != detected_bits.shape:
        raise ValueError(
            "Transmitted and detected bit matrices must have the same shape."
        )

    if transmitted_bits.size == 0:
        raise ValueError("Bit matrices must not be empty.")

    if not np.all((transmitted_bits == 0) | (transmitted_bits == 1)):
        raise ValueError("Transmitted bits must contain only 0 and 1.")

    if not np.all((detected_bits == 0) | (detected_bits == 1)):
        raise ValueError("Detected bits must contain only 0 and 1.")

    num_errors = np.count_nonzero(
        transmitted_bits != detected_bits
    )

    total_bits = transmitted_bits.size

    ber = num_errors / total_bits

    return ber
