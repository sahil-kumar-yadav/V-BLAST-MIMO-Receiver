
import numpy as np


def generate_bits(num_streams, num_symbols, rng=None):
    """
    Generate random binary information bits for each transmit antenna.

    Parameters
    ----------
    num_streams : int
        Number of transmit antennas.
    num_symbols : int
        Number of QPSK symbols per antenna.
    rng : numpy.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    bits : ndarray
        Binary matrix of shape (num_streams, 2*num_symbols).
    """

    if num_streams <= 0 or num_symbols <= 0:
        raise ValueError("Number of streams and symbols must be positive.")

    if rng is None:
        rng = np.random.default_rng()

    bits = rng.integers(
        0,
        2,
        size=(num_streams, 2 * num_symbols)
    )

    return bits


def qpsk_modulator(bits):
    """
    Convert binary information bits into normalized QPSK symbols.

    Mapping:
        00 -> (+1 + j)/sqrt(2)
        01 -> (+1 - j)/sqrt(2)
        10 -> (-1 + j)/sqrt(2)
        11 -> (-1 - j)/sqrt(2)

    Parameters
    ----------
    bits : ndarray
        Binary matrix with an even number of columns.

    Returns
    -------
    symbols : ndarray
        Complex QPSK symbol matrix.
        Shape: (num_streams, num_symbols).
    """

    bits = np.asarray(bits)

    if bits.ndim != 2:
        raise ValueError("Input bits must be a 2D matrix.")

    if bits.shape[1] % 2 != 0:
        raise ValueError("Each QPSK symbol requires exactly two bits.")

    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Input must contain only binary values 0 and 1.")

    # Separate the first and second bit of every pair
    b1 = bits[:, 0::2]
    b2 = bits[:, 1::2]

    # QPSK modulation
    symbols = (
        (1 - 2 * b1) + 1j * (1 - 2 * b2)
    ) / np.sqrt(2)

    return symbols


if __name__ == "__main__":

    # System configuration
    num_streams = 4
    num_symbols = 5

    # Reproducible random number generator
    rng = np.random.default_rng(42)

    # Generate information bits
    bits = generate_bits(
        num_streams,
        num_symbols,
        rng
    )

    # Modulate the bits
    symbols = qpsk_modulator(bits)

    # Display results
    print("Generated information bits:")
    print(bits)

    print("\nQPSK transmitted symbols:")
    print(symbols)

    print("\nBit matrix shape:", bits.shape)
    print("Symbol matrix shape:", symbols.shape)

    print(
        "\nAverage symbol energy:",
        np.mean(np.abs(symbols) ** 2)
    )
