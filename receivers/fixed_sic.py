
import numpy as np

from receivers.demodulator import qpsk_demodulator
from transmitter import qpsk_modulator


def fixed_order_zf_sic(H, R, detection_order=None):
    """
    Fixed-order Zero-Forcing Successive Interference Cancellation.

    Parameters
    ----------
    H : ndarray, shape (num_rx, num_tx)
        MIMO channel matrix.

    R : ndarray, shape (num_rx, num_symbols)
        Received signal matrix.

    detection_order : list or tuple, optional
        Antenna detection order.
        Example: [0, 1, 2, 3]

    Returns
    -------
    A_hat : ndarray, shape (num_tx, num_symbols)
        Detected transmitted symbols.
    """

    H = np.asarray(H)
    R = np.asarray(R)

    # --------------------------------------------------
    # 1. Input validation
    # --------------------------------------------------

    if H.ndim != 2 or R.ndim != 2:
        raise ValueError("H and R must be two-dimensional matrices.")

    num_rx, num_tx = H.shape

    if num_rx == 0 or num_tx == 0 or R.shape[1] == 0:
        raise ValueError("Input matrices must not be empty.")

    if R.shape[0] != num_rx:
        raise ValueError("Incompatible dimensions of H and R.")

    if num_rx < num_tx:
        raise ValueError(
            "This implementation requires num_rx >= num_tx."
        )

    # --------------------------------------------------
    # 2. Detection order
    # --------------------------------------------------

    if detection_order is None:
        detection_order = list(range(num_tx))
    else:
        detection_order = list(detection_order)

    if (
        len(detection_order) != num_tx
        or sorted(detection_order) != list(range(num_tx))
    ):
        raise ValueError(
            "Detection order must be a permutation of antenna indices."
        )

    # --------------------------------------------------
    # 3. Initialization
    # --------------------------------------------------

    residual = R.copy()

    A_hat = np.zeros(
        (num_tx, R.shape[1]),
        dtype=complex
    )

    # Maintain the remaining antennas in detection order.
    remaining = detection_order.copy()

    # --------------------------------------------------
    # 4. SIC detection and cancellation
    # --------------------------------------------------

    for antenna in detection_order:

        # Reduced channel matrix
        H_remaining = H[:, remaining]

        # ZF estimation of all remaining streams
        H_pinv = np.linalg.pinv(H_remaining)

        A_estimated = H_pinv @ residual

        # First row corresponds to the current antenna
        first_estimate = A_estimated[0:1, :]

        # Hard-decision QPSK detection
        detected_bits = qpsk_demodulator(first_estimate)

        detected_symbols = qpsk_modulator(detected_bits)[0, :]

        # Store detected symbols at their original antenna index
        A_hat[antenna, :] = detected_symbols

        # Reconstruct and subtract the detected stream
        residual -= (
            H[:, antenna:antenna + 1]
            @ detected_symbols.reshape(1, -1)
        )

        # Remove the detected antenna
        remaining.remove(antenna)

    return A_hat
