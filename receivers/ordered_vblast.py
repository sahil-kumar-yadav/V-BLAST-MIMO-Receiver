
import numpy as np

from receivers.demodulator import qpsk_demodulator
from transmitter import qpsk_modulator


def get_vblast_order(H):
    """
    Calculate the greedy V-BLAST detection order.

    At every stage, select the remaining stream whose
    ZF pseudo-inverse row has the minimum squared norm.

    Parameters
    ----------
    H : ndarray, shape (num_rx, num_tx)
        MIMO channel matrix.

    Returns
    -------
    detection_order : list
        Ordered list of original transmit antenna indices.
    """

    H = np.asarray(H)

    if H.ndim != 2:
        raise ValueError("H must be a two-dimensional matrix.")

    num_rx, num_tx = H.shape

    if num_rx == 0 or num_tx == 0:
        raise ValueError("H must not be empty.")

    if num_rx < num_tx:
        raise ValueError(
            "This implementation requires num_rx >= num_tx."
        )

    # Original antenna indices still available
    remaining = list(range(num_tx))

    # Final detection order
    detection_order = []

    # Greedy ordering procedure
    while remaining:

        # Channel matrix containing only remaining streams
        H_remaining = H[:, remaining]

        # ZF pseudo-inverse
        G = np.linalg.pinv(H_remaining)

        # Squared norm of every row of the pseudo-inverse
        noise_enhancement = np.sum(
            np.abs(G) ** 2,
            axis=1
        )

        # Position of the stream with minimum noise enhancement
        selected_position = int(np.argmin(noise_enhancement))

        # Convert reduced-matrix position to original antenna index
        selected_antenna = remaining[selected_position]

        # Add selected antenna to final order
        detection_order.append(selected_antenna)

        # Remove selected antenna
        remaining.remove(selected_antenna)

    return detection_order


def ordered_zf_sic(H, R):
    """
    Ordered Zero-Forcing Successive Interference Cancellation
    (V-BLAST) receiver.

    Parameters
    ----------
    H : ndarray, shape (num_rx, num_tx)
        MIMO channel matrix.

    R : ndarray, shape (num_rx, num_symbols)
        Received signal matrix.

    Returns
    -------
    A_hat : ndarray, shape (num_tx, num_symbols)
        Detected transmitted symbols.

    detection_order : list
        V-BLAST detection order.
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
    # 2. Calculate V-BLAST detection order
    # --------------------------------------------------

    detection_order = get_vblast_order(H)

    # --------------------------------------------------
    # 3. Initialize SIC
    # --------------------------------------------------

    residual = R.copy()

    A_hat = np.zeros(
        (num_tx, R.shape[1]),
        dtype=complex
    )

    remaining = list(range(num_tx))

    # --------------------------------------------------
    # 4. Ordered detection and cancellation
    # --------------------------------------------------

    for antenna in detection_order:

        # Reduced channel matrix
        H_remaining = H[:, remaining]

        # ZF estimation of all remaining streams
        G = np.linalg.pinv(H_remaining)

        A_estimated = G @ residual

        # Find the position of the selected antenna
        selected_position = remaining.index(antenna)

        # Extract its symbol estimates
        symbol_estimate = A_estimated[
            selected_position:selected_position + 1,
            :
        ]

        # QPSK hard-decision detection
        detected_bits = qpsk_demodulator(symbol_estimate)

        detected_symbols = qpsk_modulator(detected_bits)[0, :]

        # Store symbols at their original antenna index
        A_hat[antenna, :] = detected_symbols

        # Reconstruct and cancel the detected stream
        residual -= (
            H[:, antenna:antenna + 1]
            @ detected_symbols.reshape(1, -1)
        )

        # Remove detected antenna
        remaining.remove(antenna)

    return A_hat, detection_order
