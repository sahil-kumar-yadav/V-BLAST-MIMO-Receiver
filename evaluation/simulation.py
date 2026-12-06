
import numpy as np
import pandas as pd

from transmitter import generate_bits, qpsk_modulator

from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)

from receivers.zf import zf_detect
from receivers.fixed_sic import fixed_order_zf_sic
from receivers.ordered_vblast import ordered_zf_sic

from receivers.demodulator import qpsk_demodulator


def simulate_ber(
    snr_db,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42,
    fixed_detection_order=None
):
    """
    Simulate and compare the BER of three MIMO receivers.

    Receivers:
        1. Conventional ZF
        2. Fixed-order ZF-SIC
        3. Ordered ZF-SIC (V-BLAST)

    All receivers use identical transmitted bits, channel
    realizations, noise realizations and received signals.

    Parameters
    ----------
    snr_db : float
        Signal-to-noise ratio in dB.

    num_tx : int
        Number of transmit antennas.

    num_rx : int
        Number of receive antennas.

    num_symbols : int
        Number of QPSK symbols per transmit antenna per block.

    num_blocks : int
        Number of independent simulation blocks.

    seed : int
        Random-number generator seed.

    fixed_detection_order : list, optional
        Detection order for fixed-order SIC.

    Returns
    -------
    results : dict
        Simulation configuration and BER results.
    """

    # --------------------------------------------------
    # 1. Validate simulation configuration
    # --------------------------------------------------

    if not np.isscalar(snr_db) or not np.isfinite(snr_db):
        raise ValueError("snr_db must be a finite scalar.")

    if (
        not isinstance(num_tx, (int, np.integer))
        or isinstance(num_tx, (bool, np.bool_))
        or not isinstance(num_rx, (int, np.integer))
        or isinstance(num_rx, (bool, np.bool_))
        or num_tx <= 0
        or num_rx <= 0
    ):
        raise ValueError("Antenna counts must be positive integers.")

    if num_rx < num_tx:
        raise ValueError("This simulation requires num_rx >= num_tx.")

    if (
        not isinstance(num_symbols, (int, np.integer))
        or isinstance(num_symbols, (bool, np.bool_))
        or num_symbols <= 0
    ):
        raise ValueError("num_symbols must be a positive integer.")

    if (
        not isinstance(num_blocks, (int, np.integer))
        or isinstance(num_blocks, (bool, np.bool_))
        or num_blocks <= 0
    ):
        raise ValueError("num_blocks must be a positive integer.")

    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.bool_))
    ):
        raise ValueError("seed must be an integer.")

    # --------------------------------------------------
    # 2. Configure fixed detection order
    # --------------------------------------------------

    if fixed_detection_order is None:
        fixed_detection_order = list(range(num_tx))
    else:
        fixed_detection_order = list(fixed_detection_order)

    if (
        len(fixed_detection_order) != num_tx
        or sorted(fixed_detection_order) != list(range(num_tx))
    ):
        raise ValueError(
            "fixed_detection_order must be a permutation "
            "of transmit antenna indices."
        )

    # --------------------------------------------------
    # 3. Calculate noise variance
    # --------------------------------------------------

    Es = 1.0

    snr_linear = 10 ** (snr_db / 10)

    N0 = Es / snr_linear

    # --------------------------------------------------
    # 4. Initialize random-number generator
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 5. Initialize error counters
    # --------------------------------------------------

    zf_errors = 0
    fixed_sic_errors = 0
    ordered_sic_errors = 0

    total_bits = 0

    # --------------------------------------------------
    # 6. Run Monte Carlo simulation
    # --------------------------------------------------

    for block in range(num_blocks):

        # Generate information bits
        bits = generate_bits(
            num_tx,
            num_symbols,
            rng
        )

        # QPSK modulation
        A = qpsk_modulator(bits)

        # Generate channel realization
        H = generate_rayleigh_channel(
            num_rx,
            num_tx,
            rng
        )

        # Generate AWGN
        V = generate_awgn(
            num_rx,
            num_symbols,
            N0,
            rng
        )

        # Received signal
        R = generate_received_signal(H, A, V)

        # ----------------------------------------------
        # Receiver 1: Conventional ZF
        # ----------------------------------------------

        A_hat_zf = zf_detect(H, R)

        bits_hat_zf = qpsk_demodulator(A_hat_zf)

        zf_errors += np.count_nonzero(
            bits != bits_hat_zf
        )

        # ----------------------------------------------
        # Receiver 2: Fixed-order ZF-SIC
        # ----------------------------------------------

        A_hat_fixed = fixed_order_zf_sic(
            H,
            R,
            detection_order=fixed_detection_order
        )

        bits_hat_fixed = qpsk_demodulator(A_hat_fixed)

        fixed_sic_errors += np.count_nonzero(
            bits != bits_hat_fixed
        )

        # ----------------------------------------------
        # Receiver 3: Ordered ZF-SIC (V-BLAST)
        # ----------------------------------------------

        A_hat_ordered, _ = ordered_zf_sic(H, R)

        bits_hat_ordered = qpsk_demodulator(A_hat_ordered)

        ordered_sic_errors += np.count_nonzero(
            bits != bits_hat_ordered
        )

        # Accumulate transmitted bits
        total_bits += bits.size

    # --------------------------------------------------
    # 7. Calculate BER
    # --------------------------------------------------

    zf_ber = zf_errors / total_bits

    fixed_sic_ber = fixed_sic_errors / total_bits

    ordered_sic_ber = ordered_sic_errors / total_bits

    # --------------------------------------------------
    # 8. Package results
    # --------------------------------------------------

    results = {
        "configuration": {
            "snr_db": float(snr_db),
            "noise_variance": float(N0),
            "num_tx": num_tx,
            "num_rx": num_rx,
            "num_symbols": num_symbols,
            "num_blocks": num_blocks,
            "total_bits": total_bits,
            "seed": int(seed),
            "fixed_detection_order": fixed_detection_order
        },

        "errors": {
            "zf": int(zf_errors),
            "fixed_sic": int(fixed_sic_errors),
            "ordered_sic": int(ordered_sic_errors)
        },

        "ber": {
            "zf": float(zf_ber),
            "fixed_sic": float(fixed_sic_ber),
            "ordered_sic": float(ordered_sic_ber)
        }
    }

    return results


def run_snr_sweep(
    snr_db_values,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42,
    fixed_detection_order=None
):
    """
    Evaluate all three receivers over multiple SNR values.

    Returns
    -------
    pandas.DataFrame
        BER and error statistics for each receiver
        at every SNR point.
    """

    # --------------------------------------------------
    # 1. Validate SNR values
    # --------------------------------------------------

    try:
        snr_values = np.asarray(snr_db_values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("SNR values must be numeric.")

    if (
        snr_values.ndim != 1
        or snr_values.size == 0
        or not np.all(np.isfinite(snr_values))
    ):
        raise ValueError(
            "snr_db_values must be a non-empty "
            "one-dimensional array of finite values."
        )

    # --------------------------------------------------
    # 2. Store results
    # --------------------------------------------------

    records = []

    receiver_names = {
        "zf": "Conventional ZF",
        "fixed_sic": "Fixed-order ZF-SIC",
        "ordered_sic": "Ordered ZF-SIC (V-BLAST)"
    }

    # --------------------------------------------------
    # 3. Simulate each SNR point
    # --------------------------------------------------

    for snr_db in snr_values:

        print(f"\nSimulating SNR = {snr_db} dB")

        # Run all three receivers at this SNR.
        # The same seed preserves the random realizations
        # across different SNR points.

        results = simulate_ber(
            snr_db=snr_db,
            num_tx=num_tx,
            num_rx=num_rx,
            num_symbols=num_symbols,
            num_blocks=num_blocks,
            seed=seed,
            fixed_detection_order=fixed_detection_order
        )

        # Extract results for each receiver.

        for receiver_key, receiver_name in receiver_names.items():

            records.append({
                "snr_db": float(snr_db),
                "receiver": receiver_name,
                "bit_errors": results["errors"][receiver_key],
                "total_bits": results["configuration"]["total_bits"],
                "noise_variance": results["configuration"]["noise_variance"],
                "ber": results["ber"][receiver_key]
            })

        print(
            f"ZF BER: {results['ber']['zf']:.8f} | "
            f"Fixed SIC BER: {results['ber']['fixed_sic']:.8f} | "
            f"Ordered SIC BER: {results['ber']['ordered_sic']:.8f}"
        )

    # --------------------------------------------------
    # 4. Convert results into a DataFrame
    # --------------------------------------------------

    results_df = pd.DataFrame(records)

    return results_df
