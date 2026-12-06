
import numpy as np
import pandas as pd

from transmitter import generate_bits, qpsk_modulator
from channel import (
    generate_rayleigh_channel,
    generate_awgn,
    generate_received_signal
)
from receivers.demodulator import qpsk_demodulator
from receivers.ordered_vblast import get_vblast_order


def trace_sic_error_propagation(H, R, A, detection_order):
    """
    Compare actual SIC with genie-aided SIC.

    Actual SIC:
        Cancels detected symbols.

    Genie-aided SIC:
        Cancels the true transmitted symbols.

    Returns stage-wise error statistics.
    """

    num_rx, num_tx = H.shape

    if R.ndim != 2 or A.ndim != 2:
        raise ValueError("R and A must be two-dimensional.")

    if R.shape[0] != num_rx or A.shape[0] != num_tx:
        raise ValueError("Incompatible H, R and A dimensions.")

    if R.shape[1] != A.shape[1]:
        raise ValueError("R and A must have the same number of symbols.")

    if num_rx < num_tx:
        raise ValueError("Require num_rx >= num_tx.")

    if sorted(detection_order) != list(range(num_tx)):
        raise ValueError("Detection order must be a permutation.")

    num_symbols = A.shape[1]

    remaining = list(range(num_tx))

    residual_actual = R.copy()
    residual_oracle = R.copy()

    # Tracks symbol intervals where at least one
    # previous actual SIC decision was incorrect.
    previous_error_mask = np.zeros(num_symbols, dtype=bool)

    stage_results = []

    for stage, antenna in enumerate(detection_order, start=1):

        # Channel matrix containing undetected streams
        H_remaining = H[:, remaining]

        # ZF pseudo-inverse
        G = np.linalg.pinv(H_remaining)

        # Locate the selected antenna in the remaining matrix
        selected_position = remaining.index(antenna)

        # Actual SIC estimate
        estimate_actual = (
            G[selected_position:selected_position + 1, :]
            @ residual_actual
        )

        # Genie-aided estimate
        estimate_oracle = (
            G[selected_position:selected_position + 1, :]
            @ residual_oracle
        )

        # Hard-decision demodulation
        bits_actual = qpsk_demodulator(estimate_actual)
        bits_oracle = qpsk_demodulator(estimate_oracle)

        # True transmitted bits for this antenna
        true_bits = qpsk_demodulator(
            A[antenna:antenna + 1, :]
        )

        # Convert bit decisions into symbol-error masks
        actual_error_mask = np.any(
            bits_actual.reshape(num_symbols, 2)
            != true_bits.reshape(num_symbols, 2),
            axis=1
        )

        oracle_error_mask = np.any(
            bits_oracle.reshape(num_symbols, 2)
            != true_bits.reshape(num_symbols, 2),
            axis=1
        )

        # Count downstream errors attributable to previous
        # incorrect decisions under our paired comparison.
        propagated_mask = (
            previous_error_mask
            & actual_error_mask
            & ~oracle_error_mask
        )

        stage_results.append({
            "stage": stage,
            "actual_symbol_errors": int(
                np.count_nonzero(actual_error_mask)
            ),
            "oracle_symbol_errors": int(
                np.count_nonzero(oracle_error_mask)
            ),
            "previous_error_symbols": int(
                np.count_nonzero(previous_error_mask)
            ),
            "propagated_symbol_errors": int(
                np.count_nonzero(propagated_mask)
            )
        })

        # Actual receiver cancels its detected symbols
        detected_symbols = qpsk_modulator(bits_actual)

        residual_actual -= (
            H[:, antenna:antenna + 1] @ detected_symbols
        )

        # Genie-aided receiver cancels the true symbols
        residual_oracle -= (
            H[:, antenna:antenna + 1] @ A[antenna:antenna + 1, :]
        )

        # Record errors for subsequent detection stages
        previous_error_mask |= actual_error_mask

        remaining.remove(antenna)

    return stage_results


def simulate_error_propagation(
    snr_db=10,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42
):
    """
    Statistically compare error propagation in fixed-order
    SIC and ordered V-BLAST SIC.

    Both receivers use the same transmitted data, channel
    and noise realization in every block.
    """

    if num_tx <= 0 or num_rx < num_tx:
        raise ValueError("Require num_rx >= num_tx > 0.")

    if num_symbols <= 0 or num_blocks <= 0:
        raise ValueError("num_symbols and num_blocks must be positive.")

    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")

    noise_variance = 10 ** (-snr_db / 10)

    rng = np.random.default_rng(seed)

    receiver_orders = {
        "Fixed SIC": list(range(num_tx)),
        "Ordered V-BLAST": None
    }

    # Initialize counters for every receiver and stage
    totals = {}

    for receiver in receiver_orders:
        totals[receiver] = []

        for _ in range(num_tx):
            totals[receiver].append({
                "actual_symbol_errors": 0,
                "oracle_symbol_errors": 0,
                "previous_error_symbols": 0,
                "propagated_symbol_errors": 0
            })

    for block in range(num_blocks):

        # Generate common data and channel
        bits = generate_bits(num_tx, num_symbols, rng)
        A = qpsk_modulator(bits)

        H = generate_rayleigh_channel(num_rx, num_tx, rng)

        V = generate_awgn(
            num_rx,
            num_symbols,
            noise_variance,
            rng
        )

        R = generate_received_signal(H, A, V)

        # Calculate channel-dependent ordering
        receiver_orders["Ordered V-BLAST"] = get_vblast_order(H)

        # Run both receivers on identical observations
        for receiver, order in receiver_orders.items():

            stage_results = trace_sic_error_propagation(
                H, R, A, order
            )

            for index, result in enumerate(stage_results):

                for key in totals[receiver][index]:
                    totals[receiver][index][key] += result[key]

    # Convert aggregate counters into a DataFrame
    records = []

    total_symbol_intervals = num_blocks * num_symbols

    for receiver, stages in totals.items():

        for stage_index, counts in enumerate(stages, start=1):

            previous_errors = counts["previous_error_symbols"]
            propagated_errors = counts["propagated_symbol_errors"]

            propagation_rate = (
                propagated_errors / previous_errors
                if previous_errors > 0 else 0.0
            )

            records.append({
                "receiver": receiver,
                "stage": stage_index,
                "total_symbols": total_symbol_intervals,
                "actual_symbol_errors": counts["actual_symbol_errors"],
                "oracle_symbol_errors": counts["oracle_symbol_errors"],
                "previous_error_symbols": previous_errors,
                "propagated_symbol_errors": propagated_errors,
                "conditional_propagation_rate": propagation_rate
            })

    return pd.DataFrame(records)
