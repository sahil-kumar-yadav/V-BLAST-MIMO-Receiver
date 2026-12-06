
import time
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


def benchmark_receivers(
    snr_db=10,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    num_repeats=3,
    seed=42,
    fixed_detection_order=None
):
    """
    Benchmark the execution time of three MIMO receivers.

    Channel and received signals are generated before timing.
    Only receiver processing is included in measurements.

    Returns
    -------
    pandas.DataFrame
        Execution time statistics for each receiver.
    """

    # --------------------------------------------------
    # 1. Validate configuration
    # --------------------------------------------------

    if not np.isscalar(snr_db) or not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")

    for name, value in {
        "num_tx": num_tx,
        "num_rx": num_rx,
        "num_symbols": num_symbols,
        "num_blocks": num_blocks,
        "num_repeats": num_repeats
    }.items():

        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")

    if num_rx < num_tx:
        raise ValueError("num_rx must be >= num_tx.")

    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.bool_))
    ):
        raise ValueError("seed must be an integer.")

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
    # 2. Calculate noise variance
    # --------------------------------------------------

    Es = 1.0
    N0 = Es / (10 ** (snr_db / 10))

    # --------------------------------------------------
    # 3. Generate common test data
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    test_data = []

    for _ in range(num_blocks):

        bits = generate_bits(num_tx, num_symbols, rng)

        A = qpsk_modulator(bits)

        H = generate_rayleigh_channel(
            num_rx,
            num_tx,
            rng
        )

        V = generate_awgn(
            num_rx,
            num_symbols,
            N0,
            rng
        )

        R = generate_received_signal(H, A, V)

        test_data.append((H, R))

    # --------------------------------------------------
    # 4. Define receiver functions
    # --------------------------------------------------

    receivers = {
        "Conventional ZF": lambda H, R: zf_detect(H, R),

        "Fixed-order ZF-SIC": lambda H, R: fixed_order_zf_sic(
            H,
            R,
            detection_order=fixed_detection_order
        ),

        "Ordered ZF-SIC (V-BLAST)": lambda H, R: ordered_zf_sic(
            H,
            R
        )
    }

    # --------------------------------------------------
    # 5. Warm-up
    # --------------------------------------------------

    # Execute each receiver once before timing.
    # This reduces first-call overhead.

    sample_H, sample_R = test_data[0]

    for receiver_function in receivers.values():
        receiver_function(sample_H, sample_R)

    # --------------------------------------------------
    # 6. Measure execution time
    # --------------------------------------------------

    timing_results = {
        name: []
        for name in receivers
    }

    for repeat in range(num_repeats):

        print(
            f"Benchmark repetition "
            f"{repeat + 1}/{num_repeats}"
        )

        for receiver_name, receiver_function in receivers.items():

            start_time = time.perf_counter()

            for H, R in test_data:
                receiver_function(H, R)

            end_time = time.perf_counter()

            elapsed_time = end_time - start_time

            timing_results[receiver_name].append(elapsed_time)

    # --------------------------------------------------
    # 7. Calculate timing statistics
    # --------------------------------------------------

    records = []

    for receiver_name, measurements in timing_results.items():

        median_time = float(np.median(measurements))

        records.append({
            "receiver": receiver_name,
            "median_time_seconds": median_time,
            "average_time_per_block_ms": (
                median_time / num_blocks
            ) * 1000,
            "num_blocks": num_blocks,
            "num_repeats": num_repeats
        })

    results_df = pd.DataFrame(records)

    # --------------------------------------------------
    # 8. Calculate relative execution time
    # --------------------------------------------------

    zf_time = results_df.loc[
        results_df["receiver"] == "Conventional ZF",
        "median_time_seconds"
    ].iloc[0]

    results_df["relative_to_zf"] = (
        results_df["median_time_seconds"] / zf_time
    )

    return results_df
