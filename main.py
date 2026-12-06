
from pathlib import Path

import matplotlib.pyplot as plt

from evaluation.simulation import run_snr_sweep
from evaluation.plots import plot_ber_vs_snr
from evaluation.benchmark import benchmark_receivers
from evaluation.error_propagation import simulate_error_propagation


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

NUM_TX = 4
NUM_RX = 4

NUM_SYMBOLS = 1000
NUM_BLOCKS = 100

SNR_VALUES = [0, 5, 10, 15, 20]

SEED = 42

RESULTS_DIR = Path("results")


# ============================================================
# HELPER: SAVE RUNTIME COMPARISON GRAPH
# ============================================================

def plot_runtime_comparison(results_df):

    plt.figure(figsize=(9, 5))

    plt.bar(
        results_df["receiver"],
        results_df["average_time_per_block_ms"]
    )

    plt.title("Receiver Execution Time Comparison")
    plt.xlabel("Receiver")
    plt.ylabel("Average Processing Time per Block (ms)")

    plt.xticks(rotation=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    output_path = RESULTS_DIR / "runtime_comparison.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Runtime graph saved: {output_path}")


# ============================================================
# HELPER: SAVE ERROR PROPAGATION GRAPH
# ============================================================

def plot_error_propagation(results_df):

    plt.figure(figsize=(9, 5))

    receivers = [
        "Fixed SIC",
        "Ordered V-BLAST"
    ]

    for receiver in receivers:

        receiver_data = results_df[
            results_df["receiver"] == receiver
        ]

        plt.plot(
            receiver_data["stage"],
            receiver_data["propagated_symbol_errors"],
            marker="o",
            linewidth=2,
            label=receiver
        )

    plt.title("SIC Error Propagation Across Detection Stages")
    plt.xlabel("Detection Stage")
    plt.ylabel("Propagated Symbol Errors")

    plt.xticks(range(1, NUM_TX + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()

    output_path = RESULTS_DIR / "error_propagation.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Error propagation graph saved: {output_path}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("       V-BLAST MIMO RECEIVER PERFORMANCE ANALYSIS")
    print("=" * 65)

    print("\nProject configuration")
    print("---------------------")
    print(f"Transmit antennas : {NUM_TX}")
    print(f"Receive antennas  : {NUM_RX}")
    print("Modulation        : QPSK")
    print(f"Symbols per block : {NUM_SYMBOLS}")
    print(f"Number of blocks  : {NUM_BLOCKS}")
    print(f"SNR values (dB)   : {SNR_VALUES}")
    print(f"Random seed       : {SEED}")

    # --------------------------------------------------------
    # 1. BER VS SNR SIMULATION
    # --------------------------------------------------------

    print("\n\n[1/3] BER VS SNR PERFORMANCE")
    print("-" * 65)

    ber_results = run_snr_sweep(
        snr_db_values=SNR_VALUES,
        num_tx=NUM_TX,
        num_rx=NUM_RX,
        num_symbols=NUM_SYMBOLS,
        num_blocks=NUM_BLOCKS,
        seed=SEED
    )

    ber_csv = RESULTS_DIR / "ber_vs_snr.csv"
    ber_results.to_csv(ber_csv, index=False)

    plot_ber_vs_snr(
        ber_results,
        output_path=str(RESULTS_DIR / "ber_vs_snr.png")
    )

    print(f"BER results saved: {ber_csv}")

    # --------------------------------------------------------
    # 2. RECEIVER RUNTIME BENCHMARK
    # --------------------------------------------------------

    print("\n\n[2/3] RECEIVER EXECUTION TIME")
    print("-" * 65)

    benchmark_results = benchmark_receivers(
        snr_db=10,
        num_tx=NUM_TX,
        num_rx=NUM_RX,
        num_symbols=NUM_SYMBOLS,
        num_blocks=NUM_BLOCKS,
        num_repeats=3,
        seed=SEED
    )

    runtime_csv = RESULTS_DIR / "runtime_comparison.csv"

    benchmark_results.to_csv(
        runtime_csv,
        index=False
    )

    plot_runtime_comparison(benchmark_results)

    print("\nRuntime comparison:")
    print(benchmark_results.to_string(index=False))

    print(f"\nRuntime results saved: {runtime_csv}")

    # --------------------------------------------------------
    # 3. SIC ERROR PROPAGATION ANALYSIS
    # --------------------------------------------------------

    print("\n\n[3/3] SIC ERROR PROPAGATION")
    print("-" * 65)

    propagation_results = simulate_error_propagation(
        snr_db=10,
        num_tx=NUM_TX,
        num_rx=NUM_RX,
        num_symbols=NUM_SYMBOLS,
        num_blocks=NUM_BLOCKS,
        seed=SEED
    )

    propagation_csv = (
        RESULTS_DIR / "error_propagation.csv"
    )

    propagation_results.to_csv(
        propagation_csv,
        index=False
    )

    plot_error_propagation(propagation_results)

    print("\nError propagation results:")
    print(propagation_results.to_string(index=False))

    print(f"\nPropagation results saved: {propagation_csv}")

    # --------------------------------------------------------
    # 4. FINAL PERFORMANCE SUMMARY AT 10 dB
    # --------------------------------------------------------

    print("\n\n" + "=" * 65)
    print("                 FINAL PERFORMANCE SUMMARY")
    print("=" * 65)

    results_10db = ber_results[
        ber_results["snr_db"] == 10
    ]

    print("\nBER comparison at 10 dB:")
    print(
        results_10db[
            ["receiver", "bit_errors", "total_bits", "ber"]
        ].to_string(index=False)
    )

    zf_ber = results_10db.loc[
        results_10db["receiver"] == "Conventional ZF",
        "ber"
    ].iloc[0]

    ordered_ber = results_10db.loc[
        results_10db["receiver"] == "Ordered ZF-SIC (V-BLAST)",
        "ber"
    ].iloc[0]

    improvement = (
        (zf_ber - ordered_ber) / zf_ber
    ) * 100

    print(
        f"\nOrdered V-BLAST BER reduction vs ZF: "
        f"{improvement:.2f}%"
    )

    print("\nAll evaluations completed successfully.")

    print("\nGenerated result files:")
    for path in sorted(RESULTS_DIR.iterdir()):
        if path.is_file():
            print(f"  - {path}")

    print("\n" + "=" * 65)
    print("              PROJECT EXECUTION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
