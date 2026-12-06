
import numpy as np

from evaluation.simulation import run_snr_sweep
from evaluation.plots import plot_ber_vs_snr


# --------------------------------------------------
# 1. Simulation configuration
# --------------------------------------------------

snr_values = [0, 5, 10, 15, 20]

results_df = run_snr_sweep(
    snr_db_values=snr_values,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42
)


# --------------------------------------------------
# 2. Display complete results
# --------------------------------------------------

print("\nBER VS SNR RESULTS")
print("------------------")

print(
    results_df[
        ["snr_db", "receiver", "bit_errors", "ber"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 3. Verify number of results
# --------------------------------------------------

assert len(results_df) == 15

assert results_df["snr_db"].nunique() == 5

assert results_df["receiver"].nunique() == 3

print("\nPASS: All SNR points and receivers evaluated.")


# --------------------------------------------------
# 4. Verify total transmitted bits
# --------------------------------------------------

assert np.all(results_df["total_bits"] == 800000)

print("PASS: Total transmitted bits verified.")


# --------------------------------------------------
# 5. Verify 10 dB baseline
# --------------------------------------------------

baseline = {
    "Conventional ZF": 30746,
    "Fixed-order ZF-SIC": 16514,
    "Ordered ZF-SIC (V-BLAST)": 8099
}

results_10db = results_df[
    results_df["snr_db"] == 10
]

for receiver, expected_errors in baseline.items():

    actual_errors = results_10db.loc[
        results_10db["receiver"] == receiver,
        "bit_errors"
    ].iloc[0]

    assert actual_errors == expected_errors, (
        f"Baseline mismatch for {receiver}: "
        f"expected {expected_errors}, got {actual_errors}"
    )

print("PASS: 10 dB results match the previous simulation.")


# --------------------------------------------------
# 6. Verify invalid SNR configuration
# --------------------------------------------------

try:
    run_snr_sweep([])
    raise AssertionError("Empty SNR input was not rejected.")

except ValueError:
    print("PASS: Invalid SNR configuration rejected.")


print("\nALL SNR SWEEP TESTS PASSED.")

# --------------------------------------------------
# 7. Generate BER versus SNR graph
# --------------------------------------------------

plot_ber_vs_snr(
    results_df,
    output_path="results/ber_vs_snr.png"
)

# Save numerical results for future analysis.

results_df.to_csv(
    "results/ber_vs_snr.csv",
    index=False
)

print("PASS: BER versus SNR graph generated.")
print("PASS: Numerical results saved as CSV.")