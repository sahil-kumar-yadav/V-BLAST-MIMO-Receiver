
from evaluation.benchmark import benchmark_receivers


# --------------------------------------------------
# 1. Run benchmark
# --------------------------------------------------

results_df = benchmark_receivers(
    snr_db=10,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    num_repeats=3,
    seed=42
)


# --------------------------------------------------
# 2. Display results
# --------------------------------------------------

print("\nRECEIVER EXECUTION TIME COMPARISON")
print("----------------------------------")

print(
    results_df.to_string(index=False)
)


# --------------------------------------------------
# 3. Basic verification
# --------------------------------------------------

assert len(results_df) == 3

assert results_df["median_time_seconds"].gt(0).all()

assert results_df["average_time_per_block_ms"].gt(0).all()

assert results_df["relative_to_zf"].gt(0).all()

print("\nPASS: All three receivers benchmarked.")

print("ALL BENCHMARK TESTS PASSED.")
