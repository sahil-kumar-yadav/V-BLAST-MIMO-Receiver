
from evaluation.error_propagation import simulate_error_propagation


results = simulate_error_propagation(
    snr_db=10,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42
)

print("\nSTATISTICAL SIC ERROR PROPAGATION ANALYSIS")
print("------------------------------------------")
print("SNR: 10 dB")
print("Blocks: 100")
print("Symbols per antenna per block: 1000")

print("\n", results.to_string(index=False))

assert len(results) == 8
assert set(results["receiver"]) == {
    "Fixed SIC",
    "Ordered V-BLAST"
}

assert (results["propagated_symbol_errors"] >= 0).all()
assert (
    results["propagated_symbol_errors"]
    <= results["previous_error_symbols"]
).all()

assert results["total_symbols"].eq(100000).all()

print("\nPASS: Both SIC receivers evaluated.")
print("PASS: Stage-wise propagation statistics verified.")
print("ALL STATISTICAL ERROR PROPAGATION TESTS PASSED.")
