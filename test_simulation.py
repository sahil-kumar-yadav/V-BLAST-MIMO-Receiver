
import numpy as np

from evaluation.simulation import simulate_ber


# --------------------------------------------------
# 1. Run simulation
# --------------------------------------------------

results = simulate_ber(
    snr_db=10,
    num_tx=4,
    num_rx=4,
    num_symbols=1000,
    num_blocks=100,
    seed=42,
    fixed_detection_order=[0, 1, 2, 3]
)


# --------------------------------------------------
# 2. Extract results
# --------------------------------------------------

config = results["configuration"]
errors = results["errors"]
ber = results["ber"]


# --------------------------------------------------
# 3. Display configuration
# --------------------------------------------------

print("REUSABLE BER SIMULATION")
print("-----------------------")

print("Transmit antennas:", config["num_tx"])
print("Receive antennas:", config["num_rx"])
print("SNR (dB):", config["snr_db"])
print("Noise variance:", config["noise_variance"])

print("Number of blocks:", config["num_blocks"])
print("Symbols per antenna per block:", config["num_symbols"])
print("Total transmitted bits:", config["total_bits"])

print("Fixed detection order:", config["fixed_detection_order"])


# --------------------------------------------------
# 4. Display receiver results
# --------------------------------------------------

print("\nCONVENTIONAL ZF")
print("Bit errors:", errors["zf"])
print("BER:", ber["zf"])

print("\nFIXED-ORDER ZF-SIC")
print("Bit errors:", errors["fixed_sic"])
print("BER:", ber["fixed_sic"])

print("\nORDERED ZF-SIC (V-BLAST)")
print("Bit errors:", errors["ordered_sic"])
print("BER:", ber["ordered_sic"])


# --------------------------------------------------
# 5. Verify against previous results
# --------------------------------------------------

assert errors["zf"] == 30746
assert errors["fixed_sic"] == 16514
assert errors["ordered_sic"] == 8099

assert np.isclose(ber["zf"], 0.0384325)
assert np.isclose(ber["fixed_sic"], 0.0206425)
assert np.isclose(ber["ordered_sic"], 0.01012375)

print("\nPASS: All BER results match previous simulation.")

# --------------------------------------------------
# 6. Test invalid configuration
# --------------------------------------------------

print("\nTEST: Invalid antenna configuration")

try:
    simulate_ber(
        snr_db=10,
        num_tx=4,
        num_rx=2
    )

    raise AssertionError("Invalid configuration was not rejected.")

except ValueError:
    print("PASS: Invalid antenna configuration rejected.")


print("\nALL SIMULATION TESTS PASSED.")
