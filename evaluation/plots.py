
import os
import numpy as np
import matplotlib.pyplot as plt


def plot_ber_vs_snr(
    results_df,
    output_path="results/ber_vs_snr.png"
):
    """
    Generate a BER versus SNR comparison plot.

    Parameters
    ----------
    results_df : pandas.DataFrame
        Results returned by run_snr_sweep().

    output_path : str
        Location where the graph will be saved.
    """

    # --------------------------------------------------
    # 1. Validate input DataFrame
    # --------------------------------------------------

    required_columns = {
        "snr_db",
        "receiver",
        "ber"
    }

    if not required_columns.issubset(results_df.columns):
        raise ValueError(
            "DataFrame must contain snr_db, receiver and ber columns."
        )

    if results_df.empty:
        raise ValueError("Results DataFrame cannot be empty.")

    if not np.all(np.isfinite(results_df["snr_db"])):
        raise ValueError("SNR values must be finite.")

    if (
        not np.all(np.isfinite(results_df["ber"]))
        or np.any(results_df["ber"] < 0)
        or np.any(results_df["ber"] > 1)
    ):
        raise ValueError("BER values must be finite and between 0 and 1.")

    # --------------------------------------------------
    # 2. Define receiver display order
    # --------------------------------------------------

    receiver_names = [
        "Conventional ZF",
        "Fixed-order ZF-SIC",
        "Ordered ZF-SIC (V-BLAST)"
    ]

    markers = ["o", "s", "^"]

    # --------------------------------------------------
    # 3. Create figure
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    # --------------------------------------------------
    # 4. Plot BER for each receiver
    # --------------------------------------------------

    for receiver, marker in zip(receiver_names, markers):

        receiver_data = results_df[
            results_df["receiver"] == receiver
        ].sort_values("snr_db")

        if receiver_data.empty:
            continue

        snr_values = receiver_data["snr_db"].to_numpy()
        ber_values = receiver_data["ber"].to_numpy()

        # A logarithmic axis cannot display BER = 0.
        # Do not replace zero with an artificial BER value.

        positive_mask = ber_values > 0

        if np.any(positive_mask):

            plt.semilogy(
                snr_values[positive_mask],
                ber_values[positive_mask],
                marker=marker,
                linewidth=2,
                markersize=7,
                label=receiver
            )

        if np.any(~positive_mask):
            print(
                f"NOTE: {receiver} has zero measured BER "
                "at one or more SNR points. "
                "Those points are omitted from the logarithmic plot."
            )

    # --------------------------------------------------
    # 5. Configure graph appearance
    # --------------------------------------------------

    plt.xlabel("SNR (dB)", fontsize=12)

    plt.ylabel("Bit Error Rate (BER)", fontsize=12)

    plt.title(
        "BER Performance Comparison of MIMO Receivers",
        fontsize=14
    )

    plt.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.6
    )

    plt.legend(fontsize=10)

    plt.tight_layout()

    # --------------------------------------------------
    # 6. Save graph
    # --------------------------------------------------

    output_directory = os.path.dirname(output_path)

    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nBER versus SNR graph saved to: {output_path}")
