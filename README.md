# V-BLAST-MIMO-Receiver

python -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

# Performance Analysis of V-BLAST MIMO Detection Using Zero-Forcing and Ordered Successive Interference Cancellation

## 1. Project Overview

This project implements and evaluates different detection algorithms for a Multiple-Input Multiple-Output (MIMO) wireless communication system.

The primary objective is to study the performance of Zero-Forcing (ZF), Successive Interference Cancellation (SIC), and Ordered ZF-SIC (V-BLAST) receivers under independent Rayleigh flat-fading channels.

The project will compare the detection algorithms in terms of:

- Bit Error Rate (BER) versus Signal-to-Noise Ratio (SNR).
- Detection accuracy.
- Noise amplification.
- Error propagation.
- Computational complexity.
- Execution time.

The implementation is developed from scratch using Python and NumPy, without relying on ready-made MIMO detection or communication-system toolboxes.

### 1.1 Receivers to be implemented

| Receiver | Description |
|---|---|
| ZF | Detects all transmitted streams simultaneously using the channel pseudo-inverse. |
| Fixed-order ZF-SIC | Detects and cancels streams sequentially using a predetermined detection order. |
| Ordered ZF-SIC (V-BLAST) | Selects the detection order dynamically using a greedy minimum post-detection noise-variance criterion. |

### 1.2 Development approach

The project is developed incrementally:

1. Transmitter and QPSK modulation.
2. MIMO channel and AWGN generation.
3. Zero-Forcing receiver.
4. QPSK hard-decision detection.
5. Fixed-order SIC receiver.
6. Ordered ZF-SIC (V-BLAST) receiver.
7. Simulation framework.
8. BER calculation and performance plots.
9. Complexity and execution-time analysis.

Each module will be tested independently before integration into the complete simulation.

---

## 2. MIMO System Model

### 2.1 System configuration

The initial simulation uses the following configuration:

| Parameter | Value |
|---|---|
| Number of transmit antennas (\(N_t\)) | 4 |
| Number of receive antennas (\(N_r\)) | 4 |
| Modulation | QPSK |
| Channel model | Independent Rayleigh flat fading |
| Noise model | Complex AWGN |
| Channel knowledge | Perfect CSI |
| Channel variation | Quasi-static fading |
| Transmit power | Equal power per antenna |
| Detection algorithms | ZF, fixed SIC, ordered SIC |

The number of transmitted symbols per antenna and the SNR range will be configurable in the simulation.

### 2.2 Mathematical system model

For one symbol interval, the received signal is

\[
\mathbf r=\mathbf H\mathbf a+\mathbf v
\]

where:

- \(\mathbf r\in\mathbb C^{N_r\times1}\): received signal vector.
- \(\mathbf H\in\mathbb C^{N_r\times N_t}\): MIMO channel matrix.
- \(\mathbf a\in\mathbb C^{N_t\times1}\): transmitted symbol vector.
- \(\mathbf v\in\mathbb C^{N_r\times1}\): additive noise vector.

For \(N\) symbol intervals, the block model is

\[
\boxed{\mathbf R=\mathbf H\mathbf A+\mathbf V}
\]

with dimensions:

\[
\begin{aligned}
\mathbf R&\in\mathbb C^{N_r\times N}\\
\mathbf H&\in\mathbb C^{N_r\times N_t}\\
\mathbf A&\in\mathbb C^{N_t\times N}\\
\mathbf V&\in\mathbb C^{N_r\times N}.
\end{aligned}
\]

For the initial configuration:

\[
\mathbf H\in\mathbb C^{4\times4},
\qquad
\mathbf A\in\mathbb C^{4\times N},
\qquad
\mathbf R\in\mathbb C^{4\times N}.
\]

Each column of \(\mathbf A\) represents the symbols transmitted simultaneously from the four transmit antennas during one symbol interval.

### 2.3 System processing flow

```mermaid
flowchart TD
    A[Generate random information bits] --> B[QPSK modulation]
    B --> C[Transmitted symbol matrix A]
    D[Generate Rayleigh channel H] --> E[MIMO channel]
    C --> E
    F[Generate complex AWGN V] --> E
    E --> G[Received signal R = H A + V]
    G --> H[ZF / SIC / Ordered V-BLAST]
    H --> I[Estimated transmitted symbols]
    I --> J[QPSK demodulation]
    J --> K[Compare estimated bits with transmitted bits]
    K --> L[Calculate BER]
```

---

## 3. Transmitter Implementation

**File:** `transmitter.py`

The transmitter performs two operations:

1. Random binary information generation.
2. QPSK modulation.

### 3.1 Random information generation

The information bits are generated independently with equal probability:

\[
P(b=0)=P(b=1)=\frac12.
\]

For \(N_t\) transmit antennas and \(N\) QPSK symbols per antenna, the generated bit matrix is

\[
\mathbf B\in\{0,1\}^{N_t\times 2N}.
\]

Each QPSK symbol requires two information bits.

The implementation uses NumPy's random number generator:

```python
bits = rng.integers(
    0,
    2,
    size=(num_streams, 2 * num_symbols)
)
```

A seeded random number generator allows reproducible experiments.

### 3.2 QPSK modulation

QPSK uses four constellation points. The adopted Gray-coded mapping is:

| Input bits | QPSK symbol |
|---|---|
| 00 | \((1+j)/\sqrt{2}\) |
| 01 | \((1-j)/\sqrt{2}\) |
| 10 | \((-1+j)/\sqrt{2}\) |
| 11 | \((-1-j)/\sqrt{2}\) |

The modulated symbol is expressed as

\[
a=\frac{(1-2b_1)+j(1-2b_2)}{\sqrt2}.
\]

Here, \(b_1\) and \(b_2\) represent the two bits associated with one QPSK symbol.

The normalization factor ensures unit average symbol energy:

\[
E_s=E[|a|^2]=1.
\]

The transmitted symbol matrix has dimensions

\[
\mathbf A\in\mathbb C^{N_t\times N}.
\]

### 3.3 Transmitter functions

| Function | Purpose |
|---|---|
| `generate_bits()` | Generates random binary information for all transmit antennas. |
| `qpsk_modulator()` | Converts pairs of binary bits into normalized complex QPSK symbols. |

### 3.4 Transmitter verification

**Test file:** `test_transmitter.py`

The transmitter was verified using four tests:

1. All four QPSK bit combinations produce the correct constellation points.
2. Every QPSK symbol has unit energy.
3. The generated bit and symbol matrices have the expected dimensions.
4. The average energy of the generated symbol matrix is one.

**Test result: PASSED**

For four transmit antennas and 1,000 symbol intervals:

\[
\mathbf B:\ (4,2000)
\]

\[
\mathbf A:\ (4,1000)
\]

Measured average symbol energy:

\[
\boxed{E_s=1.0}
\]

---

## 4. MIMO Channel Implementation

**File:** `channel.py`

The channel module models independent Rayleigh flat fading and complex additive white Gaussian noise.

### 4.1 Rayleigh flat-fading channel

Each channel coefficient is modeled as a circularly symmetric complex Gaussian random variable:

\[
H_{ij}\sim\mathcal{CN}(0,1).
\]

It is generated as

\[
H_{ij}=\frac{X_{ij}+jY_{ij}}{\sqrt2}
\]

where

\[
X_{ij},Y_{ij}\sim\mathcal N(0,1)
\]

are independent real Gaussian random variables.

Therefore,

\[
E[|H_{ij}|^2]=1.
\]

The channel matrix is

\[
\mathbf H\in\mathbb C^{N_r\times N_t}.
\]

The implementation is:

```python
real_part = rng.standard_normal((num_rx, num_tx))
imag_part = rng.standard_normal((num_rx, num_tx))

H = (real_part + 1j * imag_part) / np.sqrt(2)
```

The channel is generated independently for each simulation trial. Within one block of transmitted symbols, the same channel matrix is used for all symbol intervals, representing quasi-static fading.

### 4.2 Complex AWGN generation

The received signal contains complex additive white Gaussian noise:

\[
V_{ij}\sim\mathcal{CN}(0,N_0).
\]

The noise is generated as

\[
V_{ij}=
\sqrt{\frac{N_0}{2}}
(V_I+jV_Q)
\]

where

\[
V_I,V_Q\sim\mathcal N(0,1).
\]

Consequently,

\[
E[|V_{ij}|^2]=N_0.
\]

The division by two inside the square root ensures that the real and imaginary noise components each have variance \(N_0/2\).

### 4.3 SNR and noise variance convention

The simulation defines SNR per transmitted stream as

\[
\mathrm{SNR}=\frac{E_s}{N_0}.
\]

Since the QPSK constellation is normalized,

\[
E_s=1.
\]

Therefore,

\[
\boxed{N_0=\frac{1}{10^{\mathrm{SNR}_{dB}/10}}}
\]

For example, at 10 dB:

\[
N_0=\frac{1}{10^{10/10}}=0.1.
\]

For QPSK, two bits are transmitted per symbol. Thus,

\[
E_b=\frac{E_s}{2}.
\]

The corresponding relationship is

\[
\boxed{
(E_b/N_0)_{dB}
=
(E_s/N_0)_{dB}-3.0103
}
\]

**Power convention:** Each transmit antenna uses unit average symbol energy. The transmitted vector is not scaled by \(1/\sqrt{N_t}\). Hence, the total average transmitted energy per channel use is \(N_t\).

### 4.4 Received signal generation

The received signal matrix is calculated using

\[
\boxed{\mathbf R=\mathbf H\mathbf A+\mathbf V}
\]

The corresponding Python operation is:

```python
R = H @ A + V
```

The `@` operator performs matrix multiplication.

### 4.5 Channel module functions

| Function | Purpose |
|---|---|
| `generate_rayleigh_channel()` | Generates the complex Rayleigh channel matrix. |
| `generate_awgn()` | Generates complex Gaussian noise with specified variance. |
| `generate_received_signal()` | Calculates the received MIMO signal. |

### 4.6 Channel verification

**Test file:** `test_channel.py`

The channel was tested using:

- \(N_t=4\)
- \(N_r=4\)
- \(N=100000\) symbol intervals
- SNR = 10 dB
- \(N_0=0.1\)

Measured results:

| Quantity | Measured value |
|---|---:|
| Channel matrix dimensions | (4, 4) |
| Channel average power | 0.9460765 |
| Noise matrix dimensions | (4, 100000) |
| Theoretical noise variance | 0.1 |
| Measured noise power | 0.0999445 |
| Received signal dimensions | (4, 100000) |
| Transmitted average symbol energy | 1.0 |

**Test result: PASSED**

The channel average power is a sample estimate based on only 16 channel coefficients, so it is not expected to equal exactly one in every realization.

The measured noise power is very close to the theoretical value of 0.1, confirming the noise generation and normalization.

---

## 5. Zero-Forcing Receiver

**File:** `receivers/zf.py`

### 5.1 Objective

The Zero-Forcing receiver estimates the transmitted symbols by suppressing the inter-stream interference introduced by the MIMO channel.

The received signal model is

\[
\mathbf R=\mathbf H\mathbf A+\mathbf V.
\]

The receiver knows the channel matrix \(\mathbf H\), corresponding to the assumption of perfect Channel State Information (CSI).

### 5.2 Mathematical formulation

The ZF estimate is obtained by multiplying the received signal by the Moore-Penrose pseudo-inverse of the channel matrix:

\[
\boxed{
\hat{\mathbf A}_{ZF}=\mathbf H^\dagger\mathbf R
}
\]

For a full-column-rank channel matrix with \(N_r\geq N_t\),

\[
\mathbf H^\dagger
=
(\mathbf H^H\mathbf H)^{-1}\mathbf H^H.
\]

Here:

- \(\mathbf H^\dagger\): Moore-Penrose pseudo-inverse.
- \(\mathbf H^H\): Hermitian transpose of the channel matrix.
- \(\hat{\mathbf A}_{ZF}\): estimated transmitted symbol matrix.

### 5.3 Derivation

Starting with

\[
\hat{\mathbf A}_{ZF}
=
\mathbf H^\dagger\mathbf R
\]

substitute the received signal model:

\[
\hat{\mathbf A}_{ZF}
=
\mathbf H^\dagger
(\mathbf H\mathbf A+\mathbf V).
\]

Expanding,

\[
\hat{\mathbf A}_{ZF}
=
\mathbf H^\dagger\mathbf H\mathbf A
+
\mathbf H^\dagger\mathbf V.
\]

For a full-column-rank channel,

\[
\mathbf H^\dagger\mathbf H=\mathbf I.
\]

Therefore,

\[
\boxed{
\hat{\mathbf A}_{ZF}
=
\mathbf A+\mathbf H^\dagger\mathbf V
}
\]

This expression shows that ZF eliminates inter-stream interference under the full-column-rank condition, but transforms the noise.

### 5.4 Noise amplification

The ZF receiver does not eliminate noise.

When the channel matrix is poorly conditioned, the pseudo-inverse can have large coefficients. Consequently, the noise term

\[
\mathbf H^\dagger\mathbf V
\]

can become significantly amplified.

This is one of the major limitations of ZF detection.

### 5.5 Python implementation

The implementation is contained in `receivers/zf.py`.

```python
H_pinv = np.linalg.pinv(H)
A_hat = H_pinv @ R
```

The function `zf_detect(H, R)` accepts:

- Channel matrix \(\mathbf H\) of dimensions \(N_r\times N_t\).
- Received matrix \(\mathbf R\) of dimensions \(N_r\times N\).

It returns:

\[
\hat{\mathbf A}_{ZF}
\in\mathbb C^{N_t\times N}.
\]

The implementation uses `np.linalg.pinv()` rather than explicitly computing a matrix inverse. This is numerically more robust and supports rectangular channel matrices.

### 5.6 ZF verification

**Test file:** `test_zf.py`

The first ZF test uses a noiseless channel:

\[
\mathbf V=\mathbf 0.
\]

Thus,

\[
\mathbf R=\mathbf H\mathbf A.
\]

For a full-column-rank channel,

\[
\hat{\mathbf A}_{ZF}
=
\mathbf H^\dagger\mathbf H\mathbf A
=
\mathbf A.
\]

The test configuration is:

| Parameter | Value |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Symbol intervals | 1,000 |
| Noise | Zero |
| Channel | Rayleigh flat fading |

Measured results:

| Quantity | Result |
|---|---:|
| Channel dimensions | (4, 4) |
| Received signal dimensions | (4, 1000) |
| Estimated symbol dimensions | (4, 1000) |
| Mean Squared Error | \(6.85446\times10^{-31}\) |

The Mean Squared Error is calculated as

\[
\mathrm{MSE}
=
\frac{1}{N_tN}
\sum_{i=1}^{N_t}
\sum_{k=1}^{N}
|A_{ik}-\hat A_{ik}|^2.
\]

**Test result: PASSED**

The measured MSE is effectively zero, confirming that the ZF receiver correctly recovers the transmitted symbols in the absence of noise.

**Note:** This test verifies the linear ZF estimation stage. QPSK hard-decision detection and BER evaluation will be implemented separately.

---

## 6. Current Project Architecture

The project currently contains the following implemented files:

```text
V-BLAST-MIMO-Receiver/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── transmitter.py
├── channel.py
│
├── test_transmitter.py
├── test_channel.py
├── test_zf.py
│
└── receivers/
    ├── __init__.py
    └── zf.py
```

### 6.1 Dependencies

The project uses:

- NumPy: matrix operations, random number generation, and numerical computations.
- Matplotlib: plotting and visualization.
- Pandas: organizing simulation results.

Dependencies are listed in `requirements.txt`.

Install them using:

```bash
python -m pip install -r requirements.txt
```

### 6.2 Running the current tests

Run each test independently from the project root:

```bash
python test_transmitter.py
python test_channel.py
python test_zf.py
```

All three tests have passed.

---

## 6. QPSK Hard-Decision Demodulation

**File:** `receivers/demodulator.py`

### 6.1 Objective

The ZF receiver estimates the transmitted complex symbols. However, the original information is binary.

Therefore, the estimated complex symbols must be converted back into binary information bits. This operation is called QPSK hard-decision demodulation.

### 6.2 Mathematical formulation

The estimated QPSK symbol is

\[
\hat a=\hat a_I+j\hat a_Q
\]

where \(\hat a_I\) and \(\hat a_Q\) are its real and imaginary components.

The first bit is estimated using the real component:

\[
\hat b_1=
\begin{cases}
0,&\operatorname{Re}(\hat a)\geq0\\
1,&\operatorname{Re}(\hat a)<0
\end{cases}
\]

The second bit is estimated using the imaginary component:

\[
\hat b_2=
\begin{cases}
0,&\operatorname{Im}(\hat a)\geq0\\
1,&\operatorname{Im}(\hat a)<0
\end{cases}
\]

The detector uses the real and imaginary axes as decision boundaries.

### 6.3 Detection process

| Real component | Imaginary component | Estimated bits |
|---|---|---|
| Positive | Positive | 00 |
| Positive | Negative | 01 |
| Negative | Positive | 10 |
| Negative | Negative | 11 |

For the adopted QPSK mapping, the signs of the real and imaginary components are sufficient to determine both bits.

### 6.4 Python implementation

The function `qpsk_demodulator()` accepts an estimated complex symbol matrix:

\[
\hat{\mathbf A}\in\mathbb C^{N_t\times N}.
\]

It produces an estimated binary matrix:

\[
\hat{\mathbf B}\in\{0,1\}^{N_t\times 2N}.
\]

The implementation performs two sign checks:

```python
b1 = (np.real(symbols) < 0).astype(int)
b2 = (np.imag(symbols) < 0).astype(int)
```

The two bit sequences are then interleaved to preserve the original bit ordering.

### 6.5 Verification

**Test file:** `test_demodulator.py`

The demodulator is verified using three tests:

1. Recovery of all four QPSK constellation combinations.
2. Correct hard decisions for symbols in all four quadrants.
3. Verification of matrix dimensions and recovery of randomly generated information bits.

**Test result:** Pending.



## 7. BER Calculation and Noisy ZF Evaluation

### 7.1 Objective

The objective is to evaluate the complete ZF receiver under noisy channel conditions by calculating the Bit Error Rate (BER).

The receiver processing chain is:

\[
\text{Bits}
\rightarrow
\text{QPSK Modulation}
\rightarrow
\text{MIMO Channel}
\rightarrow
\text{ZF Detection}
\rightarrow
\text{QPSK Demodulation}
\rightarrow
\text{BER}
\]

### 7.2 BER definition

The Bit Error Rate is defined as

\[
\boxed{
\mathrm{BER}
=
\frac{N_{\mathrm{error}}}{N_{\mathrm{total}}}
}
\]

where \(N_{\mathrm{error}}\) is the number of incorrectly detected bits and \(N_{\mathrm{total}}\) is the total number of transmitted bits.

For \(N_t\) transmit antennas and \(N\) QPSK symbols per antenna:

\[
N_{\mathrm{total}}=2N_tN.
\]

The number of bit errors is calculated by comparing the transmitted and detected binary matrices.

### 7.3 BER implementation

**File:** `evaluation/metrics.py`

The function `calculate_ber()`:

1. Checks that the transmitted and detected bit matrices have identical dimensions.
2. Verifies that the inputs contain only binary values.
3. Counts the positions at which the two matrices differ.
4. Divides the error count by the total number of bits.

The function is independent of the detection algorithm and can therefore be reused for all receivers.

### 7.4 Noisy ZF simulation

**File:** `test_zf_ber.py`

The complete ZF receiver is evaluated using multiple independent channel realizations.

For each block:

1. Generate random information bits.
2. Apply QPSK modulation.
3. Generate an independent Rayleigh channel.
4. Generate complex AWGN using the specified noise variance.
5. Calculate the received signal.
6. Perform ZF detection.
7. Apply QPSK hard-decision demodulation.
8. Count the bit errors.

The error counts are accumulated across all blocks.

The final BER is calculated using the total number of errors divided by the total number of transmitted bits.

### 7.5 Simulation configuration

| Parameter | Value |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| SNR | 10 dB |
| Noise variance | 0.1 |
| Blocks | 100 |
| Symbols per antenna per block | 1,000 |
| Total transmitted bits | 800,000 |

### 7.6 Verification

**Test files:**

- `test_metrics.py`
- `test_zf_ber.py`

The BER calculation is first tested using known bit sequences with zero and nonzero errors. The complete noisy ZF processing chain is then evaluated.

**Test result:** Pending.

### 7.6 Verification and measured results

**Test files:**

- `test_metrics.py`
- `test_zf_ber.py`

#### A. BER metric verification

Three tests were performed:

| Test | Expected result | Status |
|---|---:|---|
| Zero bit errors | BER = 0 | Passed |
| Two errors out of six bits | BER = 0.333333 | Passed |
| Dimension mismatch | ValueError | Passed |

#### B. Noisy ZF simulation

The complete ZF receiver was evaluated using 100 independent Rayleigh channel blocks.

**Measured results:**

| Parameter | Result |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| SNR | 10 dB |
| Noise variance | 0.1 |
| Number of blocks | 100 |
| Symbols per antenna per block | 1,000 |
| Total transmitted bits | 800,000 |
| Total bit errors | 30,746 |
| **Measured BER** | **0.0384325** |

The BER is calculated as

\[
\mathrm{BER}
=
\frac{30746}{800000}
=
\boxed{0.0384325}.
\]

The measured BER corresponds to approximately 3.84325% erroneous bits.

#### C. Interpretation

The noiseless ZF test demonstrated that the receiver can recover the transmitted symbols when the channel has full column rank and noise is absent.

Under noisy conditions, the ZF estimate becomes

\[
\hat{\mathbf A}_{ZF}
=
\mathbf A+\mathbf H^\dagger\mathbf V.
\]

Although ZF suppresses inter-stream interference, it can amplify noise, particularly when the channel matrix is poorly conditioned.

This explains the nonzero BER observed in the noisy simulation.

**Verification status: PASSED.**

The measured BER at 10 dB is the initial baseline for comparing the subsequent SIC and ordered V-BLAST receivers.


### 11.1 Noiseless Verification

The fixed-order ZF-SIC receiver was tested using:

- Transmit antennas: 4
- Receive antennas: 4
- Modulation: QPSK
- Symbols per antenna: 1000
- Channel: Rayleigh fading
- Noise: Zero (noiseless verification)

**Test results:**

| Test | Detection Order | MSE | Result |
|---|---|---:|---|
| Default order | [0, 1, 2, 3] | 0.0 | PASS |
| Custom order | [2, 0, 3, 1] | 0.0 | PASS |
| Invalid order | [0, 1, 2, 2] | N/A | PASS |

All fixed-order SIC tests passed.

The zero MSE confirms that the receiver correctly recovered every transmitted QPSK symbol for both valid detection orders.

**Limitation:** This test uses a noiseless channel. It verifies the detection and cancellation implementation but does not measure performance under noise or error propagation.


### 11.2 Noisy Channel Performance Evaluation

The fixed-order ZF-SIC receiver was evaluated under noisy Rayleigh flat-fading conditions and compared with the conventional ZF receiver.

**Simulation configuration:**

| Parameter | Value |
|---|---|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| Channel | Independent Rayleigh fading |
| Channel state information | Perfect CSI |
| SNR | 10 dB |
| Noise variance (N0) | 0.1 |
| Number of blocks | 100 |
| Symbols per antenna per block | 1000 |
| Total transmitted bits | 800,000 |
| Fixed detection order | [0, 1, 2, 3] |

**Measured results:**

| Metric | ZF | Fixed-order ZF-SIC |
|---|---:|---:|
| Total bit errors | 30,746 | 16,514 |
| BER | 0.0384325 | 0.0206425 |

The fixed-order ZF-SIC receiver achieved approximately **46.29% BER reduction** compared with conventional ZF.

Both receivers used identical transmitted bits, channel realizations and noise realizations in every simulation block.

**Observation:**

Successive interference cancellation improved detection performance by removing previously detected streams from the received signal. However, fixed-order SIC remains susceptible to error propagation when an early detection decision is incorrect.

These results establish the baseline for the ordered ZF-SIC (V-BLAST) receiver.


### 12.1 Noiseless Verification of Ordered ZF-SIC

The ordered ZF-SIC receiver was tested using a 4 × 4 Rayleigh fading channel and 1000 QPSK symbols per transmit antenna.

**Calculated V-BLAST detection order:**

[2, 3, 1, 0]

**Stage-by-stage verification:**

| Stage | Selected antenna | Greedy selection verified |
|---|---:|---|
| 1 | 2 | PASS |
| 2 | 3 | PASS |
| 3 | 1 | PASS |
| 4 | 0 | PASS |

**Test results:**

| Test | Result |
|---|---|
| Greedy detection-order verification | PASS |
| Noiseless symbol recovery | PASS |
| Invalid channel dimensions | PASS |
| Mean squared error | 0.0 |

All ordered V-BLAST tests passed.

The receiver dynamically selected the remaining stream with the minimum ZF noise-enhancement measure at every detection stage.

The detection order is channel-dependent and may change for different channel realizations.


### 12.2 Noisy Channel Performance Evaluation

The ordered ZF-SIC (V-BLAST) receiver was evaluated against conventional ZF and fixed-order ZF-SIC.

**Simulation configuration:**

| Parameter | Value |
|---|---|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| Channel | Independent Rayleigh flat fading |
| Channel state information | Perfect CSI |
| SNR | 10 dB |
| Noise variance | 0.1 |
| Number of blocks | 100 |
| Symbols per antenna per block | 1000 |
| Total transmitted bits | 800,000 |

All three receivers used identical transmitted bits, channel realizations and noise realizations.

**Measured BER results:**

| Receiver | Bit errors | BER |
|---|---:|---:|
| Conventional ZF | 30,746 | 0.0384325 |
| Fixed-order ZF-SIC | 16,514 | 0.0206425 |
| Ordered ZF-SIC (V-BLAST) | 8,099 | 0.01012375 |

**Relative BER improvement:**

- Fixed-order SIC over ZF: 46.29%
- Ordered SIC over ZF: 73.66%
- Ordered SIC over fixed-order SIC: 50.96%

**Observation:**

The ordered ZF-SIC receiver achieved the lowest BER among the three implemented receivers.

Adaptive detection ordering improves the reliability of successive interference cancellation by selecting the stream with minimum ZF noise enhancement at each detection stage.

These results demonstrate the performance advantage of ordered detection for the evaluated 4 × 4 QPSK Rayleigh fading system at 10 dB SNR.

Note: These are finite-simulation results and should not be interpreted as universal performance guarantees.


### 13. Reusable BER Simulation Framework

A reusable simulation framework was implemented to evaluate all three MIMO receivers under identical channel and noise conditions.

**Implemented functionality:**

- Generate QPSK information symbols.
- Generate independent Rayleigh fading channel realizations.
- Generate complex AWGN.
- Apply conventional ZF detection.
- Apply fixed-order ZF-SIC detection.
- Apply ordered ZF-SIC (V-BLAST) detection.
- Calculate BER for each receiver.

**Verification configuration:**

| Parameter | Value |
|---|---|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| SNR | 10 dB |
| Noise variance | 0.1 |
| Simulation blocks | 100 |
| Symbols per antenna per block | 1000 |
| Total transmitted bits | 800,000 |

**Verified results:**

| Receiver | Bit errors | BER |
|---|---:|---:|
| Conventional ZF | 30,746 | 0.0384325 |
| Fixed-order ZF-SIC | 16,514 | 0.0206425 |
| Ordered ZF-SIC | 8,099 | 0.01012375 |

All results matched the previously verified simulations.

The framework also successfully rejected an invalid antenna configuration.

**Status:** Reusable single-SNR BER simulation verified.



## 14. BER Versus SNR Performance Evaluation

### 14.1 Objective

The objective of this experiment is to compare the
bit error rate performance of three MIMO detection
algorithms over a range of signal-to-noise ratios.

The evaluated receivers are:

1. Conventional Zero-Forcing (ZF)
2. Fixed-order ZF-SIC
3. Ordered ZF-SIC (V-BLAST)

### 14.2 Simulation Configuration

| Parameter | Value |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| SNR range | 0 to 20 dB |
| SNR interval | 5 dB |
| Blocks per SNR | 100 |
| Symbols per stream per block | 1000 |
| Total bits per SNR | 800,000 |
| Channel estimation | Perfect CSI |
| Random seed | 42 |

### 14.3 Results

| SNR (dB) | ZF BER | Fixed SIC BER | Ordered SIC BER |
|---:|---:|---:|---:|
| 0 | 0.20449125 | 0.15174875 | 0.15071625 |
| 5 | 0.10025500 | 0.06246000 | 0.04596000 |
| 10 | 0.03843250 | 0.02064250 | 0.01012375 |
| 15 | 0.01420625 | 0.00756375 | 0.00276250 |
| 20 | 0.00458125 | 0.00226000 | 0.00063750 |

![ber vs snr](image.png)

### 14.4 Observations

- BER decreases with increasing SNR for all three receivers.
- Fixed-order ZF-SIC outperforms conventional ZF.
- Ordered ZF-SIC achieves the lowest BER at every tested SNR.
- Detection ordering improves the measured performance of SIC.

### 14.5 Generated Results

- `results/ber_vs_snr.png`: BER versus SNR comparison graph.
- `results/ber_vs_snr.csv`: Numerical simulation results.

The experiment uses identical transmitted bits, channel
realizations and underlying noise samples across SNR points
for reproducible comparisons.



Receiver execution time
![alt text](<Receiver execution time.png>)

BER versus receiver processing cost
![alt text](<BER versus receiver processing cost.png>)



## 15. Computational Complexity and Runtime Analysis

### 15.1 Objective

This experiment compares the computational cost of:

1. Conventional ZF
2. Fixed-order ZF-SIC
3. Ordered ZF-SIC (V-BLAST)

The objective is to understand the trade-off between
detection performance and computational complexity.

### 15.2 Benchmark Configuration

| Parameter | Value |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| SNR | 10 dB |
| Blocks | 100 |
| Symbols per stream per block | 1000 |
| Benchmark repetitions | 3 |
| Timing statistic | Median |

Channel and received-signal generation are excluded
from the measured receiver execution time.

### 15.3 Measured Execution Time

| Receiver | Median time (s) | Time per block (ms) |
|---|---:|---:|
| Conventional ZF | 0.012495 | 0.124946 |
| Fixed-order ZF-SIC | 0.109428 | 1.094278 |
| Ordered ZF-SIC | 0.227648 | 2.276476 |

### 15.4 Relative Execution Time

Taking conventional ZF as the reference:

| Receiver | Relative execution time |
|---|---:|
| ZF | 1.00x |
| Fixed SIC | 8.76x |
| Ordered SIC | 18.22x |

The ordered receiver requires approximately 2.08 times
the measured execution time of fixed-order SIC.

### 15.5 Theoretical Complexity

Let:

- Nt = number of transmit antennas
- Nr = number of receive antennas
- Ns = number of symbol intervals per block

Assume Nr >= Nt.

**Conventional ZF**

The pseudo-inverse calculation costs O(Nr Nt^2).
The signal estimation matrix multiplication costs
O(Nt Nr Ns).

Therefore:

C_ZF = O(Nr Nt^2 + Nt Nr Ns)

**Fixed-order ZF-SIC**

The receiver computes successive pseudo-inverses
for the remaining channel matrices.

The total pseudo-inverse cost is:

O(Nr sum(k^2)), for k = 1 to Nt

Therefore:

C_Fixed_SIC = O(Nr Nt^3 + Nr Ns Nt^2)

**Ordered ZF-SIC**

The current implementation calculates successive
pseudo-inverses once for ordering and again during
detection.

Therefore:

C_Ordered = O(2 Nr Nt^3 + Nr Ns Nt^2)

The additional factor represents the extra ordering
pass in the current implementation.

### 15.6 Performance and Complexity Trade-off

At 10 dB SNR:

| Receiver | BER | Relative execution time |
|---|---:|---:|
| ZF | 0.0384325 | 1.00x |
| Fixed SIC | 0.0206425 | 8.76x |
| Ordered SIC | 0.01012375 | 18.22x |

Conventional ZF offers the lowest computational cost.
Ordered ZF-SIC provides the best measured BER but
requires additional processing.

The appropriate receiver therefore depends on the
required balance between reliability and computational
efficiency.

### 15.7 Limitations

Execution-time measurements depend on hardware,
software libraries and system load.

The benchmark uses three repetitions and should be
treated as an initial experimental measurement rather
than a universal timing result.


## SIC Error Propagation Analysis

### 1. Objective

Successive Interference Cancellation (SIC) detects one transmit stream at a time and subtracts its estimated contribution from the received signal.

If a detected symbol is incorrect, the cancellation operation introduces residual interference. This interference can affect the detection of subsequent streams.

The objective of this experiment is to:

- Demonstrate SIC error propagation using a controlled noiseless example.
- Statistically measure error propagation across detection stages.
- Compare fixed-order ZF-SIC and ordered ZF-SIC (V-BLAST).

### 2. Mathematical Explanation

The received signal is

\[
\mathbf r=\sum_{j=1}^{N_t}\mathbf h_j a_j+\mathbf v.
\]

After detecting stream \(i\), SIC performs

\[
\mathbf r_{\mathrm{new}}
=\mathbf r-\mathbf h_i\hat a_i.
\]

Substituting the received signal model:

\[
\mathbf r_{\mathrm{new}}
=
\sum_{j\ne i}\mathbf h_j a_j
+\mathbf v
+\mathbf h_i(a_i-\hat a_i).
\]

The additional term

\[
\boxed{\mathbf h_i(a_i-\hat a_i)}
\]

represents residual interference caused by an incorrect symbol decision.

If the decision is correct, this term is zero. Otherwise, the residual interference may corrupt subsequent detection stages.

### 3. Controlled Experiment

A deterministic, full-rank \(4\times4\) channel was constructed with highly correlated first and second columns.

The first antenna's QPSK decision was deliberately changed to an incorrect constellation point before cancellation.

Results:

| Measurement | Correct cancellation | Incorrect cancellation |
|---|---:|---:|
| Downstream bit errors | 0 | 1 |
| Antenna 1 estimated real part | +0.7071 | -0.6931 |
| Residual interference norm | 0 | 1.4142 |

The incorrect cancellation caused the first bit of antenna 1 to be detected incorrectly.

This verifies that error propagation can occur even without AWGN.

### 4. Statistical Experiment

A second experiment compared ordinary SIC against a genie-aided reference.

**Actual SIC:** Cancels the detected QPSK symbols.

**Genie-aided SIC:** Cancels the actual transmitted symbols, preventing previous detection errors from contaminating subsequent stages.

The experiment used:

| Parameter | Value |
|---|---:|
| Transmit antennas | 4 |
| Receive antennas | 4 |
| Modulation | QPSK |
| Channel | Independent Rayleigh fading |
| Channel knowledge | Perfect CSI |
| SNR | 10 dB |
| Blocks | 100 |
| Symbols per antenna per block | 1,000 |
| Symbol intervals | 100,000 |
| Random seed | 42 |

Both receivers used the same transmitted data, channel, and noise realization in each block.

### 5. Stage-wise Detection Errors

| Stage | Fixed SIC | Ordered V-BLAST |
|---:|---:|---:|
| 1 | 6,669 | 2,341 |
| 2 | 3,864 | 1,979 |
| 3 | 2,308 | 1,572 |
| 4 | 2,086 | 1,231 |
| **Total** | **14,927** | **7,123** |

Ordered V-BLAST produced approximately 52.3% fewer symbol errors across all detection stages.

At the first stage, it produced approximately 64.9% fewer errors.

### 6. Propagation-associated Errors

A downstream error was counted when:

1. An earlier actual SIC decision was incorrect.
2. The actual receiver made an incorrect decision at the current stage.
3. The genie-aided receiver correctly detected that symbol.

| Stage | Fixed SIC | Ordered V-BLAST |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 2,918 | 1,472 |
| 3 | 2,228 | 1,478 |
| 4 | 2,086 | 1,175 |
| **Total** | **7,232** | **4,125** |

Ordered V-BLAST produced approximately 43.0% fewer propagation-associated errors.

### 7. Conditional Propagation Rate

The conditional propagation rate is defined as

\[
P_{\mathrm{prop}}=
\frac{\text{Propagation-associated symbol errors}}
{\text{Symbol intervals with previous errors}}.
\]

The measured rates were:

| Stage | Fixed SIC | Ordered V-BLAST |
|---:|---:|---:|
| 2 | 43.75% | 62.88% |
| 3 | 29.35% | 52.32% |
| 4 | 27.19% | 40.25% |

Although ordered V-BLAST produced fewer initial errors and fewer total propagation-associated errors, its conditional propagation rates were higher in this experiment.

This demonstrates an important distinction: ordering reduces the probability of an early detection error, but it does not guarantee that an error, once made, will have a smaller downstream effect.

The conditional rates also depend on the different detection orders and channel geometries encountered by the two receivers.

### 8. Conclusions

The experiment establishes that:

1. Incorrect SIC decisions introduce residual interference.
2. Residual interference can cause subsequent detection errors.
3. Ordered V-BLAST reduces initial detection errors through greedy minimum-noise-enhancement ordering.
4. Ordered V-BLAST reduces the total number of propagation-associated errors in this simulation.
5. Optimal ordering does not eliminate error propagation.

The results demonstrate why detection ordering is an important component of practical V-BLAST receivers.

## 16. Final Performance Evaluation and Project Conclusions

### 16.1 Complete Simulation Configuration

The complete evaluation was performed using the following configuration:

| Parameter | Value |
|---|---|
| Transmit antennas (\(N_t\)) | 4 |
| Receive antennas (\(N_r\)) | 4 |
| Modulation | QPSK |
| Channel | Independent Rayleigh flat fading |
| Channel state information | Perfect CSI |
| Noise | Complex AWGN |
| Symbols per block per antenna | 1,000 |
| Number of blocks | 100 |
| Total transmitted bits per SNR | 800,000 |
| SNR range | 0, 5, 10, 15, 20 dB |
| Random seed | 42 |

All three receivers were evaluated using the same transmitted data, channel realizations and noise realizations within each simulation block.

### 16.2 BER Performance Results

The following table presents the measured BER for all three receivers.

| SNR (dB) | Conventional ZF | Fixed-order ZF-SIC | Ordered ZF-SIC |
|---:|---:|---:|---:|
| 0 | 0.20449125 | 0.15174875 | 0.15071625 |
| 5 | 0.10025500 | 0.06246000 | 0.04596000 |
| 10 | 0.03843250 | 0.02064250 | 0.01012375 |
| 15 | 0.01420625 | 0.00756375 | 0.00276250 |
| 20 | 0.00458125 | 0.00226000 | 0.00063750 |

**Observation:**

- BER decreases as SNR increases for all three receivers.
- Fixed-order SIC improves performance compared with conventional ZF.
- Ordered ZF-SIC provides the lowest BER across all tested SNR values.
- The performance improvement becomes particularly noticeable at moderate and high SNR values.

At 10 dB SNR, the measured results are:

| Receiver | Bit errors | BER |
|---|---:|---:|
| Conventional ZF | 30,746 | 0.03843250 |
| Fixed-order ZF-SIC | 16,514 | 0.02064250 |
| Ordered ZF-SIC | 8,099 | 0.01012375 |

The relative BER reduction is calculated as

\[
\text{BER Reduction} =
\frac{\text{BER}_{\text{ZF}}-\text{BER}_{\text{proposed}}}
{\text{BER}_{\text{ZF}}}\times100.
\]

Therefore:

- Fixed-order SIC reduces BER by approximately **46.29%** compared with conventional ZF.
- Ordered ZF-SIC reduces BER by approximately **73.66%** compared with conventional ZF.
- Ordered ZF-SIC reduces BER by approximately **50.96%** compared with fixed-order SIC.

### 16.3 Computational Runtime Results

Receiver execution time was measured over 100 blocks and three benchmark repetitions. The input data generation was excluded from the timed receiver-processing section.

| Receiver | Median time (s) | Average time per block (ms) | Relative runtime |
|---|---:|---:|---:|
| Conventional ZF | 0.013387 | 0.133867 | 1.00× |
| Fixed-order ZF-SIC | 0.128544 | 1.285442 | 9.60× |
| Ordered ZF-SIC | 0.100931 | 1.009315 | 7.54× |

**Observation:**

- Conventional ZF has the lowest computational runtime.
- Both SIC receivers require additional processing because they repeatedly estimate, detect and cancel transmitted streams.
- In this benchmark, Ordered ZF-SIC was faster than Fixed-order SIC.
- Although both SIC methods have the same asymptotic complexity, measured runtime depends on implementation details and the execution environment.

The measured runtime values are specific to the system on which the experiment was executed.

### 16.4 SIC Error Propagation Analysis

To investigate error propagation, the actual SIC receiver was compared with an oracle-aided receiver.

The actual receiver cancels previously detected symbols, whereas the oracle-aided receiver cancels the corresponding transmitted symbols. This comparison helps identify errors associated with incorrect interference cancellation.

At 10 dB SNR, the experiment produced the following results:

| Receiver | Stage 1 errors | Stage 2 errors | Stage 3 errors | Stage 4 errors | Total |
|---|---:|---:|---:|---:|---:|
| Fixed SIC | 6,669 | 3,864 | 2,308 | 2,086 | 14,927 |
| Ordered V-BLAST | 2,341 | 1,979 | 1,572 | 1,231 | 7,123 |

The total number of propagated symbol errors was:

| Receiver | Propagated symbol errors |
|---|---:|
| Fixed SIC | 7,232 |
| Ordered V-BLAST | 4,125 |

**Observation:**

- Ordered V-BLAST produces fewer first-stage detection errors in this experiment.
- It also produces fewer total detection errors across all four stages.
- The experiment demonstrates how an incorrect symbol decision can introduce residual interference during cancellation and affect subsequent detection stages.

An important distinction is that the conditional propagation rate is not necessarily lower for Ordered V-BLAST. For example, at stage 2, it is approximately 62.88% for Ordered V-BLAST and 43.75% for Fixed SIC. Thus, the observed reduction in total propagated errors is associated with fewer preceding errors, not a demonstrated reduction in conditional propagation probability.

### 16.5 Final Project Conclusions

This project implemented and evaluated three MIMO detection techniques:

1. Conventional Zero-Forcing (ZF).
2. Fixed-order Zero-Forcing Successive Interference Cancellation (ZF-SIC).
3. Ordered Zero-Forcing SIC (V-BLAST).

The simulation results demonstrate that:

1. **ZF provides a simple baseline:** It removes inter-stream interference through linear detection but does not perform successive cancellation.
2. **SIC improves detection performance:** Detecting and cancelling previously estimated streams improves BER compared with conventional ZF.
3. **Detection ordering matters:** The greedy ordering strategy used in V-BLAST selects streams based on their post-detection noise variance and provides better BER performance than the tested fixed-order SIC implementation.
4. **Performance comes with computational cost:** SIC requires more receiver processing than conventional ZF.
5. **Error propagation is an important limitation:** Incorrect hard decisions can leave residual interference and affect subsequent detection stages.

For the tested 4×4 QPSK system at 10 dB SNR, Ordered V-BLAST achieved a BER of 0.01012375, compared with 0.03843250 for conventional ZF.

Overall, the project demonstrates the implementation, operation and performance trade-offs of linear ZF detection and successive interference cancellation in a Rayleigh-fading MIMO system.

### 16.6 Generated Evaluation Files

The complete evaluation pipeline generates the following files:

| File | Description |
|---|---|
| `results/ber_vs_snr.csv` | BER values for all receivers across the SNR range |
| `results/ber_vs_snr.png` | BER versus SNR comparison |
| `results/runtime_comparison.csv` | Receiver execution-time measurements |
| `results/runtime_comparison.png` | Runtime comparison graph |
| `results/error_propagation.csv` | Stage-wise SIC error propagation statistics |
| `results/error_propagation.png` | Error propagation comparison graph |

All evaluations can be executed using:

```bash
python main.py
```

The script runs the BER simulation, runtime benchmark and error propagation experiment, and saves the corresponding results and plots.






