# V-BLAST-MIMO-Receiver

python -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip


# V-BLAST MIMO Receiver
## Project Interview Preparation Notes

# PART 1: PROJECT FUNDAMENTALS AND TRANSMITTER

## 1. Project Overview

**Project:** V-BLAST MIMO Receiver

**Programming Language:** Python

**Libraries:** NumPy, Matplotlib, Pandas

**System Configuration:** 4 Transmit × 4 Receive Antennas

**Modulation:** QPSK

**Channel Model:** Rayleigh Fading

**Noise Model:** AWGN

**Detection Algorithms:**
1. Zero-Forcing (ZF)
2. Fixed-Order Successive Interference Cancellation (SIC)
3. Ordered Zero-Forcing SIC (V-BLAST)

### Objective

The main objective of this project is to implement and compare different MIMO receiver detection algorithms.

When multiple antennas transmit different data streams simultaneously, their signals interfere with each other during wireless transmission.

The receiver must separate these mixed signals and recover the original transmitted information.

This project compares three detection techniques to determine which provides better Bit Error Rate (BER) performance.

---

# 2. What is MIMO?

MIMO stands for Multiple Input Multiple Output.

It is a wireless communication technique that uses multiple transmitting and receiving antennas.

### Traditional Communication

- One transmitting antenna.
- One receiving antenna.
- One data stream.

### MIMO Communication

- Multiple transmitting antennas.
- Multiple receiving antennas.
- Multiple independent data streams transmitted simultaneously.

### Advantages of MIMO

1. Higher data transmission rates.
2. Better spectral efficiency.
3. Improved communication capacity.
4. Better utilization of available bandwidth.

### Problem with MIMO

When multiple antennas transmit simultaneously, their signals mix together at the receiving antennas.

This creates inter-stream interference.

The receiver must separate these signals to recover the original data.

V-BLAST is one technique used to solve this problem.

---

# 3. What is V-BLAST?

V-BLAST stands for Vertical Bell Laboratories Layered Space-Time.

It is a MIMO detection technique based on Successive Interference Cancellation (SIC).

Instead of detecting all transmitted signals simultaneously, V-BLAST detects one signal at a time.

### Working Principle

1. Select one transmitting stream for detection.
2. Estimate its transmitted symbol.
3. Make a decision about the detected symbol.
4. Reconstruct its contribution to the received signal.
5. Subtract the reconstructed contribution.
6. Detect the remaining streams.
7. Repeat until all streams are recovered.

### What is Successive Interference Cancellation?

It is a technique where the receiver detects one signal, reconstructs its contribution and subtracts it from the received signal before detecting the remaining signals.

### Why is Detection Ordering Important?

Not all transmitting streams experience the same channel conditions.

Some streams are easier to detect than others.

Ordered V-BLAST selects the stream with the lowest expected ZF noise enhancement first.

This generally improves detection reliability.

---

# 4. Mathematical Model of MIMO

The most important equation in this project is:

R = HA + V

Where:

| Symbol | Meaning |
|---|---|
| R | Received signal matrix |
| H | Channel matrix |
| A | Transmitted signal matrix |
| V | Noise matrix |

For a 4×4 MIMO system:

- H has dimensions 4 × 4.
- A has dimensions 4 × N.
- V has dimensions 4 × N.
- R has dimensions 4 × N.

Here, N represents the number of symbol intervals.

### Understanding the Equation

R = HA + V

- H represents the effect of the wireless channel.
- A represents the transmitted symbols.
- HA represents transmitted signals after passing through the channel.
- V represents the noise added during transmission.
- R represents the final received signal.

For the first receiving antenna:

r1 = h11*a1 + h12*a2 + h13*a3 + h14*a4 + v1

Therefore, each receiving antenna gets a mixture of signals from all transmitting antennas.

---

# 5. Complete Project Workflow

The complete processing pipeline is:

1. Random bit generation.
2. QPSK modulation.
3. Rayleigh fading channel generation.
4. AWGN noise generation.
5. MIMO signal transmission.
6. Receiver detection.
7. QPSK demodulation.
8. BER calculation.
9. Performance comparison.

---

# 6. Step 1: Random Bit Generation

### Objective

Generate random binary information that will be transmitted through the four antennas.

**Library:** NumPy

**Function:** `rng.integers()`

### Python Implementation

```python
import numpy as np

rng = np.random.default_rng(42)

num_bits = 10000

bits = rng.integers(0, 2, num_bits)
```

This generates random binary values containing either 0 or 1.

### Example Output

```python
bits = [
    1, 0, 0, 1,
    1, 1, 0, 0,
    1, 0, 1, 1,
    0, 0, 1, 0
]
```

The generated bits are divided among four transmitting antennas.

```python
bits = bits.reshape(4, -1)
```

Conceptually:

```text
Antenna 1: 1 0 0 1 1 1 0 0
Antenna 2: 1 0 1 1 0 0 1 0
Antenna 3: 0 1 1 0 1 0 0 1
Antenna 4: 1 1 0 0 1 0 1 1
```

Each antenna transmits its own independent binary stream.

### Important NumPy Functions

| Function | Purpose |
|---|---|
| `np.random.default_rng()` | Creates a random number generator |
| `rng.integers(0, 2, size)` | Generates random binary values |
| `reshape()` | Changes array dimensions |

### Interview Questions

**Q1. How did you generate random bits?**

Using NumPy's `rng.integers(0, 2, num_bits)` function, which generates random binary values.

**Q2. Why do we use random bits?**

To simulate independent digital information being transmitted through multiple antennas.

**Q3. What is the purpose of reshape()?**

It changes the dimensions of an array without changing its underlying data.

**Q4. What is NumPy?**

NumPy is a Python library used for numerical computation, array manipulation and mathematical operations.

---

# 7. Step 2: QPSK Modulation

### What is Modulation?

Modulation converts binary information into symbols suitable for transmission over a communication channel.

This project uses QPSK.

QPSK stands for Quadrature Phase Shift Keying.

It represents two bits using one complex-valued symbol.

### QPSK Mapping

| Input Bits | Complex Symbol |
|---|---|
| 00 | (1+j)/√2 |
| 01 | (1-j)/√2 |
| 10 | (-1+j)/√2 |
| 11 | (-1-j)/√2 |

### What is a Complex Number?

A complex number has two components:

z = a + jb

Where:

- a = Real component.
- b = Imaginary component.
- j = Imaginary unit.
- j² = -1.

In Python:

```python
z = 1 + 2j

real = np.real(z)
imag = np.imag(z)
```

### Why Do We Use Complex Numbers?

Wireless communication systems represent signals using:

1. In-phase (I) component.
2. Quadrature (Q) component.

Complex numbers represent both components together.

### Why Divide by √2?

The normalization factor:

1/√2

ensures that every QPSK symbol has unit energy.

Es = 1

### Python Implementation Example

```python
mapping = {
    (0, 0): (1 + 1j) / np.sqrt(2),
    (0, 1): (1 - 1j) / np.sqrt(2),
    (1, 0): (-1 + 1j) / np.sqrt(2),
    (1, 1): (-1 - 1j) / np.sqrt(2)
}

pairs = bits.reshape(-1, 2)

symbols = np.array([
    mapping[tuple(pair)]
    for pair in pairs
])
```

### Example

Input:

```text
00 01 10 11
```

Output:

```text
0.707 + 0.707j
0.707 - 0.707j
-0.707 + 0.707j
-0.707 - 0.707j
```

These complex symbols are transmitted through the wireless channel.

### Important NumPy Functions

| Function | Purpose |
|---|---|
| `np.sqrt()` | Calculates square root |
| `np.array()` | Creates NumPy arrays |
| `np.real()` | Extracts real component |
| `np.imag()` | Extracts imaginary component |
| `reshape()` | Groups bits into pairs |

### Interview Questions

**Q5. What is QPSK?**

QPSK is a digital modulation technique that represents two bits using one complex symbol.

**Q6. How many symbols are available in QPSK?**

Four symbols, representing four possible combinations of two bits.

**Q7. Why do we use complex numbers in QPSK?**

They represent the in-phase and quadrature components of a signal.

**Q8. What does 1j mean in Python?**

It represents the imaginary unit, where j² = -1.

**Q9. Why do we divide QPSK symbols by √2?**

To normalize their energy so that each symbol has unit energy.

**Q10. How many bits are represented by one QPSK symbol?**

Two bits.

**Q11. What is the difference between modulation and demodulation?**

Modulation converts bits into symbols for transmission. Demodulation converts received symbols back into bits.

---

# END OF PART 1

**Topics covered:**
- Project overview
- MIMO fundamentals
- V-BLAST fundamentals
- MIMO mathematical model
- Random bit generation
- QPSK modulation
- Python functions and interview questions


# V-BLAST MIMO Receiver
## Project Interview Preparation Notes

# PART 2: CHANNEL MODELLING AND RECEIVER DETECTION

# 8. Step 3: Rayleigh Fading Channel

## What is Fading?

In wireless communication, signals travel through different paths due to reflections from buildings, vehicles and other objects.

Multiple copies of the same signal may reach the receiver.

These signals combine and cause variations in signal amplitude and phase.

This phenomenon is called multipath fading.

## What is Rayleigh Fading?

Rayleigh fading is a statistical model used to represent multipath wireless channels when there is no dominant direct line-of-sight component.

## Channel Matrix

The wireless channel is represented using a complex matrix H.

For a 4×4 MIMO system:

H =

[ h11  h12  h13  h14 ]

[ h21  h22  h23  h24 ]

[ h31  h32  h33  h34 ]

[ h41  h42  h43  h44 ]

Each element represents the channel between one transmitting antenna and one receiving antenna.

For example:

- h11: Channel from transmitting antenna 1 to receiving antenna 1.
- h12: Channel from transmitting antenna 2 to receiving antenna 1.
- h21: Channel from transmitting antenna 1 to receiving antenna 2.

There are 16 channel coefficients in a 4×4 MIMO system.

## Python Implementation

```python
real_part = rng.standard_normal((4, 4))

imag_part = rng.standard_normal((4, 4))

H = (real_part + 1j * imag_part) / np.sqrt(2)
```

## Explanation

**1. rng.standard_normal((4,4))**

Generates a 4×4 matrix containing random Gaussian values.

**2. 1j**

Represents the imaginary unit.

**3. real_part + 1j * imag_part**

Combines the real and imaginary components to create complex channel coefficients.

**4. np.sqrt(2)**

Normalizes the channel coefficients so that their average power is one.

Mathematically:

H = (X + jY) / √2

Where:

- X = Real Gaussian random matrix.
- Y = Imaginary Gaussian random matrix.
- Both have mean 0 and variance 1.

Each complex channel coefficient has unit average power.

## Important NumPy Functions

| Function | Purpose |
|---|---|
| `rng.standard_normal()` | Generates Gaussian random values |
| `np.sqrt()` | Calculates square root |
| `np.random.default_rng()` | Creates a random generator |

## Interview Questions

**Q1. What is Rayleigh fading?**

It is a statistical model that represents multipath fading when there is no dominant line-of-sight signal.

**Q2. Why do we use complex numbers in the channel matrix?**

Because wireless channel coefficients affect both the amplitude and phase of transmitted signals.

**Q3. Why is the channel matrix 4×4?**

Because the system has four transmitting antennas and four receiving antennas.

**Q4. What does each element of H represent?**

It represents the channel coefficient between a particular transmitting antenna and receiving antenna.

**Q5. Why do we divide the channel matrix by √2?**

To ensure that each complex channel coefficient has unit average power.

---

# 9. Step 4: AWGN Noise Generation

## What is AWGN?

AWGN stands for Additive White Gaussian Noise.

It represents unwanted random noise present in a communication channel.

Noise affects the received signal and makes detection difficult.

### Meaning of AWGN

- Additive: Noise is added to the transmitted signal.
- White: Noise has constant power spectral density over the modeled bandwidth.
- Gaussian: Noise follows a Gaussian probability distribution.

## Python Implementation

```python
noise_real = rng.standard_normal((4, N))

noise_imag = rng.standard_normal((4, N))

N0 = 0.1

V = np.sqrt(N0 / 2) * (
    noise_real + 1j * noise_imag
)
```

## Understanding the Formula

V = √(N0/2) × (X + jY)

Where:

- X = Random real Gaussian noise.
- Y = Random imaginary Gaussian noise.
- N0 = Total complex noise variance.

### Why Divide by 2?

Complex noise contains two independent components:

1. Real component.
2. Imaginary component.

Each component receives half of the total noise variance.

Therefore:

Real noise variance = N0/2

Imaginary noise variance = N0/2

## What is SNR?

SNR stands for Signal-to-Noise Ratio.

It measures the signal power relative to noise power.

SNR(dB) = 10 log10(Psignal / Pnoise)

Higher SNR means less noise relative to the signal.

Lower SNR means more noise relative to the signal.

### Relationship Between SNR and Noise Variance

For unit average symbol energy and the corresponding normalized noise convention:

N0 = 10^(-SNR(dB)/10)

Example:

| SNR | Noise Variance |
|---|---:|
| 0 dB | 1 |
| 5 dB | 0.3162 |
| 10 dB | 0.1 |
| 15 dB | 0.0316 |
| 20 dB | 0.01 |

Note: The exact relationship depends on whether SNR is defined per symbol, per bit or per receive antenna. Always maintain consistent normalization.

## Interview Questions

**Q6. What is AWGN?**

It is a mathematical model of random noise added to a communication signal.

**Q7. Why do we use Gaussian noise?**

Many physical noise sources can be approximated by Gaussian distributions under suitable assumptions.

**Q8. Why do we generate real and imaginary noise separately?**

Because complex baseband noise has independent real and imaginary Gaussian components.

**Q9. Why do we divide by √2?**

To distribute the total complex noise variance equally between the real and imaginary components.

**Q10. What happens when SNR increases?**

Noise becomes less significant relative to the signal, making detection easier.

**Q11. What happens when SNR decreases?**

Noise becomes more significant and the probability of bit errors increases.

---

# 10. Step 5: MIMO Signal Transmission

This is where the actual wireless transmission is mathematically simulated.

## Main Equation

R = HA + V

Where:

- R = Received signal.
- H = Channel matrix.
- A = Transmitted signal matrix.
- V = Noise matrix.

## Matrix Dimensions

For a 4×4 MIMO system:

| Matrix | Dimensions |
|---|---|
| H | 4 × 4 |
| A | 4 × N |
| V | 4 × N |
| R | 4 × N |

Here, N represents the number of symbol intervals.

## Python Implementation

```python
R = H @ A + V
```

The `@` operator performs matrix multiplication.

## What Actually Happens?

Suppose four transmitting antennas send four different symbols at the same time.

Each receiving antenna receives a combination of all four transmitted signals.

For receiving antenna 1:

r1 = h11*a1 + h12*a2 + h13*a3 + h14*a4 + v1

For receiving antenna 2:

r2 = h21*a1 + h22*a2 + h23*a3 + h24*a4 + v2

This continues for all four receiving antennas.

Therefore, the receiver gets four mixed signals.

Its job is to separate them and recover the original transmitted symbols.

## Understanding the Python Operator

```python
R = H @ A + V
```

- `H @ A` applies the wireless channel to the transmitted symbols.
- `+ V` adds the noise.
- `R` stores the received signal.

## Example of the Complete Transmission

```text
TRANSMITTER

Antenna 1 → Symbol a1
Antenna 2 → Symbol a2
Antenna 3 → Symbol a3
Antenna 4 → Symbol a4

             ↓

       CHANNEL MATRIX H

             ↓

       ADD NOISE V

             ↓

RECEIVER

r1 = Mixed signal at receiver 1
r2 = Mixed signal at receiver 2
r3 = Mixed signal at receiver 3
r4 = Mixed signal at receiver 4
```

## Interview Questions

**Q12. What is the main MIMO transmission equation?**

R = HA + V.

**Q13. What does H @ A represent?**

It represents the transmitted signals after passing through the wireless channel.

**Q14. Why do we add noise?**

To simulate real-world communication conditions where received signals are affected by noise.

**Q15. Why does each receiving antenna get a mixture of signals?**

Because signals from all transmitting antennas propagate through the wireless channel and reach the receiving antennas.

**Q16. What does the @ operator do in Python?**

It performs matrix multiplication.

---

# 11. Step 6: Receiver Detection Algorithms

The receiver gets mixed signals.

It must separate them and estimate the original transmitted symbols.

This project compares three algorithms:

1. Zero-Forcing (ZF).
2. Fixed-Order SIC.
3. Ordered ZF-SIC (V-BLAST).

---

# 11.1 Zero-Forcing (ZF)

## What is ZF?

Zero-Forcing is a linear detection technique that attempts to remove inter-stream interference using the pseudo-inverse of the channel matrix.

### Main Equation

A_hat = H† R

Where:

- H† = Moore-Penrose pseudo-inverse.
- R = Received signal.
- A_hat = Estimated transmitted signal.

### Python Implementation

```python
H_pinv = np.linalg.pinv(H)

A_hat = H_pinv @ R
```

### Important NumPy Function

`np.linalg.pinv()`

It calculates the Moore-Penrose pseudo-inverse.

## Why Do We Use Pseudo-Inverse?

The channel matrix mixes the transmitted signals.

The pseudo-inverse helps reverse this mixing and estimate the original transmitted signals.

For a square, full-rank channel matrix:

H† = H⁻¹

For a general matrix, the pseudo-inverse is more flexible than the ordinary inverse.

## How Does ZF Work?

1. Receive the mixed signal R.
2. Calculate the pseudo-inverse of H.
3. Multiply the pseudo-inverse by R.
4. Obtain estimated transmitted symbols.

Mathematically:

A_hat = H†R

If the channel matrix is invertible and there is no noise:

A_hat = H⁻¹HA

A_hat = A

Thus, the original transmitted symbols can be recovered.

## Disadvantage of ZF

ZF can amplify noise, especially when the channel matrix is poorly conditioned.

This is why its performance may be poor under certain channel conditions.

## Interview Questions

**Q17. What is Zero-Forcing?**

It is a linear detection algorithm that uses the channel matrix pseudo-inverse to separate transmitted signals.

**Q18. Which NumPy function calculates the pseudo-inverse?**

`np.linalg.pinv()`.

**Q19. Why do we use a pseudo-inverse instead of an ordinary inverse?**

It can handle non-square and rank-deficient matrices where an ordinary inverse may not exist.

**Q20. What is the main disadvantage of ZF?**

It can amplify noise when the channel matrix is poorly conditioned.

**Q21. Does ZF use successive interference cancellation?**

No. ZF estimates all streams together using a linear transformation.

---

# 11.2 Fixed-Order SIC

## What is SIC?

SIC stands for Successive Interference Cancellation.

It detects one signal at a time and removes its contribution before detecting the remaining signals.

Unlike conventional ZF, which detects all streams together, SIC performs sequential detection.

## Working Principle

1. Select a predetermined antenna.
2. Estimate its transmitted symbol.
3. Make a hard decision.
4. Reconstruct its contribution to the received signal.
5. Subtract that contribution.
6. Move to the next antenna.
7. Repeat until all signals are detected.

## Main Cancellation Equation

R_new = R - h_i * a_hat_i

Where:

- R = Current residual received signal.
- h_i = Channel column corresponding to antenna i.
- a_hat_i = Detected symbol.

## What is Hard Decision?

After estimating a complex symbol, the receiver selects the nearest valid QPSK constellation point.

This gives a definite transmitted-symbol estimate.

## Example of Fixed Detection Order

```python
order = [0, 1, 2, 3]
```

The receiver follows this predetermined order.

## Why Is It Called Fixed-Order SIC?

Because the detection order is decided beforehand and does not change according to channel conditions.

## Disadvantage: Error Propagation

Suppose the receiver detects a symbol incorrectly.

It reconstructs the wrong symbol and subtracts it from the received signal.

This leaves residual interference.

The remaining signals may then be detected incorrectly.

This is called error propagation.

## Interview Questions

**Q22. What is SIC?**

It is a detection technique that estimates one signal, reconstructs it and subtracts its contribution before detecting the remaining signals.

**Q23. What is Fixed-Order SIC?**

It is SIC where the detection order is predetermined.

**Q24. What is error propagation?**

An incorrect detection can cause incorrect interference cancellation, affecting subsequent detections.

**Q25. What is the main difference between ZF and SIC?**

ZF estimates all streams simultaneously, whereas SIC detects streams sequentially and cancels previously detected signals.

---

# 11.3 Ordered ZF-SIC (V-BLAST)

## What is Ordered V-BLAST?

Ordered V-BLAST is an improved SIC technique that dynamically selects the best stream to detect first.

It evaluates the remaining channel and chooses the stream with the lowest expected ZF noise enhancement.

This generally improves detection reliability.

## Working Principle

1. Start with all four streams.
2. Evaluate the detection quality of the remaining streams.
3. Select the stream with minimum expected noise enhancement.
4. Estimate its symbol.
5. Make a hard decision.
6. Reconstruct its contribution.
7. Subtract its contribution from the received signal.
8. Repeat for the remaining streams.

## Example Detection Order

```text
Antenna 3
    ↓
Antenna 4
    ↓
Antenna 2
    ↓
Antenna 1
```

This is only an illustrative order.

The actual detection order depends on the channel matrix.

## Why Is Ordered V-BLAST Better Than Fixed SIC?

Fixed SIC follows a predetermined order.

Ordered V-BLAST chooses the detection order dynamically according to channel conditions.

This can reduce noise enhancement in early detection stages and improve overall BER.

## Important Concept: Detection Ordering

For a remaining channel matrix H_remaining, the receiver evaluates the noise enhancement associated with each possible stream.

It chooses the stream with the smallest corresponding diagonal value of:

(H_remainingᴴ H_remaining)⁻¹

Here:

- Hᴴ represents the conjugate transpose.
- The inverse describes the noise enhancement in the ZF solution.

The selected stream is detected first, cancelled, and the process repeats.

## Interview Questions

**Q26. What is Ordered V-BLAST?**

It is a MIMO detection algorithm that uses successive interference cancellation with dynamic detection ordering.

**Q27. How is Ordered V-BLAST different from Fixed SIC?**

Fixed SIC uses a predetermined detection order, whereas Ordered V-BLAST dynamically chooses the detection order based on channel conditions.

**Q28. Why is detection ordering important?**

It helps detect a more reliable stream first, reducing the risk of error propagation.

**Q29. Does V-BLAST completely eliminate noise?**

No. It cancels estimated signal contributions, but noise and incorrect decisions can still affect detection.

**Q30. What is the disadvantage of V-BLAST?**

It requires additional computations and can suffer from error propagation.

---

# 12. Comparison of the Three Algorithms

| Feature | ZF | Fixed SIC | Ordered V-BLAST |
|---|---|---|---|
| Detection | Simultaneous | Sequential | Sequential |
| Detection order | Not applicable | Fixed | Dynamic |
| Interference cancellation | No successive cancellation | Yes | Yes |
| Noise enhancement | Possible | Possible | Managed through ordering |
| Error propagation | No SIC propagation | Possible | Possible |
| Computational cost | Generally lower | Higher | Higher |

### Main Takeaway

- ZF is simple but can amplify noise.
- Fixed SIC detects signals sequentially but uses a predetermined order.
- Ordered V-BLAST improves the detection order according to channel conditions.

Ordered V-BLAST generally offers better BER performance among these three methods in the reported simulation.

---

# 13. Important Python Functions 

| Function / Operator | Purpose |
|---|---|
| `rng.standard_normal()` | Generates Gaussian random values |
| `np.sqrt()` | Calculates square root |
| `np.linalg.pinv()` | Calculates pseudo-inverse |
| `np.linalg.norm()` | Calculates vector or matrix norm |
| `@` | Matrix multiplication |
| `np.conj()` | Calculates complex conjugate |
| `.T` | Matrix transpose |
| `np.eye()` | Creates an identity matrix |

---


# 14. Step 7: QPSK Demodulation

## What is Demodulation?

After receiver detection, we obtain estimated complex symbols.

The next step is to convert these estimated symbols back into binary information.

This process is called demodulation.

In this project, we use QPSK demodulation.

## Hard-Decision Demodulation

For the QPSK mapping used in this project:

| Real Component | Imaginary Component | Detected Bits |
|---|---|---|
| Positive | Positive | 00 |
| Positive | Negative | 01 |
| Negative | Positive | 10 |
| Negative | Negative | 11 |

The sign of the real component determines the first bit.

The sign of the imaginary component determines the second bit.

## Python Implementation

```python
bit_1 = (np.real(A_hat) < 0).astype(int)

bit_2 = (np.imag(A_hat) < 0).astype(int)
```

### Explanation

- `A_hat` contains the estimated complex symbols.
- `np.real()` extracts the real component.
- `np.imag()` extracts the imaginary component.
- `< 0` checks whether the component is negative.
- `.astype(int)` converts Boolean values into 0 or 1.

## Example 1

Detected symbol:

```python
A_hat = 0.68 + 0.73j
```

Real component = Positive.

Imaginary component = Positive.

Detected bits:

```text
00
```

## Example 2

Detected symbol:

```python
A_hat = -0.69 + 0.72j
```

Real component = Negative.

Imaginary component = Positive.

Detected bits:

```text
10
```

## Example 3

Detected symbol:

```python
A_hat = 0.65 - 0.71j
```

Real component = Positive.

Imaginary component = Negative.

Detected bits:

```text
01
```

## Important NumPy Functions

| Function | Purpose |
|---|---|
| `np.real()` | Extracts real component |
| `np.imag()` | Extracts imaginary component |
| `.astype(int)` | Converts Boolean values into integers |

**Important:** The demodulator must use exactly the same bit-to-symbol mapping convention as the modulator.

## Interview Questions

**Q1. What is demodulation?**

Demodulation converts received symbols back into binary information.

**Q2. What is hard-decision detection?**

It selects one of the valid constellation symbols based on the estimated received symbol.

**Q3. How do you demodulate QPSK?**

By checking the signs of the real and imaginary components and mapping them back to two bits.

**Q4. What does np.real() do?**

It extracts the real component of a complex number.

**Q5. What does np.imag() do?**

It extracts the imaginary component of a complex number.

**Q6. Why must modulation and demodulation use the same mapping?**

Otherwise, the receiver may decode transmitted symbols into incorrect bits even when the symbols were detected correctly.

---

# 15. Step 8: BER Calculation

## What is BER?

BER stands for Bit Error Rate.

It measures the number of incorrectly detected bits compared with the total number of transmitted bits.

It is the main performance metric used in this project.

## Formula

BER = Number of Incorrect Bits / Total Transmitted Bits

## Python Implementation

```python
errors = np.sum(original_bits != detected_bits)

total_bits = original_bits.size

BER = errors / total_bits
```

## Explanation

**1. original_bits != detected_bits**

Compares the original and detected bits.

It returns True wherever the bits are different.

**2. np.sum()**

Counts the number of incorrect bits because True is treated as 1.

**3. original_bits.size**

Returns the total number of bits.

**4. Division**

Calculates the final BER.

## Example

Original bits:

```text
1 0 0 1 1 1 0 0
```

Detected bits:

```text
1 0 1 1 1 0 0 0
```

Comparison:

```text
1 0 0 1 1 1 0 0
1 0 1 1 1 0 0 0
    X     X
```

There are two incorrect bits.

Therefore:

BER = 2/8

BER = 0.25

## Interpretation

- Lower BER = Better receiver performance.
- Higher BER = Poorer receiver performance.
- BER = 0 means all bits were detected correctly.

## Interview Questions

**Q7. What is BER?**

BER is the ratio of incorrectly detected bits to the total transmitted bits.

**Q8. Why do we calculate BER?**

To measure and compare the accuracy of different receiver detection algorithms.

**Q9. Which algorithm should have the lowest BER?**

In the reported experiments, Ordered V-BLAST has the lowest BER.

**Q10. What happens to BER when SNR increases?**

BER generally decreases because noise becomes less significant relative to the transmitted signal.

---

# 16. Step 9: SNR and BER Relationship

## What is SNR?

SNR stands for Signal-to-Noise Ratio.

It measures the strength of the useful signal relative to noise.

Formula:

SNR(dB) = 10 log10(Psignal / Pnoise)

Where:

- Psignal = Signal power.
- Pnoise = Noise power.

## What Happens When SNR Changes?

### Low SNR

- Noise is relatively high.
- Detection becomes difficult.
- More bits may be detected incorrectly.
- BER is generally higher.

### High SNR

- Noise is relatively low.
- Detection becomes easier.
- Fewer bits are detected incorrectly.
- BER is generally lower.

## Example

| SNR | Expected BER Behaviour |
|---|---|
| 0 dB | High BER |
| 5 dB | Lower BER |
| 10 dB | Further reduced BER |
| 15 dB | Low BER |
| 20 dB | Very low BER |

The project evaluates all three detection algorithms at different SNR values.

## Interview Questions

**Q11. What is SNR?**

It is the ratio of signal power to noise power.

**Q12. What is dB?**

Decibel is a logarithmic unit used to express ratios such as signal-to-noise ratio.

**Q13. Why do we use different SNR values?**

To evaluate how the receiver algorithms perform under different noise conditions.

**Q14. What happens at 0 dB SNR?**

Signal and noise powers are equal under the specified SNR convention.

**Q15. Why does BER decrease as SNR increases?**

Because the receiver can distinguish transmitted symbols more reliably when noise is relatively weaker.

---

# 17. Performance Comparison of Three Algorithms

The main objective of this project is to compare:

1. Zero-Forcing.
2. Fixed-Order SIC.
3. Ordered V-BLAST.

## Reported BER Results

| SNR | ZF BER | Fixed SIC BER | V-BLAST BER |
|---:|---:|---:|---:|
| 0 dB | 0.20449 | 0.15175 | 0.15072 |
| 5 dB | 0.10026 | 0.06246 | 0.04596 |
| 10 dB | 0.03843 | 0.02064 | 0.01012 |
| 15 dB | 0.01421 | 0.00756 | 0.00276 |
| 20 dB | 0.00458 | 0.00226 | 0.00064 |

## Main Observations

**1. ZF**

ZF has comparatively higher BER because it can amplify noise under poorly conditioned channel conditions.

**2. Fixed SIC**

Fixed SIC improves detection by successively cancelling previously detected signals.

**3. Ordered V-BLAST**

Ordered V-BLAST achieves the lowest BER in these reported experiments because it dynamically selects the detection order.

## At 10 dB SNR

| Algorithm | BER |
|---|---:|
| ZF | 0.0384325 |
| Fixed SIC | 0.0206425 |
| Ordered V-BLAST | 0.01012375 |

## BER Improvement of V-BLAST Compared with ZF

Formula:

Improvement (%) = ((ZF BER - V-BLAST BER) / ZF BER) × 100

Substituting:

= ((0.0384325 - 0.01012375) / 0.0384325) × 100

Approximately:

73.66%

Therefore, ordered V-BLAST has approximately 73.66% lower BER than ZF at 10 dB in these reported experiments.

## Interview Questions

**Q16. Which algorithm performed best?**

Ordered V-BLAST achieved the lowest BER among the three algorithms in the reported simulation.

**Q17. Why did V-BLAST perform better?**

Because it dynamically selects the detection order and uses successive interference cancellation.

**Q18. Why did ZF perform comparatively poorly?**

Because the pseudo-inverse can amplify noise when the channel matrix is poorly conditioned.

**Q19. What is the main conclusion of your project?**

Ordered V-BLAST provides better BER performance than conventional ZF and fixed-order SIC in the reported experiments.

---

# PART 3B: EXECUTION TIME, COMPLETE WORKFLOW AND FINAL INTERVIEW PREPARATION

# 18. Execution Time Comparison

Apart from BER, execution time can also be used to compare the algorithms.

One reported benchmark:

| Algorithm | Execution Time |
|---|---:|
| ZF | 0.012495 seconds |
| Fixed SIC | 0.109428 seconds |
| Ordered SIC | 0.227648 seconds |

## Interpretation

- ZF is generally faster because it performs linear detection.
- Fixed SIC requires sequential detection and cancellation.
- Ordered V-BLAST requires additional calculations to determine the detection order.

Therefore, ordered V-BLAST can require more computation.

These timings depend on hardware, implementation, number of symbols and simulation settings.

## How Is Execution Time Measured in Python?

Using:

```python
import time

start = time.perf_counter()

# Execute algorithm here

end = time.perf_counter()

execution_time = end - start
```

### Explanation

- `time.perf_counter()` records the starting time.
- The algorithm executes.
- `time.perf_counter()` records the ending time.
- Subtracting the two gives the execution time.

## Interview Questions

**Q1. How did you compare computational performance?**

By measuring the execution time of each detection algorithm.

**Q2. Which algorithm is generally computationally cheaper?**

ZF is generally cheaper than sequential SIC methods.

**Q3. Why does Ordered V-BLAST require more time?**

Because it evaluates detection ordering and performs sequential interference cancellation.

**Q4. What is the difference between BER and execution time?**

BER measures detection accuracy, whereas execution time measures how long an algorithm takes to execute.

---

# 19. Important Python Functions Used in the Project

The following table summarizes the important NumPy and Python functions used throughout the project.

| Function / Operator | Purpose |
|---|---|
| `np.random.default_rng()` | Creates a random number generator |
| `rng.integers()` | Generates binary bits |
| `rng.standard_normal()` | Generates Gaussian random values |
| `np.sqrt()` | Calculates square root |
| `np.real()` | Extracts real component |
| `np.imag()` | Extracts imaginary component |
| `np.linalg.pinv()` | Calculates pseudo-inverse |
| `np.linalg.norm()` | Calculates vector or matrix norm |
| `np.sum()` | Calculates total errors |
| `np.array()` | Creates NumPy arrays |
| `reshape()` | Changes array dimensions |
| `astype(int)` | Converts Boolean values into integers |
| `np.mean()` | Calculates average |
| `np.conj()` | Calculates complex conjugate |
| `np.eye()` | Creates identity matrix |
| `@` | Performs matrix multiplication |
| `time.perf_counter()` | Measures execution time |

## Important Concepts to Remember

### 1. Random Bit Generation

```python
bits = rng.integers(0, 2, num_bits)
```

Generates random binary values.

### 2. Complex Number Generation

```python
z = real_part + 1j * imag_part
```

Combines real and imaginary components.

### 3. Matrix Multiplication

```python
R = H @ A
```

Multiplies the channel matrix with transmitted symbols.

### 4. Pseudo-Inverse

```python
H_pinv = np.linalg.pinv(H)
```

Calculates the Moore-Penrose pseudo-inverse.

### 5. Bit Error Counting

```python
errors = np.sum(original_bits != detected_bits)
```

Counts incorrectly detected bits.

## Interview Questions

**Q5. Why did you use NumPy?**

NumPy provides efficient numerical computation, multidimensional arrays, complex number support and matrix operations.

**Q6. What is the difference between np.array() and reshape()?**

`np.array()` creates an array, whereas `reshape()` changes the dimensions of an existing array.

**Q7. What does np.linalg.pinv() do?**

It calculates the Moore-Penrose pseudo-inverse of a matrix.

**Q8. What does 1j represent?**

It represents the imaginary unit, where j² = -1.

---

# 20. Complete Project Workflow – Quick Revision

Remember this complete sequence.

## Step 1: Random Bit Generation

```python
bits = rng.integers(0, 2, num_bits)
```

Generate random binary information.

Example:

```text
1 0 0 1 1 1 0 0
```

## Step 2: QPSK Modulation

```python
symbols = qpsk_modulate(bits)
```

Convert binary pairs into complex symbols.

Example:

```text
00 → 0.707 + 0.707j
01 → 0.707 - 0.707j
10 → -0.707 + 0.707j
11 → -0.707 - 0.707j
```

## Step 3: Rayleigh Channel Generation

```python
H = (X + 1j * Y) / np.sqrt(2)
```

Generate complex Rayleigh fading coefficients.

## Step 4: AWGN Noise Generation

```python
V = np.sqrt(N0 / 2) * (X + 1j * Y)
```

Generate complex Gaussian noise.

## Step 5: MIMO Signal Transmission

```python
R = H @ A + V
```

Apply channel effects and add noise.

## Step 6: Receiver Detection

ZF example:

```python
A_hat = np.linalg.pinv(H) @ R
```

SIC and V-BLAST use sequential detection and interference cancellation.

## Step 7: QPSK Demodulation

```python
detected_bits = qpsk_demodulate(A_hat)
```

Convert estimated complex symbols into binary bits.

## Step 8: BER Calculation

```python
BER = np.sum(original_bits != detected_bits) / original_bits.size
```

Measure detection accuracy.

## Step 9: Performance Comparison

Compare the BER values of ZF, Fixed SIC and Ordered V-BLAST at different SNR values.

## Complete Signal Flow

```text
        RANDOM BIT GENERATION
                  |
                  v
             QPSK MODULATION
                  |
                  v
          TRANSMITTED SYMBOLS
                  |
                  v
           RAYLEIGH CHANNEL
                  |
                  v
             ADD AWGN NOISE
                  |
                  v
            RECEIVED SIGNAL
                  |
          +-------+-------+
          |       |       |
          v       v       v
         ZF    FIXED SIC  ORDERED
                         V-BLAST
          |       |       |
          v       v       v
       DETECTED SYMBOLS
                  |
                  v
           QPSK DEMODULATION
                  |
                  v
            DETECTED BITS
                  |
                  v
             BER CALCULATION
                  |
                  v
          PERFORMANCE COMPARISON
```

---

# 21. Important Limitations of the Project

When discussing the project in an interview, you should understand its assumptions.

## 1. Perfect Channel State Information

The receiver is assumed to know the channel matrix accurately.

Real systems must estimate the channel, and estimation errors can affect performance.

## 2. Rayleigh Fading

The project uses a statistical channel model rather than a complete real-world propagation environment.

## 3. AWGN

The noise is modeled as independent Gaussian noise.

## 4. Error Propagation

SIC-based methods can make incorrect decisions that affect subsequent detection stages.

## 5. Simulation Only

The project evaluates communication algorithms using Python.

It does not implement a physical antenna or software-defined radio system.

## Interview Questions

**Q9. What are the limitations of your project?**

My project assumes perfect channel state information, uses a simplified Rayleigh fading channel and AWGN model, and implements a simulated receiver. SIC-based algorithms can also suffer from error propagation.

**Q10. What is channel state information?**

It is information about the wireless channel, including the channel coefficients between transmitting and receiving antennas.

**Q11. What would you improve in this project?**

I would consider adding channel estimation, more realistic channel models, larger MIMO configurations and additional detection algorithms such as MMSE.

---

# 22. One-Minute Interview Explanation

Prepare this explanation so you can confidently describe your project.

"My project is based on V-BLAST MIMO receiver implementation and performance analysis.

MIMO stands for Multiple Input Multiple Output. It uses multiple transmitting and receiving antennas to improve wireless communication capacity.

However, when multiple antennas transmit data simultaneously, their signals interfere with each other at the receiver.

To solve this problem, I implemented and compared three detection algorithms: Zero-Forcing, Fixed-Order Successive Interference Cancellation and Ordered V-BLAST.

I used Python and NumPy to simulate a 4×4 MIMO system.

The transmitter generates random binary data and converts it into QPSK symbols.

These symbols pass through a Rayleigh fading channel, where AWGN noise is added.

At the receiver, the three algorithms attempt to separate the mixed signals and recover the original transmitted data.

Finally, I calculate Bit Error Rate by comparing the original and detected bits.

The results show that Ordered V-BLAST provides the lowest BER among the tested algorithms. At 10 dB SNR, its BER is approximately 0.0101, compared with 0.0384 for conventional Zero-Forcing.

Therefore, the project demonstrates how ordered detection and successive interference cancellation can improve MIMO receiver performance."

---

# 23. Final Interview Revision Cheat Sheet

| Concept | Remember |
|---|---|
| MIMO | Multiple transmit and receive antennas |
| V-BLAST | Vertical Bell Laboratories Layered Space-Time |
| QPSK | Two bits per complex symbol |
| Complex number | Real + Imaginary |
| Rayleigh fading | Multipath channel model |
| AWGN | Additive White Gaussian Noise |
| Channel equation | R = HA + V |
| Matrix multiplication | `@` |
| Pseudo-inverse | `np.linalg.pinv()` |
| Zero-Forcing | Linear signal separation |
| SIC | Detect and cancel successively |
| Ordered V-BLAST | Dynamic detection ordering |
| Error propagation | Wrong cancellation affects later detection |
| Demodulation | Complex symbols to bits |
| SNR | Signal power relative to noise power |
| BER | Incorrect bits / Total bits |
| Best reported algorithm | Ordered V-BLAST |

---

# 24. The 10 Most Important Interview Questions

**Q1. Explain your project.**

It implements and compares three MIMO receiver algorithms using Python: ZF, Fixed SIC and Ordered V-BLAST.

**Q2. What is MIMO?**

A wireless communication system using multiple transmitting and receiving antennas.

**Q3. Why did you use QPSK?**

It represents two bits per symbol using complex-valued signals.

**Q4. Why are complex numbers used?**

They represent the in-phase and quadrature components of wireless signals.

**Q5. What is Rayleigh fading?**

A statistical model representing multipath fading without a dominant line-of-sight component.

**Q6. What is AWGN?**

A mathematical model of additive Gaussian noise.

**Q7. What is the MIMO signal equation?**

R = HA + V.

**Q8. What is the difference between ZF and V-BLAST?**

ZF detects all streams together using a linear transformation, while V-BLAST detects streams sequentially and cancels their contributions.

**Q9. What is BER?**

The ratio of incorrectly detected bits to the total number of transmitted bits.

**Q10. Which algorithm performed best?**

Ordered V-BLAST achieved the lowest BER in the reported experiments.

---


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






