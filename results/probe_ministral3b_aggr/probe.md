# Loop probe: mistralai/Ministral-3-3B-Base-2512 (text part)

**Verdict: WORTH TRYING**

Recommended configuration: prelude 6, coda 10, core 2 layers × 5 iterations (layers 6–15 looped), 27% fewer parameters.
Original perplexity 9.41, untrained loop 128.3, estimated after training ≈ 14.0 (×1.49).
Indicative range ×1.36–×1.63 (leave-one-out error of the calibration, 8 real training runs).

An estimate, not a guarantee: most reliable for rejecting bad candidates.

## Candidates evaluated (loopwise, untrained)

| P | C | K×T | param saving | untrained ppl | proxy ΔNLL | weight dispersion | functional sim. | time vs orig. | est. ppl ratio | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 10 | 2×5 | 27% | 128.3 | 0.79 | 0.80 | -0.04 | 1.03 | 1.49 | worth trying |
| 5 | 11 | 2×5 | 27% | 290.1 | 0.81 | 0.80 | -0.04 | 1.02 | 1.58 | worth trying |
| 7 | 10 | 3×3 | 20% | 65.4 | 0.58 | 0.67 | -0.04 | 1.02 | 1.30 | worth trying |
| 8 | 10 | 2×4 | 20% | 65.6 | 0.55 | 0.75 | -0.04 | 1.03 | 1.30 | worth trying |
| 7 | 11 | 2×4 | 20% | 81.2 | 0.57 | 0.75 | -0.03 | 1.03 | 1.32 | worth trying |
| 6 | 11 | 3×3 | 20% | 117.5 | 0.58 | 0.67 | -0.04 | 1.02 | 1.36 | worth trying |
| 5 | 9 | 6×2 | 20% | 216.2 | 0.64 | 0.50 | -0.02 | 0.97 | 1.42 | worth trying |
| 4 | 10 | 6×2 | 20% | 461.2 | 0.64 | 0.50 | -0.03 | 0.96 | 1.49 | worth trying |

## Layer

| layer | angular dist. in→out | relative update | ΔNLL skip | ΔNLL repeat | update cos with next |
|---|---|---|---|---|---|
| 0 | 0.442 | 4.106 | 7.250 | 0.251 | 0.38 |
| 1 | 0.176 | 0.885 | 0.404 | 0.051 | -0.04 |
| 2 | 0.201 | 0.691 | 4.762 | 0.085 | -0.04 |
| 3 | 0.182 | 0.663 | 0.131 | 0.121 | -0.10 |
| 4 | 0.197 | 0.682 | 0.155 | 0.102 | -0.09 |
| 5 | 0.188 | 0.644 | 0.144 | 0.121 | -0.19 |
| 6 | 0.197 | 0.630 | 0.111 | 0.102 | -0.18 |
| 7 | 0.194 | 0.622 | 0.146 | 0.161 | -0.19 |
| 8 | 0.175 | 0.549 | 0.115 | 0.094 | -0.18 |
| 9 | 0.173 | 0.547 | 0.100 | 0.084 | -0.19 |
| 10 | 0.173 | 0.543 | 0.095 | 0.083 | -0.16 |
| 11 | 0.167 | 0.517 | 0.080 | 0.049 | -0.17 |
| 12 | 0.163 | 0.516 | 0.072 | 0.047 | -0.20 |
| 13 | 0.155 | 0.483 | 0.069 | 0.038 | -0.15 |
| 14 | 0.153 | 0.490 | 0.085 | 0.038 | -0.18 |
| 15 | 0.163 | 0.522 | 0.112 | 0.061 | -0.13 |
| 16 | 0.164 | 0.544 | 0.152 | 0.065 | -0.11 |
| 17 | 0.167 | 0.562 | 0.243 | 0.139 | -0.07 |
| 18 | 0.155 | 0.537 | 0.249 | 0.165 | -0.08 |
| 19 | 0.153 | 0.518 | 0.281 | 0.156 | -0.03 |
| 20 | 0.166 | 0.591 | 0.448 | 0.170 | 0.06 |
| 21 | 0.161 | 0.597 | 0.523 | 0.165 | 0.09 |
| 22 | 0.150 | 0.538 | 0.321 | 0.134 | 0.15 |
| 23 | 0.154 | 0.593 | 0.391 | 0.123 | 0.09 |
| 24 | 0.184 | 0.657 | 0.467 | 0.135 | 0.06 |
| 25 | 0.254 | 0.963 | 0.760 | 4.969 | nan |

16384 calibration tokens, 685 s.
