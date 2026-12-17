# Loop probe: Qwen/Qwen2.5-0.5B

**Verdict: WORTH IT**

Recommended configuration: prelude 8, coda 10, core 2 layers × 3 iterations (layers 8–13 looped), 12% fewer parameters.
Original perplexity 15.99, untrained loop 34.6, estimated after training ≈ 17.1 (×1.07).
Indicative range ×1.00–×1.17 (leave-one-out error of the calibration, 9 real training runs).

An estimate, not a guarantee: most reliable for rejecting bad candidates.

## Candidates evaluated (loopwise, untrained)

| P | C | K×T | param saving | untrained ppl | proxy ΔNLL | weight dispersion | functional sim. | time vs orig. | est. ppl ratio | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 10 | 2×3 | 12% | 34.6 | 0.48 | 0.67 | -0.00 | 1.26 | 1.07 | worth it |
| 9 | 9 | 2×3 | 12% | 38.0 | 0.47 | 0.67 | -0.00 | 1.28 | 1.07 | worth it |
| 15 | 3 | 2×3 | 12% | 195.9 | 1.28 | 0.67 | 0.14 | 1.24 | 1.21 | worth it |
| 1 | 17 | 2×3 | 12% | 28463.2 | 4.01 | 0.66 | -0.01 | 1.23 | 1.73 | worth trying |

## Layer

| layer | angular dist. in→out | relative update | ΔNLL skip | ΔNLL repeat | update cos with next |
|---|---|---|---|---|---|
| 0 | 0.489 | 12.209 | 7.815 | 0.483 | 0.20 |
| 1 | 0.205 | 0.943 | 3.261 | 0.306 | 0.05 |
| 2 | 0.160 | 0.596 | 1.741 | 0.108 | -0.19 |
| 3 | 0.164 | 0.551 | 0.358 | 0.194 | -0.17 |
| 4 | 0.168 | 0.554 | 0.252 | 0.135 | -0.21 |
| 5 | 0.157 | 0.517 | 0.249 | 0.139 | -0.17 |
| 6 | 0.149 | 0.504 | 0.209 | 0.059 | -0.19 |
| 7 | 0.142 | 0.464 | 0.247 | 0.064 | -0.22 |
| 8 | 0.137 | 0.439 | 0.181 | 0.067 | -0.21 |
| 9 | 0.111 | 0.351 | 0.113 | 0.060 | -0.23 |
| 10 | 0.104 | 0.337 | 0.101 | 0.069 | -0.21 |
| 11 | 0.111 | 0.350 | 0.108 | 0.045 | -0.21 |
| 12 | 0.105 | 0.342 | 0.113 | 0.059 | -0.18 |
| 13 | 0.104 | 0.335 | 0.100 | 0.053 | -0.13 |
| 14 | 0.123 | 0.416 | 0.175 | 0.098 | -0.09 |
| 15 | 0.131 | 0.456 | 0.263 | 0.105 | -0.03 |
| 16 | 0.137 | 0.507 | 0.414 | 0.127 | 0.07 |
| 17 | 0.119 | 0.467 | 0.348 | 0.105 | 0.14 |
| 18 | 0.096 | 0.351 | 0.149 | 0.110 | 0.12 |
| 19 | 0.116 | 0.438 | 0.297 | 0.183 | 0.20 |
| 20 | 0.129 | 0.544 | 0.458 | 0.184 | 0.30 |
| 21 | 0.113 | 0.487 | 0.481 | 0.165 | 0.08 |
| 22 | 0.119 | 0.406 | 0.488 | 0.179 | -0.00 |
| 23 | 0.272 | 0.879 | 1.067 | 1.792 | nan |

16384 calibration tokens, 131 s.
