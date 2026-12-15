# Loop probe: meta-llama/Llama-3.2-1B

**Verdict: PROMISING (BELOW CALIBRATION)**

Recommended configuration: prelude 5, coda 7, core 1 layers × 4 iterations (layers 5–8 looped), 15% fewer parameters.
Original perplexity 12.48, untrained loop 118.9.

The untrained gap (Δln ppl 2.25) is well below the calibration points (4.27 and up): a very good sign, but no numeric estimate after training. Training this configuration and adding the result to `loopwise/probe_calibration.json` makes the verdict reliable in this range.

An estimate, not a guarantee: most reliable for rejecting bad candidates.

## Candidates evaluated (loopwise, untrained)

| P | C | K×T | param saving | untrained ppl | proxy ΔNLL | weight dispersion | functional sim. | time vs orig. | est. ppl ratio | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 7 | 1×4 | 15% | 118.9 | 1.19 | 0.75 | -0.12 | 1.05 | - | promising (below calibration) |
| 6 | 6 | 1×4 | 15% | 159.3 | 1.25 | 0.75 | -0.09 | 1.06 | - | promising (below calibration) |
| 6 | 7 | 1×3 | 10% | 39.3 | 0.71 | 0.66 | -0.13 | 1.04 | - | promising (below calibration) |
| 6 | 6 | 2×2 | 10% | 64.7 | 0.83 | 0.50 | -0.02 | 1.03 | - | promising (below calibration) |
| 5 | 8 | 1×3 | 10% | 65.5 | 0.77 | 0.66 | -0.16 | 1.04 | - | promising (below calibration) |
| 5 | 7 | 2×2 | 10% | 97.6 | 0.80 | 0.50 | -0.05 | 1.04 | - | promising (below calibration) |

## Layer

| layer | angular dist. in→out | relative update | ΔNLL skip | ΔNLL repeat | update cos with next |
|---|---|---|---|---|---|
| 0 | 0.383 | 1.830 | 7.460 | 0.255 | -0.03 |
| 1 | 0.263 | 1.026 | 4.829 | 0.168 | -0.08 |
| 2 | 0.250 | 0.943 | 0.641 | 0.163 | -0.21 |
| 3 | 0.252 | 0.868 | 0.766 | 0.322 | -0.25 |
| 4 | 0.251 | 0.817 | 0.576 | 0.149 | -0.26 |
| 5 | 0.245 | 0.788 | 0.526 | 0.090 | -0.24 |
| 6 | 0.227 | 0.715 | 0.290 | 0.071 | -0.18 |
| 7 | 0.221 | 0.715 | 0.339 | 0.081 | -0.18 |
| 8 | 0.233 | 0.768 | 0.441 | 0.089 | -0.13 |
| 9 | 0.220 | 0.790 | 0.602 | 0.163 | -0.14 |
| 10 | 0.196 | 0.669 | 0.566 | 0.204 | -0.06 |
| 11 | 0.176 | 0.655 | 0.696 | 0.259 | 0.04 |
| 12 | 0.155 | 0.584 | 0.451 | 0.186 | 0.04 |
| 13 | 0.158 | 0.582 | 0.611 | 0.201 | 0.14 |
| 14 | 0.165 | 0.610 | 0.734 | 0.172 | -0.06 |
| 15 | 0.329 | 1.306 | 1.094 | 4.893 | nan |

16384 calibration tokens, 102 s.
