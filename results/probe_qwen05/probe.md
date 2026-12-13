# Loop probe: Qwen/Qwen2.5-0.5B

**Verdetto: PROMETTENTE (SOTTO LA CALIBRAZIONE)**

Configurazione consigliata: prelude 8, coda 10, core 2 layer × 3 iterazioni (layer 8–13 in loop), 12% di parametri in meno.
Perplexity originale 15.99, loop senza training 34.6.

Il gap senza training (Δln ppl 0.77) è molto sotto i punti di calibrazione (da 4.27 in su): ottimo segnale, ma nessuna stima numerica dopo il training. Allenare questa configurazione e aggiungere il risultato a `loopify/probe_calibration.json` rende il verdetto affidabile in questa zona.

Stima, non garanzia: affidabile soprattutto per scartare i cattivi candidati.

## Candidati valutati (loopify senza training)

| P | C | K×T | risparmio param | ppl senza training | proxy ΔNLL | dispersione pesi | sim. funzionale | tempo vs orig. | ppl ratio stimato | verdetto |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 10 | 2×3 | 12% | 34.6 | 0.47 | 0.67 | -0.00 | 1.11 | - | promettente (sotto la calibrazione) |
| 9 | 9 | 2×3 | 12% | 38.0 | 0.47 | 0.67 | -0.00 | 1.12 | - | promettente (sotto la calibrazione) |
| 10 | 10 | 1×4 | 9% | 23.6 | 0.32 | 0.75 | -0.11 | 1.16 | - | promettente (sotto la calibrazione) |
| 9 | 11 | 1×4 | 9% | 25.8 | 0.33 | 0.75 | -0.12 | 1.14 | - | promettente (sotto la calibrazione) |
| 8 | 10 | 3×2 | 9% | 30.5 | 0.36 | 0.50 | -0.10 | 1.16 | - | promettente (sotto la calibrazione) |
| 9 | 9 | 3×2 | 9% | 32.3 | 0.35 | 0.50 | -0.03 | 1.07 | - | promettente (sotto la calibrazione) |
| 4 | 4 | 8×2 | 24% | 1140.6 | 1.64 | 0.50 | 0.02 | 1.11 | 1.49 | da provare |
| 4 | 4 | 4×4 | 36% | 2095.4 | 2.48 | 0.75 | 0.03 | 1.16 | 2.05 | non conviene |

## Layer

| layer | dist. angolare in→out | update relativo | ΔNLL skip | ΔNLL ripetuto | cos update con il successivo |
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
| 11 | 0.111 | 0.350 | 0.107 | 0.045 | -0.21 |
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

16384 token di calibrazione, 86 s.
