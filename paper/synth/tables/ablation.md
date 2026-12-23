| Variant | chrF++ labelled | chrF++ label-free | chrF++ unseen | Diff. on languages without labels | Error of admitted labels |
|---|---|---|---|---|---|
| full | 58.2 +- 2.2 | 47.3 +- 0.9 | 49.0 +- 3.0 |  | 0.294 |
| compass: entropy alone | 58.5 +- 2.5 | 49.4 +- 2.8 | 48.2 +- 3.1 | +0.6 | 0.283 |
| compass: latent energy alone | 58.2 +- 2.4 | 49.5 +- 1.1 | 50.7 +- 4.9 | +1.9 | 0.223 |
| compass: correction not taught | 58.0 +- 2.6 | 39.9 +- 7.0 | 37.7 +- 9.5 | -9.4 | 0.396 |
| compass: raw latent energy | 57.5 +- 2.3 | 29.2 +- 6.5 | 34.0 +- 10.2 | -16.6 | 0.580 |
| no placement (centroid) | 57.5 +- 1.6 | 38.6 +- 4.5 | 36.6 +- 1.1 | -10.6 | 0.469 |
| gate: confidence | 58.1 +- 2.4 | 47.1 +- 1.0 | 49.5 +- 2.1 | +0.1 | 0.323 |
| gate: agreement | 57.9 +- 2.1 | 47.9 +- 2.2 | 48.5 +- 2.1 | +0.0 | 0.357 |
| gate: four gates | 58.2 +- 2.3 | 47.6 +- 1.0 | 49.3 +- 1.3 | +0.2 | 0.315 |
| gate: none | 57.8 +- 2.4 | 46.9 +- 0.8 | 48.8 +- 2.3 | -0.3 | 0.504 |
| gate: one viewpoint | 58.3 +- 2.1 | 47.5 +- 0.6 | 49.8 +- 2.0 | +0.5 | 0.296 |
| gate: random viewpoints | 58.2 +- 2.8 | 47.4 +- 1.1 | 48.5 +- 1.9 | -0.2 | 0.326 |
| no label-free rounds | 56.2 +- 2.5 | 45.6 +- 0.9 | 47.5 +- 1.8 | -1.6 | -- |
| shared LoRA | 36.4 +- 1.6 | 37.5 +- 0.7 | 37.5 +- 1.5 | -10.7 | 0.424 |
| one LoRA per language | 50.1 +- 0.4 | 46.4 +- 1.0 | 34.5 +- 2.2 | -7.7 | 0.383 |
| no JEPA hub | 58.0 +- 1.7 | 37.2 +- 2.0 | 36.1 +- 1.9 | -11.5 | 0.448 |
| no hub feedback | 58.2 +- 1.4 | 47.7 +- 2.1 | 50.3 +- 2.4 | +0.8 | 0.262 |
| no SIGReg | 58.1 +- 1.9 | 48.7 +- 1.2 | 48.7 +- 3.4 | +0.5 | 0.280 |
| zero initialisation | 59.2 +- 2.3 | 49.2 +- 7.3 | 47.5 +- 7.2 | +0.2 | 0.260 |
