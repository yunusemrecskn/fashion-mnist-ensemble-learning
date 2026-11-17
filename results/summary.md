# Results summary (5 repeats, mean ± std)

Parameters: small CNN 421,642, wide CNN 1,227,274  
Bootstrap unique image fraction: 63.18 ± 0.13 %

| Metric | Seed ensemble | Bootstrap ensemble |
|---|---|---|
| Single model accuracy (%) | 92.05 ± 0.20 | 91.37 ± 0.26 |
| Best member accuracy (%) | 92.27 ± 0.25 | 91.57 ± 0.23 |
| Ensemble accuracy (%) | 92.69 ± 0.15 | 92.32 ± 0.17 |
| Gain over mean member (pp) | 0.64 ± 0.07 | 0.95 ± 0.14 |
| Gain over best member (pp) | 0.43 ± 0.13 | 0.75 ± 0.19 |
| Pairwise disagreement (%) | 5.25 ± 0.18 | 6.57 ± 0.23 |
| Error overlap, Jaccard (%) | 54.74 ± 1.42 | 49.61 ± 0.59 |
| All 3 members wrong (%) | 4.66 ± 0.22 | 4.58 ± 0.18 |
| At least one member wrong (%) | 11.64 ± 0.23 | 13.31 ± 0.44 |
| Single model NLL | 0.2389 ± 0.0063 | 0.2979 ± 0.0085 |
| Ensemble NLL | 0.2058 ± 0.0044 | 0.2318 ± 0.0043 |
| Single model ECE (%) | 2.24 ± 0.35 | 3.88 ± 0.26 |
| Ensemble ECE (%) | 0.97 ± 0.25 | 1.63 ± 0.32 |

Wide single model (same parameter budget): accuracy 92.44 ± 0.23 %, ECE 3.07 %, seed ensemble − wide = +0.25 pp (p = 0.0017)

Disagreement vs gain: Pearson r = 0.866 (p = 0.0012), Spearman rho = 0.842
Within the seed setting only: r = -0.327 (p = 0.592)
Within the bootstrap setting only: r = 0.775 (p = 0.124)

## Paired t-tests, bootstrap − seed

- Single model accuracy (%): -0.681, t = -6.55, p = 0.0028
- Ensemble accuracy (%): -0.376, t = -3.97, p = 0.0165
- Gain over mean member (pp): +0.305, t = 7.47, p = 0.0017
- Pairwise disagreement (%): +1.311, t = 9.63, p = 0.0006
- Error overlap, Jaccard (%): -5.127, t = -7.02, p = 0.0022
- All 3 members wrong (%): -0.076, t = -0.80, p = 0.4667

## Inference time for the 10,000 test images (median, seconds)

| Device | Batch | 1 small CNN | 3-model ensemble | 1 wide CNN |
|---|---|---|---|---|
| cpu | 1000 | 1.504 | 4.593 | 1.615 |
| cpu | 1 | 10.351 | 29.330 | 11.079 |
| cuda | 1000 | 0.085 | 0.242 | 0.087 |
| cuda | 1 | 15.955 | 46.272 | 16.185 |
