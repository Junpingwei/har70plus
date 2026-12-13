# Supplementary results

## Activity counts by participant

Each row describes one participant. The first seven columns count windows by the activity at the final sample. The total includes mixed windows. The four rightmost columns count mistakes with both sensors. Each consecutive group of three participant IDs is one outer test fold.

| ID | Walk | Shuffle | Up | Down | Stand | Sit | Lie | Total | Mixed | LR | DT | RF | MLP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 501 | 626 | 17 | 1 | 5 | 145 | 145 | 95 | 1034 | 72 | 46 | 51 | 46 | 50 |
| 502 | 698 | 52 | 0 | 2 | 207 | 225 | 122 | 1306 | 100 | 90 | 82 | 93 | 93 |
| 503 | 548 | 50 | 0 | 0 | 217 | 187 | 156 | 1158 | 86 | 73 | 72 | 72 | 71 |
| 504 | 629 | 45 | 2 | 2 | 472 | 290 | 60 | 1500 | 105 | 92 | 94 | 93 | 99 |
| 505 | 243 | 18 | 0 | 0 | 172 | 300 | 133 | 866 | 117 | 94 | 95 | 90 | 98 |
| 506 | 675 | 33 | 1 | 1 | 146 | 252 | 112 | 1220 | 83 | 65 | 69 | 62 | 70 |
| 507 | 643 | 17 | 2 | 4 | 269 | 160 | 97 | 1192 | 143 | 108 | 179 | 79 | 101 |
| 508 | 753 | 18 | 6 | 6 | 146 | 224 | 147 | 1300 | 131 | 84 | 83 | 83 | 82 |
| 509 | 551 | 33 | 7 | 6 | 224 | 273 | 114 | 1208 | 127 | 350 | 357 | 348 | 349 |
| 510 | 558 | 35 | 2 | 2 | 211 | 265 | 140 | 1213 | 130 | 85 | 227 | 77 | 74 |
| 511 | 597 | 80 | 2 | 4 | 152 | 269 | 171 | 1275 | 119 | 112 | 140 | 137 | 118 |
| 512 | 521 | 59 | 12 | 11 | 326 | 212 | 47 | 1188 | 218 | 141 | 154 | 142 | 141 |
| 513 | 586 | 34 | 0 | 0 | 191 | 287 | 127 | 1225 | 154 | 89 | 97 | 115 | 116 |
| 514 | 501 | 6 | 0 | 0 | 210 | 225 | 65 | 1007 | 123 | 296 | 148 | 126 | 180 |
| 515 | 532 | 9 | 0 | 0 | 317 | 473 | 194 | 1525 | 111 | 211 | 64 | 69 | 149 |
| 516 | 726 | 75 | 3 | 2 | 286 | 199 | 82 | 1373 | 210 | 140 | 150 | 138 | 154 |
| 517 | 743 | 49 | 1 | 0 | 237 | 269 | 161 | 1460 | 200 | 127 | 116 | 183 | 162 |
| 518 | 618 | 29 | 4 | 2 | 218 | 543 | 0 | 1414 | 130 | 93 | 97 | 93 | 94 |
| All | 10748 | 659 | 43 | 47 | 4146 | 4798 | 2023 | 22464 | 2359 | 2296 | 2275 | 2046 | 2201 |

## Validation and held-out results

The November checkpoint trained on 501–512 and validated on 513–515. It used the 12 axis features. The original models were a majority classifier and a 100-tree forest with maximum depth 12, at least five samples per leaf and balanced subsample weights. Logistic regression was added later with C = 0.1 selected by grouped validation on the training participants. Neither stair direction occurred in these validation labels, so stair recall is undefined there. Assigning zero F1 to each missing class gives a fixed-seven score equal to 5/7 of the present-class score in this block.

The six-fold experiment used all 16 features with both sensors. Fold 6 (516–518) was evaluated first and is included once in the full result. It cannot serve as a second independent test.

The November rows pool validation windows. The other rows average individual scores. Brackets are percentile intervals from 10,000 participant bootstrap draws. Only three people contribute to each of the first two blocks.

| Evaluation | Model | Error (%) | Present-class macro-F1 (%) | Fixed-seven macro-F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| November validation | LR (added later) | 17.06 [4.52, 43.00] | 68.93 [54.61, 76.49] | 49.24 [39.00, 54.63] |
| November validation | Majority | 56.91 [50.25, 65.11] | 12.05 [10.35, 13.29] | 8.60 [7.39, 9.49] |
| November validation | RF | 20.81 [9.18, 43.30] | 72.07 [55.79, 77.58] | 51.48 [39.85, 55.42] |
| Fold 6 | LR | 8.49 [6.58, 10.20] | 53.92 [46.32, 61.57] | 48.78 [39.71, 53.86] |
| Fold 6 | DT | 8.58 [6.86, 10.92] | 56.81 [53.49, 62.47] | 51.24 [46.68, 53.55] |
| Fold 6 | RF | 9.72 [6.58, 12.53] | 57.58 [51.86, 62.64] | 52.34 [44.45, 62.64] |
| Fold 6 | MLP | 9.65 [6.65, 11.22] | 58.74 [56.34, 62.42] | 53.03 [49.24, 56.34] |
| All six folds | LR | 10.45 [7.64, 14.06] | 57.78 [52.92, 62.83] | 51.10 [47.15, 54.70] |
| All six folds | DT | 10.36 [7.85, 13.40] | 56.99 [51.31, 62.70] | 49.97 [46.36, 53.18] |
| All six folds | RF | 9.22 [7.16, 12.08] | 60.51 [55.62, 65.33] | 53.27 [50.10, 56.00] |
| All six folds | MLP | 9.93 [7.77, 12.76] | 61.90 [56.89, 66.61] | 54.51 [51.28, 57.25] |

## Data source

Counts and metrics were derived from [HAR70+](https://archive.ics.uci.edu/dataset/780/har70) by Aleksej Logacjov and Astrid Ustad (2023), [DOI 10.24432/C5CW3D](https://doi.org/10.24432/C5CW3D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Two-second windows and predictions were computed for this analysis.
