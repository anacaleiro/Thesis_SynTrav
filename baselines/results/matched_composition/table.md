# Information-matched baselines (mean ± std over seeds [3, 7, 13, 27, 42])

Lower is better (JSD). Same evaluator, population and zero-trip padding as SynTrav.

Composition-matched: every condition reweighted to the persona mix of each reference (unweighted ODiN sample), 50 weighted resamples per run, averaged.

## train_10provinces

| condition             | SD              | SI              | DARD            | DailyLoc        |
|:----------------------|:----------------|:----------------|:----------------|:----------------|
| SynTrav               | 0.0266 ± 0.0078 | 0.0388 ± 0.0037 | 0.4388 ± 0.0081 | 0.0547 ± 0.0047 |
| SMP (as reported)     | 0.0118 ± 0.0030 | 0.0520 ± 0.0028 | 0.3296 ± 0.0078 | 0.1336 ± 0.0043 |
| SMP | same pop        | 0.0143 ± 0.0038 | 0.0576 ± 0.0090 | 0.3722 ± 0.0100 | 0.0369 ± 0.0130 |
| SMP-tour              | 0.0150 ± 0.0054 | 0.0632 ± 0.0042 | 0.2844 ± 0.0050 | 0.3424 ± 0.0292 |
| SMP-matched           | 0.0202 ± 0.0037 | 0.0416 ± 0.0046 | 0.3822 ± 0.0157 | 0.0404 ± 0.0090 |
| Bootstrap person-days | 0.0145 ± 0.0033 | 0.0161 ± 0.0020 | 0.2663 ± 0.0058 | 0.0153 ± 0.0054 |

## holdout_utrecht

| condition             | SD              | SI              | DARD            | DailyLoc        |
|:----------------------|:----------------|:----------------|:----------------|:----------------|
| SynTrav               | 0.0265 ± 0.0069 | 0.0472 ± 0.0047 | 0.4274 ± 0.0055 | 0.0550 ± 0.0036 |
| SMP (as reported)     | 0.0148 ± 0.0040 | 0.0562 ± 0.0031 | 0.3367 ± 0.0052 | 0.1323 ± 0.0049 |
| SMP | same pop        | 0.0181 ± 0.0051 | 0.0622 ± 0.0090 | 0.3733 ± 0.0107 | 0.0347 ± 0.0133 |
| SMP-tour              | 0.0156 ± 0.0063 | 0.0620 ± 0.0043 | 0.2870 ± 0.0047 | 0.3369 ± 0.0267 |
| SMP-matched           | 0.0200 ± 0.0055 | 0.0410 ± 0.0039 | 0.3917 ± 0.0143 | 0.0394 ± 0.0087 |
| Bootstrap person-days | 0.0184 ± 0.0067 | 0.0189 ± 0.0019 | 0.2676 ± 0.0043 | 0.0156 ± 0.0018 |

## holdout_friesland

| condition             | SD              | SI              | DARD            | DailyLoc        |
|:----------------------|:----------------|:----------------|:----------------|:----------------|
| SynTrav               | 0.0481 ± 0.0086 | 0.0352 ± 0.0032 | 0.4932 ± 0.0093 | 0.0559 ± 0.0040 |
| SMP (as reported)     | 0.0272 ± 0.0029 | 0.0461 ± 0.0035 | 0.4182 ± 0.0082 | 0.1360 ± 0.0071 |
| SMP | same pop        | 0.0288 ± 0.0042 | 0.0504 ± 0.0085 | 0.4526 ± 0.0127 | 0.0376 ± 0.0102 |
| SMP-tour              | 0.0295 ± 0.0060 | 0.0603 ± 0.0043 | 0.3837 ± 0.0069 | 0.3343 ± 0.0301 |
| SMP-matched           | 0.0359 ± 0.0062 | 0.0390 ± 0.0055 | 0.4473 ± 0.0122 | 0.0416 ± 0.0105 |
| Bootstrap person-days | 0.0194 ± 0.0046 | 0.0135 ± 0.0023 | 0.3288 ± 0.0126 | 0.0171 ± 0.0072 |

## Trips per person (synthetic populations)

| condition             |   persons |   mean_trips |   share_zero |   mean_trips_nz |   share_even_nz |
|:----------------------|----------:|-------------:|-------------:|----------------:|----------------:|
| SynTrav               |     563.8 |        2.458 |        0.209 |           3.107 |           0.511 |
| SMP (as reported)     |     567.6 |        3.439 |        0     |           3.439 |           0.489 |
| SMP | same pop        |     563.8 |        2.883 |        0.212 |           3.66  |           0.518 |
| SMP-tour              |     563.8 |        6.351 |        0.211 |           8.05  |           0.558 |
| SMP-matched           |     563.8 |        2.512 |        0.212 |           3.187 |           0.468 |
| Bootstrap person-days |     563.8 |        2.644 |        0.209 |           3.344 |           0.633 |

## Coverage (share of reference respondents in groups with synthetic persons)

| condition             |   train_10provinces |   holdout_utrecht |   holdout_friesland |
|:----------------------|--------------------:|------------------:|--------------------:|
| SynTrav               |               1     |             1     |               1     |
| SMP (as reported)     |               0.994 |             0.993 |               0.991 |
| SMP | same pop        |               1     |             1     |               1     |
| SMP-tour              |               1     |             1     |               1     |
| SMP-matched           |               1     |             1     |               1     |
| Bootstrap person-days |               1     |             1     |               1     |
