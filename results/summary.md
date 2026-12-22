# Results

Placement error is the mean distance of the two parcel ends from where they should be, measured at the end of each 0.6 s hold. 8 parcels per arm.

## Mixed faults (40 arms: 31 faulty, 9 healthy; drift, offset, stuck, noise)

| Controller | Mean error (mm) | Within 1 mm | Within 10 mm | Off by >50 mm | Faults caught | Median catch (s) | Wrong swaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trust the encoder | 94.97 | 51.2% | 70.0% | 58 | - | - | 0 |
| Always backup | 8.95 | 5.3% | 63.4% | 0 | - | - | all joints |
| Residual threshold | 1.40 | 81.2% | 96.9% | 0 | 31/31 | 0.229 | 0 |
| LightGBM | 1.19 | 76.6% | 98.4% | 0 | 31/31 | 0.214 | 1 |
| **TabPFN (Tabby Senses)** | 1.53 | 77.2% | 97.2% | 0 | 31/31 | 0.176 | 1 |
| Oracle (instant swap) | 1.25 | 83.8% | 97.2% | 0 | 31/31 | - | 0 |

## Slow creep (30 arms: 22 with a 1-6 mrad/s drift, 8 healthy)

| Controller | Mean error (mm) | Within 1 mm | Within 10 mm | Off by >50 mm | Faults caught | Median catch (s) | Wrong swaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trust the encoder | 3.08 | 54.2% | 90.4% | 0 | - | - | 0 |
| Residual threshold | 0.45 | 89.6% | 99.6% | 0 | 22/22 | 2.139 | 0 |
| LightGBM | 1.35 | 86.7% | 96.2% | 0 | 22/22 | 1.015 | 1 |
| **TabPFN (Tabby Senses)** | 0.28 | 95.8% | 99.6% | 0 | 22/22 | 0.353 | 0 |
| Oracle (instant swap) | 0.25 | 95.4% | 99.6% | 0 | 22/22 | - | 0 |

## Few-shot (offline): F1 by number of logged rows, mean of 3 draws

Test set: 3,000 rows (900 faulty) from 30 arms the detectors never saw (seed 300).

| Logged rows | TabPFN | LightGBM | Residual threshold |
|---:|---:|---:|---:|
| 32 | 0.976 | 0.000 | 0.969 |
| 64 | 0.988 | 0.791 | 0.951 |
| 128 | 0.984 | 0.929 | 0.958 |
| 256 | 0.992 | 0.972 | 0.965 |
| 512 | 0.996 | 0.983 | 0.948 |
| 1024 | 0.996 | 0.989 | 0.957 |
