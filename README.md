# Conformal certificates for ECG classifiers under an unknown electrode fault

Code, trained networks, derived data and result tables of the article
*Conformal certificates for ECG classifiers under an unknown electrode fault* (Davut Ari).

One electrode of a 12-lead ECG may record something arbitrary, and nobody knows which one. For every diagnosis of an unchanged classifier the certificate states whether the decision on the
undisturbed recording is positive or negative, or leaves it open. A statement is issued if it is supported whichever electrode is disturbed: each suspected electrode is removed in turn, alone and
together with every other one, and the hypothesis that the opposite decision was taken has to be rejected against critical values from undisturbed recordings. The share of recordings with a wrong
statement of each kind is at most 5 % on average over recordings and calibration samples, whatever the disturbed electrode records.

## What is here

| Folder | Content |
|---|---|
| `code/certificate/` | method, comparators, all analyses, figures and tables; `certificate.py` holds the statistic, `geometry.py` the views, `reader.py` the reader, `assumption.py` the test for more than one disturbed electrode |
| `code/certificate_v1/` | the version that was read in the first frozen test |
| `code/src/`, `code/prep/`, `code/novelty/` | networks and noise models, preparation of the recordings, selection and download of MIMIC-IV-ECG |
| `code/jobs/` | every command of the study in the order in which it runs, and the script that runs a list |
| `protocols/` | both frozen protocols as they were when the closed data were opened, `log.md` with the times of freezing and of every reading of closed data, and the theorems with their proofs |
| `records/` | identifiers of the recordings drawn from MIMIC-IV-ECG and from the five databases, with their role |
| `results/experiments/` | weights of the networks |
| `results/certificate/released/` | reader weights, critical values, decision thresholds, and for every ECG and rule the statements |
| `results/certificate/` | result tables; `report/` has them in the form of the article |

SHA-256 of the protocols: first `9fc07542ceec77027447c80b78f7c03c43f898d2b0d9ddf8e34416938450cdea`, frozen 2026-12-23 02:36; second `455a5b1ac9b60d9b2a470f1e5129a1e0dbb4ecaa7dcd3c23a1295b91c404ff9c`, frozen 2026-12-23 07:04
(local time, UTC+3). The second one lists the SHA-256 of every script and network that its reading uses. The freezing was internal, and so were the reviews that the second protocol mentions.

## Check the tables without the recordings

```
python code/certificate/verify_released.py results/certificate
```

It computes the shares and errors of every rule from the statements in `results/certificate/released/` and compares them with the stored tables. It needs numpy and pandas and takes about a minute.

## Data

All data are public and not part of this repository.

| Data set | Address | Folder expected under `data/raw/` |
|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | `ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` |
| PhysioNet/CinC Challenge 2021, training set 1.0.3 (Georgia, Chapman-Shaoxing, Ningbo, CPSC 2018) | https://physionet.org/content/challenge-2021/1.0.3/ | `challenge2021/training/` |
| SPH, Shandong Provincial Hospital | https://doi.org/10.6084/m9.figshare.c.5779802.v1 | `sph/` with `metadata.csv` and `records/*.h5` |
| MIMIC-IV-ECG 1.0, `machine_measurements.csv` and the records listed in `records/` | https://physionet.org/content/mimic-iv-ecg/1.0/ | `mimic-iv-ecg-1.0/` |
| MIT-BIH Noise Stress Test Database 1.0.0 | https://physionet.org/content/nstdb/1.0.0/ | `nstdb/mit-bih-noise-stress-test-database-1.0.0/` |

## Repeat the study

Python 3.10 with the packages of `requirements.txt`; no GPU is needed. Run from the repository root.

1. Prepare the recordings (100 Hz, 10 s, 0.5 to 40 Hz, mV):
   ```
   python code/prep/download_challenge2021.py data/raw/challenge2021
   python code/prep/preprocess.py
   python code/prep/duplicate_audit.py
   python code/prep/preprocess.py --sources sph
   ```
2. Select, download and prepare the records of MIMIC-IV-ECG. `machine_measurements.csv` has to be in the folder first.
   ```
   python code/novelty/mimic_records.py select data/raw/mimic-iv-ecg-1.0
   python code/novelty/mimic_download.py data/raw/mimic-iv-ecg-1.0
   python code/novelty/mimic_records.py prepare data/raw/mimic-iv-ecg-1.0
   python code/novelty/mimic_second.py data/raw/mimic-iv-ecg-1.0
   python code/novelty/mimic_download.py data/raw/mimic-iv-ecg-1.0/second
   ```
3. Networks. The weights are here, so this step can be left out.
   ```
   python code/src/isolation_wide.py --seed 0                                        # also seeds 1 and 2
   python code/src/classifier_headroom.py --augment --real_noise --seed 0            # also seeds 1 and 2
   python code/src/classifier_headroom.py --seed 0                                   # trained without electrode faults, also seeds 1 and 2
   python code/src/classifier_headroom.py --arch resnet --augment --real_noise --seed 0   # residual network
   ```
4. The six lists of `code/jobs/`, one after another:
   ```
   python code/jobs/run_jobs.py code/jobs/1_development.txt logs/1 --jobs 7
   ```
   On a laptop with four cores the lists take about a day. Finished parts are kept, so a list can be started again.

A comment in `code/certificate_v1/study.py` says that the covariance of the leads was estimated without recordings that carry a quality note; it was estimated from all recordings of folds 1 to 7. The snapshot
is kept as it was read; the comment is correct in `code/certificate/study.py`.

## Licence

Code and networks: MIT, see `LICENSE`. Files made from MIMIC-IV-ECG (`records/mimic_*.csv` and the files named `mimic_*` or `natural/` under `results/certificate/`): Open Database License 1.0, the licence of the
source. The data sets keep their own licences.
