# Electrode-level fault isolation and soft linear repair for 12-lead ECG classification

Code, trained models and result tables of the article
*Electrode-level fault isolation and soft linear repair as a front end for robust 12-lead ECG classification*
(Davut Ari, submitted to Medical Engineering & Physics).

A disturbed electrode corrupts several leads of the 12-lead ECG at once. The front end models faults at the
electrode through the electrode-to-lead matrix: a convolutional decoder names the faulty electrode from whitened
leads and their projections on the nine electrode signatures, and a training-free soft linear estimator removes the
electrode's contribution before an unchanged classifier reads the recording. For several faulty electrodes, a
multi-label decoder names the set of faulty electrodes, whose contributions are removed jointly.

## Data

All data are public, on PhysioNet and figshare, and are not part of this repository.

| Data set | Address | Folder expected under `data/raw/` |
|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | `ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` |
| PhysioNet/CinC Challenge 2021, training set 1.0.3 (Georgia, Chapman-Shaoxing, Ningbo, CPSC 2018, CPSC 2018-Extra) | https://physionet.org/content/challenge-2021/1.0.3/ | `challenge2021/training/` |
| MIT-BIH Noise Stress Test Database 1.0.0 | https://physionet.org/content/nstdb/1.0.0/ | `nstdb/mit-bih-noise-stress-test-database-1.0.0/` |
| PhysioNet/CinC Challenge 2011, set A | https://physionet.org/content/challenge-2011/1.0.0/ | `cinc2011/set-a/` |
| SPH, Shandong Provincial Hospital (Liu et al 2022, Scientific Data 9:272) | https://doi.org/10.6084/m9.figshare.c.5779802.v1 | `sph/` with `metadata.csv` and `records/*.h5` |

`code/prep/download_challenge2021.py data/raw/challenge2021` fetches the external Challenge 2021 sources; keep the
number of parallel connections low, PhysioNet blocks clients that open many.

## Environment

Python 3.10 with the packages of `requirements.txt`. All results were computed on a CPU-only laptop
(Intel Core i7-5700HQ, 16 GB RAM); no GPU is needed.

## Reproduction

Run from the repository root.

1. Prepare the signals (12 leads in standard order, 100 Hz, 10 s, 0.5-40 Hz band-pass, float16, mV):
   ```
   python code/prep/preprocess.py
   python code/prep/duplicate_audit.py
   python code/prep/preprocess.py --sources sph
   ```
   This writes `data/processed/<source>_X.npy`, `<source>_meta.parquet` and `excluded.csv`. Other locations can be
   given with the environment variables `ECG_PROCESSED` and `PTBXL_DIR` (see `code/src/config.py`).
2. Train the decoder and the classifiers, three seeds each (models of all runs are in `results/experiments/`, so
   this step can be skipped):
   ```
   python code/src/isolation_wide.py --seed 0      # also --seed 1, --seed 2
   python code/src/classifier_headroom.py --augment --real_noise --seed 0            # also seeds 1, 2
   python code/src/classifier_headroom.py --augment --real_noise --arch resnet --seed 0
   python code/src/train_multilabel.py             # multi-label decoder, seeds 0, 1, 2
   python code/src/tune_multilabel.py              # its thresholds on fold 8 -> results/multilabel_thresholds.csv
   ```
3. Main table, PTB-XL fold 9 (development), the held-out PTB-XL fold 10 and the external databases:
   ```
   python code/src/repair_noise_seeds.py --baseline augreal --decoder wide --repair_other --noise_half second
   python code/src/repair_noise_seeds.py --baseline augreal --decoder wide --repair_other --noise_half second --test_fold 10
   python code/src/repair_noise_seeds.py --baseline augreal --decoder wide --repair_other --noise_half second --source georgia
   python code/src/repair_noise_seeds.py --baseline augreal --decoder wide --repair_other --noise_half second --arch resnet
   ```
   (`--source` also `chapman_shaoxing`, `cpsc_2018`, `ningbo`.) Fold 10 was held out until the configuration was
   fixed and evaluated once (`results/repair_noise_augreal_wide_other_second_half_fold10.csv`).
4. Further analyses of the article:

| Script | Analysis | Output in `results/` |
|---|---|---|
| `syndrome_check.py` | redundancy of the stored recordings | `syndrome_check.csv` |
| `isolation_linear.py`, `isolation_learned.py`, `isolation_cnn.py`, `isolation_real_noise.py`, `isolation_seeds.py` | development of the decoder | `isolation_*.csv` |
| `isolation_swap.py`, `isolation_mondrian.py`, `repair_interchange.py`, `repair_interchange_ext.py` | electrode interchange | `isolation_swap*.csv`, `repair_interchange*.csv` |
| `fault_curve.py` | one to three faulty electrodes, number of passes | `fault_curve.csv`, `fault_curve_p*.csv` |
| `fault_curve_joint.py` | one to three faulty electrodes, multi-label decoder with joint repair | `fault_curve_joint.csv` |
| `sph_test.py` | external test with several faulty electrodes on SPH (evaluated once) | `sph_test.csv` |
| `per_electrode.py`, `strata.py` | gain by electrode, label and sex | `per_electrode.csv`, `per_label.csv`, `sex_strata.csv` |
| `repair_fidelity.py`, `repair_variance_check.py`, `repair_gain_variant.py` | fidelity of the repaired signals | `repair_fidelity.csv`, `repair_variance_*.csv`, `repair_gain_variant.csv` |
| `real_faults.py`, `residual.py`, `detector_compare.py`, `detector_fusion.py`, `cinc2011.py` | recordings with real faults or quality notes | `real_faults*.csv`, `detector_*.csv`, `cinc2011.csv` |
| `cost.py` | size and computing time | `cost.csv` |
| `data_summary.py` | description of the data | `data_summary.csv`, `label_prevalence.csv` |
| `make_figures.py` | figures 2 to 6 and S1 of the article; figure 3 (`fig_example`) needs the prepared signals; figure 1 is a TikZ drawing of the manuscript | `manuscript/figures/` |

`code/src/front_end.py` holds the final configuration of the front end used by these analyses, and
`code/src/multilabel.py` the multi-label decoder and the joint repair (`FrontEnd(multilabel=True)`).

## Duplicates and literature search

`results/duplicate_audit.csv` lists the duplicate pairs found by `code/prep/duplicate_audit.py` (identical lead II,
or a correlation above 0.99 between normalised 250-point summaries of lead II): 71 pairs between Chapman-Shaoxing
and Ningbo and 10 within CPSC 2018, which the article reports and did not remove, and 352 pairs between CPSC 2018 and
CPSC 2018-Extra, a source not tested in the article.

`literature_search/` documents the PubMed search behind the statement on related work in the article: the six
queries with their hits and PMIDs, the screening of all 168 records by title and abstract, and the search log.

## Licence

MIT, see `LICENSE`. The data sets keep their own licences.
