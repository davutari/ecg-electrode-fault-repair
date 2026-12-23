# Log of the two frozen protocols and of the readings of closed data

Extract of the project log, abridged for this repository. All times are local (UTC+3) on 23 December 2026. The freezing was internal; no third party holds a time stamp. The reviews that the second protocol and
some scripts mention were internal and took place before the manuscript was written. "Post hoc" marks a reading that was added after the scored one. No setting of the method was chosen from such a
reading, and the method was not changed after the second protocol had been frozen.

## First protocol: disturbed and undisturbed ECGs of the same patient, MIMIC-IV-ECG

| Time | Entry |
|---|---|
| 00:26 to 01:45 | 11,508 records of the first set downloaded; the checksums of all signals are correct. |
| 01:45 | Critical values count recordings, once each, in place of decisions. Changed before any waveform of MIMIC-IV-ECG had been given to a network. |
| 02:08 | Role `develop` read. With the decision on the repeat as the target, 0.044 of the positive decisions were certified. The target became the decision on the undisturbed version of the same ECG, as in the theory. |
| 02:36:19 | **First protocol frozen**, SHA-256 `9fc07542ceec77027447c80b78f7c03c43f898d2b0d9ddf8e34416938450cdea`. |
| 02:37 | **Role `confirm` scored once** with version 1 of the statistic and training seed 0; 810 of 823 pairs are usable. H1, H2 and H3 hold for both kinds of certificates. |
| 02:38 to 02:47 | Analyses that the protocol lists without a test: other readers, alpha 0.10, critical values per label, roles `reversal` (54 pairs) and `whole` (297 ECGs). In the role `whole` the certificate fails: 220 of these ECGs have at least seven leads without a signal. |
| 02:41 to 03:15 | Test of the assumption of one disturbed electrode added after the reading, chosen on PTB-XL fold 9 and on undisturbed ECGs of the hospital with injected artefacts; then read on `confirm` and `whole`, post hoc. |
| 03:16 to 04:26 | Role `confirm` with training seeds 1 and 2, listed in the protocol without a test: all three hypotheses hold. |
| 03:25 to 03:50 | Leakage audit passed. One ECG is stored under two patient identifiers, once among the ECGs of the reader and once among those of the critical values; without it no critical value and no certificate on `confirm` changes. |

## Between the protocols, development data only

| Time | Entry |
|---|---|
| 04:52 | Version 2 of the statistic: the case that no other electrode is disturbed is included (j = S), m = 1 and M = 2 in place of m = M = 2. |
| 06:01 | Error in the decision thresholds found and corrected: the search had covered the upper half of the margins only. The first test keeps its thresholds and its numbers, see `code/certificate_v1/`. The choice of m and M was not repeated. |
| 06:15 to 06:45 | Two of the six artefacts that no calibration sees were replaced; no result on the new ones was known. The arterial pulse now has about 0.19 mV, within the published heights, and 0.75 mV in place of 1.5 and 2.9 mV. At 06:36, 3,600 recordings of each of the five databases were drawn; nothing of the certificate had been computed on them. |
| 06:51 | PTB-XL fold 9 read with all fifteen artefacts and three training seeds. The criterion of D1 was set to 0.08 after this reading. |

## Second protocol: PTB-XL fold 10, five databases, second set of pairs

| Time | Entry |
|---|---|
| 07:04:12 | **Second protocol frozen**, SHA-256 `455a5b1ac9b60d9b2a470f1e5129a1e0dbb4ecaa7dcd3c23a1295b91c404ff9c`, with the SHA-256 of 65 files. |
| 07:05 | Leakage audit passed: the 65 files unchanged, no patient in two folds, no copy between parts (largest correlation 0.839), no output on closed data. |
| 07:06 to 12:03 | **Fold 10 and the five databases read once**, three training seeds; first output 07:17:02. H1 and H2 hold. H3 fails in its third part: 0.080 fewer positive decisions than the margin after repair, lower limit -0.147, required above -0.10. H4 follows H3 in the fixed order and was not tested. D1 holds. |
| 09:24 to 09:35 | 1,508 records of the second set downloaded; the checksums of all signals are correct. |
| 10:13 to 10:32 | **Second set of pairs read once**, three training seeds. N1 and N2 hold. One ECG of a pair of the role `warning` is stored under another patient identifier among the ECGs of the critical values; without this pair the limits move by at most 0.001. |
| 12:06 | Leakage audit repeated, passed. |

## Readings of closed data after the scored ones

| Time | Data | Entry |
|---|---|---|
| 07:05 to 09:20 | `confirm`, `reversal`, `whole` | Post hoc. Version 2 on the pairs of the first set, strength of the disturbances, condition of Theorem 1 on the disturbed patients, natural proportions of the statements (`agreement.py`, `checks.py`, `exchange.py`). |
| 10:36 to 11:07 | both sets of pairs | Post hoc. Size of the disturbances, test of the assumption and rule for two electrodes, natural proportions of the statements (`unknown_size.py`, `assumption_study.py`, `any_two.py`, `checks.py`). |
| 12:05 to 12:17 | fold 10, five databases | Cause of the failure of H3; readers and critical values of the site or of PTB-XL, listed in the protocol without a test (`second_extra.py`, `site_readers.py`). |
| 12:10 to 12:15 | fold 10, five databases | Critical values within groups of age and the rule for two electrodes, post hoc; stricter critical values, listed in the protocol without a test (`by_age.py`, `any_two.py`, `second_extra.py`). |
| 12:57 to 13:00 | fold 10, five databases | Post hoc. Levels from 0.01 to 0.20, rules at equal shares of wrong statements (`levels.py`). |
| 15:58 to 16:57 | fold 10, five databases, `confirm` | Post hoc. Second calibration of the margins, per artefact, and the length of its list of artefacts; labels; test of the assumption; hospital with everything from PTB-XL; named electrode at equal distances in time (`library.py`, `by_label.py`, `closed_more.py`, `premise.py`). |

The leakage audit (`code/certificate/audit.py`) was repeated at 15:22, 17:07, 18:53, 19:17 and 21:27 and passed each time: the 65 files unchanged, every output file on fold 10 and the five databases written after the freezing, 396 files since 17:07.
