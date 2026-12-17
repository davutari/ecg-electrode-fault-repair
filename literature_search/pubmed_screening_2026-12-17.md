# PubMed search for the novelty statement, 2026-12-17

Purpose: document the search behind the statement of section 2.4 of the manuscript that no study was found which
isolates the faulty electrode, estimates the clean leads from the directions free of the fault and compares this with
augmentation in front of a diagnostic classifier.

Database: PubMed, searched through the NCBI E-utilities on 17 December 2026, all fields, no date or language limit.
Queries, hits and PMIDs: `pubmed_2026-12-17.json`. Screening of all 168 records by title and abstract, with the
closest records marked: `pubmed_screening_2026-12-17.csv` (bibliographic fields only; the abstracts are in PubMed).

| Query | Topic | Hits |
|---|---|---|
| Q1 | ECG, electrode, artifact/noise/fault, 12-lead, reconstruction/correction/repair | 9 |
| Q2 | analytical redundancy / parity relations / parity space / fault isolation, ECG | 22 |
| Q3 | ECG, electrode motion / motion artifact, deep learning, classification, robustness | 5 |
| Q4 | ECG, lead reconstruction, noise/artifact/fault/signal quality/missing | 84 |
| Q5 | ECG, electrode faulty/detached/lead-off/poor contact, detection/identification/localisation | 54 |
| Q6 | ECG, 12-lead, data or noise augmentation, noise/artifact, electrode/lead, robustness | 1 |
| All | after removal of duplicates | 168 |

Screening on title and abstract against the criterion above: no record met it. Q2 is dominated by obstetric
"parity" (PubMed maps the word to the MeSH term); Q4 by cardiac imaging. Closest records, none of which names a
faulty electrode and repairs it before a classifier:

- PMID 15132364, Nelwan et al 2004, J Electrocardiol, doi:10.1016/j.jelectrocard.2003.10.004: reconstruction of
  absent, noisy or defective precordial leads from reduced lead sets; already cited (Nelwan2004).
- PMID 24460414, Naseri and Homaeinezhad 2015, Comput Methods Biomech Biomed Engin,
  doi:10.1080/10255842.2013.875163: signal quality from the agreement with a reconstructed target lead (detection only).
- PMID 42434145, Obianom et al 2026, Front Cardiovasc Med, doi:10.3389/fcvm.2026.1827352: lead reconstruction
  robust to added noise without a denoising step; no fault isolation, no classifier comparison.
- PMID 40711902, Rajotte et al 2026, IEEE J Biomed Health Inform, doi:10.1109/JBHI.2025.3592852: statement
  classification from lead subsets and reconstruction of missing chest leads; no faults.
- PMID 39197474, Serinagaoglu Dogrusoz et al 2024, Physiol Meas, doi:10.1088/1361-6579/ad74d6, and PMID 32123686
  (CinC 2019): interpolation of bad leads in ECG imaging; body surface maps, not the 12-lead ECG.

Not searched: Scopus, Web of Science, IEEE Xplore, Google Scholar. One screener, no second reviewer. The statement
in the manuscript says so.
