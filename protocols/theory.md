# Theory of the final version (version 2), one electrode

2026-12-23. Replaces 2026-12-22_T3.1b_theory.md, which belongs to the first protocol and stays as it was. Changes: the statistic contains the case that no other electrode is disturbed; Theorem 2 has a second condition; the target may be the
diagnosis; two remarks on calibration samples and populations that violate an assumption; the number that was called an estimate of the limit is called a reference value. Written for one electrode; sets of f electrodes work in the same way with
views without 2f electrodes.

## 1. Setting

$`x \in \mathbb{R}^{8 \times T}`$: the eight independent leads I, II, V1 to V6 that nine electrodes in order would have recorded. $`a_k \in \mathbb{R}^8`$: change of the leads per unit of extra potential at electrode $`k`$; for a limb electrode it
has an entry in every precordial lead because of the central terminal. What is recorded is

```math
y = x + a_F\, e^\top, \qquad F \in \{1, \dots, 9\}\ \text{unknown},\quad e \in \mathbb{R}^T\ \text{arbitrary}. \qquad (1)
```

Electrode motion, a displaced electrode, a lost contact, tremor, a pulse wave under the electrode and the potential of another person are all of this form. An interchange of two cables is not, two electrodes change.

For a set $`V`$ of electrodes let the rows of $`N_V`$ span the orthogonal complement of $`\{a_k : k \in V\}`$. The view without $`V`$ is $`u_V(y) = N_V\, y`$. From $`N_V a_F = 0`$ for $`F \in V`$:

```math
u_V(y) = u_V(x) \quad \text{whenever } F \in V, \text{ for every } e. \qquad (2)
```

This is the lead algebra that clinicians use when they look for the lead that a limb electrode spares. It is not new.

A classifier, fixed and not changed, decides $`D_l(x) \in \{0, 1\}`$ for the labels $`l = 1, \dots, L`$. $`D_l(x)`$ is not observed, only $`y`$ is. Aim: a statement on $`D_l(x)`$ whose error level holds for every $`e`$, or no statement.

## 2. The certificate

Two quantities are read from views. Neither has to be right for the guarantee; poor ones certify less.

- $`h_l(V)`$: log-odds that $`D_l(x) = 1`$ given the view without $`V`$, a ridge regression of the classifier's margin on its last hidden layer, one regression per view, one logistic scale per label.
- $`\lambda_j(S)`$: log-odds, from the fault decoder applied to the view without $`S`$, that electrode $`j`$ is disturbed, against that nothing is.

Null hypothesis for a positive statement, one for every suspect $`S`$ and label $`l`$:

```math
H(S, l): \quad F = S \ \text{ and } \ D_l(x) = 0 . \qquad (3)
```

Under the alternative another electrode is disturbed, or none, and the decision is positive. The statistic is the generalised likelihood ratio over these cases, read from the view without $`S`$:

```math
T^{+}(S, l) = \max\Bigl\{\, h_l(\{S\}),\ \max_{j \ne S}\bigl[\, h_l(\{S, j\}) + \mathrm{clip}(\lambda_j(S), -m, M)\, \bigr] \Bigr\}, \qquad 0 \le m,\ M < \infty . \qquad (4)
```

$`T^{-}(S, l)`$ is the same with $`-h_l`$. The first term is the case that no other electrode is disturbed. It costs nothing in level and is the reason why hardly anything is lost on clean recordings.

Calibration. $`x_1, \dots, x_n`$: clean recordings, one per patient, none used to fit $`h`$ or $`\lambda`$. The value that a wrong statement would need in recording $`i`$:

```math
W_i^{+}(S) = \max\{\, T_i^{+}(S, l) : D_l(x_i) = 0 \,\}, \qquad W_i^{-}(S) = \max\{\, T_i^{-}(S, l) : D_l(x_i) = 1 \,\}, \qquad (5)
```

minus infinity if there is no such label. The critical value $`c^{\pm}(S)`$ is the smallest $`c`$ with

```math
1 + \#\{\, i : W_i^{\pm}(S) > c \,\} \le \alpha\,(n + 1) . \qquad (6)
```

$`H(S, l)`$ is refuted if $`T^{+}(S, l) \gt c^{+}(S)`$. Label $`l`$ is certified positive if $`H(S, l)`$ is refuted for all nine $`S`$ and the negative statement is not, negative in the same way with $`T^{-}`$; otherwise it stays open.

    Input   recording y; matrices R_V for the 45 views; reader h; decoder; m, M; critical values c+(S), c-(S)
    1   for each view V:            h(V, .) <- reader_V(hidden layer of the classifier on R_V y)
    2   for each electrode S:       lambda(S, .) <- decoder(R_S y)
    3   for each label l and S:     T+ <- max( h({S}, l), max over j of h({S, j}, l) + clip(lambda(S, j), -m, M) );  T- the same with -h
    4   p(l) <- T+ > c+(S) for all S;   q(l) <- T- > c-(S) for all S
    5   l is certified positive if p and not q, negative if q and not p, else open

Special cases. $`m = M = 0`$: views alone. Only the first term of (4): one view per electrode, all nine have to agree; it keeps the level and guarantees nothing.

## 3. Theorem 1, level

Let $`x_1, \dots, x_n, x`$ be exchangeable, and let $`F`$ be fixed, or random and independent of the recordings. Then for every $`e`$, which may depend on $`x`$, on the calibration recordings, on the classifier, on $`h`$ and $`\lambda`$,

```math
P(\text{some } l \text{ is certified positive although } D_l(x) = 0) \le \alpha, \qquad P(\text{some } l \text{ is certified negative although } D_l(x) = 1) \le \alpha . \qquad (7)
```

The labels may depend on each other in any way. If $`W_i(S)`$ is replaced by its maximum over $`S`$, so that all suspects have one critical value, (7) also holds for an $`F`$ that is chosen with knowledge of $`x`$ and of everything else.

*Proof.* A wrong positive certificate for $`l`$ needs $`D_l(x) = 0`$ and $`T^{+}(F, l) \gt c^{+}(F)`$, so $`W^{+}(F) \gt c^{+}(F)`$ for the value $`W^{+}(F)`$ of the new recording. Every term of $`T^{+}(F, l)`$ is a function of $`u_{\{F\}}(y)`$, because $`u_{\{F, j\}}`$ is a function of $`u_{\{F\}}`$. By (2) it has
the value that it has for $`x`$, whatever $`e`$ is. So $`W^{+}(F)`$ is the same function of $`x`$ as $`W_i^{+}(F)`$ of $`x_i`$, and $`W_1^{+}(F), \dots, W_n^{+}(F), W^{+}(F)`$ are exchangeable. If $`W^{+}(F) \gt c^{+}(F)`$, its rank from above is at most $`\alpha (n + 1)`$ by (6), which has probability at most $`\alpha`$. The same with
$`W^{-}`$. For random $`F`$ independent of the recordings, condition on $`F`$. For $`F`$ chosen with knowledge, $`W^{+}(F)`$ is at most the maximum over $`S`$, a function of $`x`$ alone. $`\square`$

Notes. (a) Only the hypothesis of the electrode that is disturbed can be refuted wrongly to do harm, so nine suspects cost no level (intersection-union argument). The labels are paid for by the maximum in (5). (b) Both kinds together: at most $`2 \alpha`$. (c) $`\alpha`$ is an average over calibration samples. For continuous
statistics the level that one sample yields has a beta distribution with parameters $`k`$ and $`n + 1 - k`$, $`k = \lfloor \alpha (n + 1) \rfloor`$: for $`n = 764`$ mean 0.0497, central 90 % 0.037 to 0.063. With rank 29 in place of 38 the level is at most 0.05 for 95 % of the samples. (d) The bound is on "issued and wrong". The share of wrong ones among
the issued statements is measured, not guaranteed. (e) If $`F`$ depends on the recording, the first version can fail: with critical values per electrode and the worst electrode for each recording the measured error is 0.09 to 0.13 at $`\alpha = 0.05`$, with the common critical value 0.04 to 0.06 (conditions.py).

The largest possible error is observable. The event $`W^{+}(F) \gt c^{+}(F)`$ is a function of the clean recording. Its share on clean test recordings bounds the error of all waveforms at once.

**The diagnosis in place of the decision.** Nothing in the proof uses that $`D_l(x)`$ is a function of $`x`$. Let $`Y_l`$ be the diagnosis of the cardiologists, $`(x_i, Y_i)`$ exchangeable with $`(x, Y)`$. With $`Y`$ in (5) the bounds (7) hold for statements about $`Y_l`$, the errors of the classifier included. The price: diagnoses of the calibration
recordings, and fewer statements.

**Remark, disturbed recordings in the calibration sample.** If $`r`$ of the $`n`$ calibration recordings are disturbed in any way and the others are exchangeable with $`x`$, the bounds are $`\alpha (n + 1) / (n + 1 - r)`$. *Proof.* (6) holds for the $`n - r`$ clean ones alone, so the rank of $`W(F)`$ among $`n - r + 1`$ exchangeable values is at most
$`\alpha (n + 1)`$. $`\square`$ Measured, the level falls: disturbed recordings raise the critical values.

**Remark, groups.** Let every recording belong to a group that is known without the leads, such as the age group of the patient. If the critical values for $`x`$ are taken from the calibration recordings of its own group, (7) holds within every group. *Proof.* Given the groups of all recordings, those of one group are
exchangeable; the rest of the proof is the same with the size of the group in place of $`n`$. $`\square`$ This is calibration within groups as it is known for conformal prediction (Mondrian); the group must hold at least $`1 / \alpha - 1`$ recordings, and fewer recordings make the critical values more variable. Added 2026-12-23, 09:10.

**Remark, two disturbed electrodes.** Let $`y = x + \sum_{k \in F} a_k e_k^\top`$ with $`|F| \le 2`$, $`F`$ fixed or independent of the recordings. Take the 36 pairs as suspects: $`H(S, l)`$ says that $`F \subseteq S`$ and $`D_l(x) = 0`$, the statistic is $`h_l(S)`$ alone, the critical value of a pair comes from (5) and (6). A label is certified
positive if all 36 hypotheses are refuted and the negative statement is not. Then (7) holds for every $`e_1, e_2`$. *Proof.* There is a pair $`S \supseteq F`$. $`u_S(y) = u_S(x)`$, so $`h_l(S)`$ is that of the undisturbed recording, and the argument of the theorem applies to this $`S`$. $`\square`$ The 36 views are among those that the certificate
for one electrode computes anyway. Nothing is guaranteed for every waveform here: Theorem 2 would need the views without three and four electrodes (code/certificate/any_two.py).

**Remark, a population that violates (1).** If a share $`\pi`$ of the recordings has two or more disturbed electrodes, the share of recordings with a wrong certificate of a kind is at most $`(1 - \pi) \alpha + \pi q`$, $`q`$ the error among those recordings. $`q`$ is not bounded by the theorem; it is measured (section 6).

## 4. Theorem 2, what no waveform can take away

For $`S \ne F`$ and every $`e`$: $`T^{+}(S, l)`$ computed from $`y`$ is at least $`h_l(\{S, F\}) - m`$, a value of the clean recording. Hence a label is certified positive for every $`e`$ on electrode $`F`$ if

```math
h_l(\{S, F\}) - m > c^{+}(S) \ \text{for all } S \ne F, \qquad T^{+}(F, l) > c^{+}(F), \qquad T^{-}(F, l) \le c^{-}(F), \qquad (8)
```

all computed from $`x`$. The same for negative statements with the signs exchanged.

*Proof.* The term $`j = F`$ of (4) contains $`h_l`$ of a view without $`S`$ and $`F`$, which does not depend on $`e`$, plus at least $`-m`$. The two conditions on $`F`$ concern views without $`F`$. The last one makes sure that no waveform can complete the opposite statement, in which case neither would be issued. $`\square`$

$`g(F)`$, the share of positive decisions on clean recordings that satisfy (8), is measured on clean recordings without any artefact and is a lower bound of the certified share under every artefact on $`F`$. $`m`$ is what the evidence may take away: $`m = 0`$ gives the largest guarantee, $`m \gt 0`$ more certificates under visible artefacts. A counterpart for
position errors in navigation is called availability; certified recall of patch defences is one for labelled images.

## 5. Theorem 3, no procedure can guarantee more than the views without two electrodes show

Let $`P_d`$ be the law of $`x`$ given $`D_l(x) = d`$. Take any procedure whose probability of a positive certificate given $`D_l(x) = 0`$ is at most $`\alpha_0`$ for every disturbed electrode and every waveform, waveforms drawn at random given $`x`$ included. For $`S \ne F`$ with $`a_S, a_F`$ linearly independent let $`\beta_{SF}(\alpha_0)`$ be the power of the most
powerful test of level $`\alpha_0`$ of $`P_0`$ against $`P_1`$ that sees $`u_{\{S, F\}}`$ only. Then there is a waveform on $`F`$ for which

```math
P(\text{positive certificate for } l \mid D_l(x) = 1) \le \min_{S \ne F} \beta_{SF}(\alpha_0) . \qquad (9)
```

A procedure with the level of Theorem 1 is of this kind with $`\alpha_0 = \alpha / P(D_l = 0)`$.

*Proof.* Write $`x = L u + a_S s^\top + a_F t^\top`$ with $`u = u_{\{S, F\}}(x)`$ and unique $`s, t`$. Case 1: $`D_l(x) = 1`$ and $`F`$ is disturbed; the waveform replaces $`t`$ by a draw from $`P_0(t \mid u)`$, independent of $`s`$ given $`u`$. The observation has the law $`P_1(du) P_1(ds \mid u) P_0(dt \mid u)`$. Case 0: $`D_l(x) = 0`$ and $`S`$ is disturbed; the waveform replaces
$`s`$ by a draw from $`P_1(s \mid u)`$. The observation has the law $`P_0(du) P_0(dt \mid u) P_1(ds \mid u)`$. The ratio of the two laws is $`dP_1 / dP_0`$ at $`u`$. A positive certificate is a test of level $`\alpha_0`$ of case 0 against case 1. By the Neyman-Pearson lemma its power is at most that of the test based on the ratio, a function of $`u`$ alone. $`\square`$

What follows. The pair views that (4) uses are the ones the limit calls for. The limit itself needs the unknown laws. With the reader in place of the ratio one gets a *reference value*, what this reader could certify if only two suspects were left; a better reader raises it, so it is no limit for other procedures and is not called one.
Where the laws are known, in simulated arrays, the limit is computed exactly (simulation.py, 20 calibration samples per array). Nine redundant sensors: the guaranteed share is 1.00 at a noise of 0.05 to 0.2 of the signal, 0.92 against a limit of 1.00 at 0.5, 0.67 against 0.97 at 1.0.
For Gaussian leads with the mixing matrix of the ECG and a decision on a random direction it stays far below the limit, 0.00 to 0.06 against 0.22 to 0.48; on the two main axes of the leads it is 0.65 and 0.76 against 0.92 and 0.96. The sample size is not the reason: 100 to 3,200 calibration recordings change 0.91 to 0.92.
The loss comes from not knowing the two candidates and, for a small part, from the evidence term, without which the guaranteed share is 0.01 to 0.06 higher.

Ancestry. For binary detection with conditionally independent sensors of known law, Mo, Hespanha and Sinopoli (2014) obtained decision sets built from the measurements that remain after removal of $`2n`$ sensors. Theorem 3 is the counterpart for sensors that enter all channels through a mixing matrix and for unknown laws.

## 6. Theorem 4, test of the assumption

If (1) holds, the view without $`F`$ is a view of a clean recording. For every $`S`$ let $`Q^1_S, \dots, Q^R_S`$ be functions of the view without $`S`$ that are large if it does not look clean, $`q_r(S)`$ the critical value of $`Q^r_S`$ at level $`\alpha' / R`$ by rule (6), and $`K(y)`$ the electrodes $`S`$ with $`Q^r_S(y) \le q_r(S)`$ for all $`r`$. The recording is
withheld if $`K(y)`$ is empty. Then for every $`e`$: $`P(F \notin K(y)) \le \alpha'`$, so a recording with one disturbed electrode is withheld with probability at most $`\alpha'`$; the bounds (7) hold for what remains; and (8) with the condition $`Q^r_F(x) \le q_r(F)`$ guarantees a certificate that is not withheld.

*Proof.* $`Q^r_F(y) = Q^r_F(x)`$ by (2), exchangeable with the values of the calibration recordings; union over $`r`$. Withholding removes certificates and adds none. $`\square`$

Two scores, $`R = 2`$, $`\alpha' = 0.05`$: the alarm of the fault decoder, and the energy between the beats, the logarithm of the median over time of $`u^\top (N_S C N_S^\top)^{-1} u`$ with the lead covariance $`C`$ of clean recordings. In addition a recording with two or more leads without a signal is withheld: one electrode can silence two independent leads
only if they are proportional. What passes is not proven to have one disturbed electrode. The power is measured.

The idea that the residual without the faulty sensor is clean, and that more than one sensor is at fault if no single one explains the residual, is that of Dunia, Qin, Edgar and McAvoy (1996). The test gives it a finite-sample level.

## 7. Proposition, natural repeats

For a real disturbance $`D_l(x)`$ is never observed. Let $`r`$ be a clean ECG of the same patient recorded shortly before or after the disturbed one and $`(x', r')`$ a pair of clean ECGs of the site. Let $`(x, r)`$ have the law of $`(x', r')`$ at the same distance in time and let $`F`$ be independent of $`(x, r)`$ with weights $`w_F`$. Then for every $`e`$, which may
depend on $`x`$, $`r`$ and $`F`$,

```math
P(\exists l: \text{certified positive on } y,\ D_l(r) = 0) \le \sum_F w_F\, P(\exists l: H(F, l) \text{ refuted on } x',\ D_l(r') = 0),
```
```math
E\, \#\{l: \text{certified positive on } y,\ D_l(r) = 1\} \ge \sum_F w_F\, E\, \#\{l: (8) \text{ holds on } x' \text{ for } F,\ D_l(r') = 1\},
```

and the same for negative statements. *Proof.* A certificate needs the refutation of $`H(F, l)`$, which is the same for $`y`$ and $`x`$; (8) is a function of $`x`$ and implies the certificate. Both are functions of $`(x, r, F)`$, whose law is that of $`(x', r', F)`$. $`\square`$

Both right-hand sides are measured on clean pairs without any artefact. An observed value outside them means that more than one electrode was disturbed, or that patients with a disturbed ECG differ more from one ECG to the next than patients with two clean ones.

## 8. What is published and what is added

| Part | Published | Added here |
|---|---|---|
| Views that an electrode cannot reach | lead algebra; reconstruction of a suspected sensor from the others (Dunia et al. 1996); one solution per suspect in satellite navigation, no limit on the size of the fault (Joerger et al. 2016) | used as the reason why clean calibration stays valid |
| Critical values from ranks of clean recordings | conformal p-values (Bates et al. 2023); clean calibration plus worst case over a set of changes (Gendler et al. 2022; Zargarbashi et al. 2024); calibration on data masked like the test point (Zaffran et al. 2023) | the worst case over an unbounded set of changes is exact and costs nothing; one critical value per suspect |
| All suspects refuted, no price for their number | tests of partial conjunctions and set-valued identification (Kang et al. 2022; Bogomolov 2023); navigation divides its budget among the suspects | statistic (4) for a composite alternative |
| Statement about the clean version of a received input | patch defences for images (Yatsura et al. 2023 and others), deterministic, for a defended classifier or with true labels; a level from clean calibration for changes of bounded size (Zargarbashi et al. 2026) | the level for one source at an unknown position that may have recorded anything, all labels under one level |
| Same decision if the state of the sensors were known | same-decision probability (Darwiche and Choi 2010; Chen et al. 2013), known error model and prior | no assumption on what is recorded, a level over recordings |
| A share that survives every attack | certified recall of patch defences; availability in navigation | measured on clean recordings of a site for a statement that carries a level |
| Removal of two sources | control under sensor attacks (Fawzi et al. 2014), binary detection (Mo et al. 2014), double masking (Xiang et al. 2022) | Theorem 3 for a mixing matrix and unknown laws |

Not claimed: the first certificate for a multi-label classifier (PatchDEMUX, 2025), one source for all labels (the same), the first run-time statement about a clean version, a level from clean calibration as such (Zargarbashi et al. 2026), the lead algebra, the rank rule.

## 9. To be stated with care

- "Certificate" means: the unchanged classifier would have decided the same on the undisturbed recording. It does not mean that the decision is right, unless the certificate is calibrated for the diagnosis.
- At most one disturbed electrode, additive model (1), electrode independent of the recording, calibration ECGs that stand for the clean ECGs of the site. The last two are about clean ECGs and electrodes, not about artefacts.
- The level holds on average over recordings, not for every group: on PTB-XL fold 9 the error of patients above 80 years is 0.110 and 0.112 at $`\alpha = 0.05`$, mean of three networks, below 65 years 0.026 to 0.032. With critical values from the age group it is 0.058 and 0.054 (by_age.py); the guaranteed share of the oldest falls from 0.439 to 0.347 and from 0.788 to 0.691.
- A rare finding contributes little to $`W^{-}`$; the share of its positive decisions that are certified negative can exceed $`\alpha`$. Calibration label by label is the strict version and needs about $`1 / (\alpha P(D_l = 1))`$ clean recordings.
