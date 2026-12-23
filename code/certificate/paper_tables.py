"""Tables of the manuscript as LaTeX tabulars. Every number comes from the tables of report.py, so that the notes, the supplement and the manuscript show the same ones.

Usage: paper_tables.py <folder> [names ...]      writes <folder>/<name>.tex
"""
import argparse
from pathlib import Path

from report import TABLES

PAPER, OPEN = {}, "--"
BOUND = (("certificate", "Certificate"), ("without evidence", r"\quad without evidence term"), ("without pair views", r"\quad without pair views"), ("one view per electrode", "One view per electrode"))
MARGIN = (("output margin, joint", "Output margin, joint"), ("output margin, per artefact", "Output margin, per artefact"), ("margin after repair, joint", "Margin after repair, joint"),
          ("margin after repair, per artefact", "Margin after repair, per artefact"))
NONE = (("no protection", "No protection"),)


def paper(name):
    def keep(f):
        PAPER[name] = f
        return f
    return keep


def source(name, key=lambda r: r[0]):
    """Rows of a table of report.py by key, without the key column."""
    return {key(r): r for r in TABLES[name]()[1]}


def cell(v):
    v = str(v).strip()
    return OPEN if v in ("", "nan", OPEN) else f"$-${v[1:]}" if v.startswith("-") else v


def pair(r, i, j=None):
    return [cell(r[i]), cell(r[i + 1 if j is None else j])]


def tabular(align, head, rows):
    """head: lines of the head as they stand; a row that is a string stands as it is (rules, headings of a block)."""
    body = [r if isinstance(r, str) else " & ".join(cell(q) for q in r) + r" \\" for r in rows]
    return "\n".join([rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", ""])


def block(text, columns):
    """Heading of a block of rows."""
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def spans(first, groups, width=2):
    """Head with one line of groups over columns of equal number and a rule under each group; "|" in a name begins a second line."""
    at, top, rules = 1 + len(first), [*[""] * len(first)], []
    for g in groups:
        g = rf"\shortstack{{{g.replace('|', chr(92) * 2)}}}" if "|" in g else g
        top.append(rf"\multicolumn{{{width}}}{{c}}{{{g}}}")
        rules.append(rf"\cmidrule(lr){{{at}-{at + width - 1}}}")
        at += width
    return [" & ".join(top) + r" \\", " ".join(rules)]


@paper("closed")
def closed():
    r = source("methods_closed")
    head = [*spans([""], ["Stated,|fifteen artefacts", "Stated,|undisturbed", "Wrong,|nine artefacts", "Wrong,|six new artefacts"]), "Rule & " + " & ".join(["pos.", "neg."] * 4) + r" \\"]
    rows = lambda rules: [[name, *(r[q][1:9])] for q, name in rules]
    return tabular("lcccccccc", head, [block("Calibrated on clean ECGs, bound for every waveform on one electrode", 9), *rows(BOUND), r"\addlinespace", block("Calibrated on nine artefacts, bound for these", 9), *rows(MARGIN),
                                       r"\addlinespace", block("Without a bound, and with the disturbed electrode known", 9), *rows(NONE), ["Electrode known", *r["electrode known"][1:9]]])


@paper("sites")
def sites():
    s, h = source("sites"), TABLES["hypotheses"]()[1]
    limit = {(q[0], q[1]): q for q in h}
    pick = lambda name: limit[next(k for k in limit if k[1].startswith(name))]
    e = [pick(f"error, {k}") for k in ("positive", "negative")]
    g = [pick(f"guaranteed share, {k}") for k in ("positive", "negative")]
    d = [pick(f"certificate minus {k}") for k in ("one view", "output margin", "margin after repair")]
    diff = lambda r: [f"{r[5] - r[k]:+.3f}".replace("+", "") for k in (6, 7, 9)]                # one view, output margin and margin after repair with the joint calibration, as frozen
    head = [" & ".join(["", r"\multicolumn{2}{c}{Error for every waveform}", r"\multicolumn{2}{c}{Guaranteed}", r"\multicolumn{3}{c}{Positive decisions stated, certificate minus}"]) + r" \\", r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-8}",
            r"Data set & pos. & neg. & pos. & neg. & one view & output margin & margin after repair \\"]
    rows = [[k, *(f"{q:.3f}" for q in r[1:5]), *diff(r)] for k, r in s.items() if k != "mean"]
    clean = lambda v: v.replace("<", "$<$ ").replace(">", "$>$ ").replace("  ", " ").replace(" -", " $-$")
    return tabular("lccccccc", head, [*rows, r"\midrule", ["Mean", *(q[2] for q in (*e, *g, *d))], [r"One-sided 95\,\% limit", *(q[4] for q in (*e, *g, *d))], ["Criterion", *(clean(q[5]) for q in (*e, *g, *d))]])


@paper("conditions")
def conditions():
    mean = lambda v: v.split(" ")[0]
    c, z, v = source("calibration", lambda r: (r[0].split(",")[0], r[1])), source("sizes", lambda r: (r[0], str(r[1]))), source("versions")
    a = source("by_age_closed", lambda r: (r[0], r[1]))
    size = lambda n: [f"{n} clean ECGs of the site", *(z["reader of PTB-XL", str(n)][k] for k in (2, 4, 6, 7))]
    head = [*spans([""], ["Error for every waveform", "Guaranteed"]), r"Critical values & pos. & neg. & pos. & neg. \\"]
    five, hospital = "five databases", "MIMIC-IV-ECG"
    rows = [block("Where the clean ECGs come from, five databases", 5),
            ["Reader and critical values from the site", *map(mean, c[five, "clean ECGs of the site for reader and critical values"][2:6])],
            ["Critical values from the site, reader from PTB-XL", *map(mean, c[five, "reader of PTB-XL, critical values of the site"][2:6])],
            ["Everything from PTB-XL", *map(mean, c[five, "everything from PTB-XL"][2:6])],
            r"\addlinespace", block("The same, hospital", 5),
            ["Reader and critical values from the hospital", *map(mean, c[hospital, "reader and critical values of the hospital"][2:6])],
            ["Everything from PTB-XL", *map(mean, c[hospital, "everything from PTB-XL"][2:6])],
            r"\addlinespace", block("Number of ECGs, reader from PTB-XL, mean of 200 draws", 5), size(50), size(100), size(400), size(800),
            r"\addlinespace", block("Patients of 80 years and above, five data sets", 5),
            ["One set of critical values", *map(mean, a["80 and above", "one set of critical values"][5:9])],
            ["Critical values of the age group", *map(mean, a["80 and above", "critical values of the age group"][5:9])],
            r"\addlinespace", block("Stricter versions, six data sets", 5),
            [r"Level for 95\,\% of the calibration samples", *(mean(v["95 % of the calibration samples"][k]) for k in (3, 4, 1, 2))],
            ["Electrode chosen with knowledge of the ECG, common critical value", *(mean(v["electrode chosen with knowledge"][k]) for k in (5, 6, 1, 2))]]
    return tabular("lcccc", head, rows)


@paper("repeats")
def repeats():
    """The natural pairs, all labels and without sinus rhythm: positive decisions stated, share of the positive statements that the repeat does not confirm, share of the findings of the repeat that are stated as absent."""
    t = source("pairs_labels", lambda r: (r[0], r[1], r[2]))
    head = [*spans([""], ["Stated, positive", "Not confirmed", "Missed"], 2), r"Rule & all labels & without SR & disturbed & clean pair & disturbed & clean pair \\"]
    shown = [q for q in (*BOUND, *MARGIN, *NONE) if q[0] not in ("without evidence", "without pair views")]
    rows = []
    for pairs, text in (("test pairs", "Electrode named by the device, 810 patients"), ("warning without a lead", "Warning without a lead, 297 patients")):
        a, b = (lambda q: t[pairs, "all labels", q]), (lambda q: t[pairs, "without sinus rhythm", q])
        rows += [*([r"\addlinespace"] if rows else []), block(text, 7), *([n, a(q)[3], b(q)[3], *a(q)[5:9]] for q, n in shown)]
        rows.append(["Undisturbed ECG, all decisions", a("undisturbed ECG, all decisions")[3], b("undisturbed ECG, all decisions")[3], OPEN, a("undisturbed ECG, all decisions")[5], OPEN, a("undisturbed ECG, all decisions")[7]])
    return tabular("lcccccc", head, rows)


@paper("library")
def library():
    """Closed data, network in use: what the margins state and how often they are wrong, by the artefacts in their calibration; certificate and one view beside them."""
    t = [r for r in TABLES["library"]()[1] if r[0] == "six closed data sets"]
    head = [*spans(["", ""], ["Stated", "Largest wrong share, positive"]), r"Rule & Calibration & pos. & neg. & nine artefacts & six further ones \\"]
    text = {"none": "clean ECGs only", "nine kinds": "nine artefacts", "nine kinds and the drift": "nine artefacts and the drift", "fifteen kinds": "all fifteen artefacts"}
    rows, last = [], None
    for r in t:
        if r[3] not in text:
            continue
        name = r[1] if r[2] == "clean ECGs only" else f"{r[1]}, {r[2]}"
        if last is not None and r[1] != last:
            rows.append(r"\addlinespace")
        rows.append([name[0].upper() + name[1:], text[r[3]], r[6], r[7], r[8], r[9]])
        last = r[1]
    return tabular("llcccc", head, rows)


@paper("several")
def several():
    t = source("any_two", lambda r: (r[0], r[1], r[2]))
    head = [*spans([""], ["Certificate", "Certificate with the test", "Rule for two electrodes"], 4), " & " + " & ".join([r"\multicolumn{2}{c}{stated}", r"\multicolumn{2}{c}{wrong}"] * 3) + r" \\", "Disturbed electrodes & " + " & ".join(["pos.", "neg."] * 6) + r" \\"]
    rows, last = [], None
    for (data, kind, _) in t:
        if (data, kind) == last:
            continue
        if last is None or data != last[0]:
            rows += ([r"\addlinespace"] if last else []) + [rf"\multicolumn{{13}}{{@{{}}l}}{{\textit{{{data}}}}} \\"]
        last = data, kind
        rows.append([kind, *(q for rule in ("certificate", "certificate with the test", "rule for two electrodes") for q in (t[data, kind, rule][3:7] if (data, kind, rule) in t else [""] * 4))])
    return tabular("l" + "c" * 12, head, rows)


@paper("networks")
def networks():
    names = {"trained with electrode faults, in use": "Electrode faults, in use", "trained on the recordings as they are": "Recordings as they are", "trained with a random electrode removed": "Electrode removed", "residual network, 2.2 million weights": "Electrode faults, residual"}
    head = [*spans(["", ""], ["Error", "Guaranteed", "Certificate", "One view", "Output|margin", "Margin|after repair"]), r"Training & ECGs & " + " & ".join(["pos.", "neg."] * 6) + r" \\"]
    columns, body = TABLES["networks"]()
    at = [columns.index(q) for q in ("output margin, per artefact", "margin after repair, per artefact")]
    rows, last = [], None
    for r in body:
        assert all(r[k] for k in at), r
        rows.append([names[r[0]] if r[0] != last else "{}", r[1].replace(", fold 9", "").replace("MIMIC-IV-ECG", "hospital"), r[5], r[6], r[3], r[4], *(v for k in (7, 8, *at) for v in r[k].split(" / "))])
        last = r[0]
    return tabular("ll" + "c" * 12, head, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for name in a.names or PAPER:
        (a.folder / f"{name}.tex").write_text(PAPER[name](), encoding="utf-8", newline="\n")
        print("written:", a.folder / f"{name}.tex")
