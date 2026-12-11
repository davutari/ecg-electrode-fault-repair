"""Common label space: PTB-XL SCP statements and PhysioNet/CinC Challenge 2021 SNOMED-CT codes.

Equivalences follow the Challenge 2021 scoring rules (CRBBB = RBBB, CLBBB = LBBB, SVPB = PAC, VPB = PVC).
A class is evaluated on a database only if it has enough positives there (see evaluate.py --min_pos).
"""

# class -> SNOMED-CT codes (the #Dx field of Challenge 2021 headers)
SNOMED = {
    "AF": {"164889003"},
    "AFL": {"164890007"},
    "IAVB": {"270492004"},
    "RBBB": {"59118001", "713427006"},  # RBBB, CRBBB
    "IRBBB": {"713426002"},
    "LBBB": {"164909002", "733534002"},  # LBBB, CLBBB
    "LAnFB": {"445118002"},
    "LQRSV": {"251146004"},
    "LQT": {"111975006"},
    "NSIVCB": {"698252002"},
    "NSR": {"426783006"},
    "PAC": {"284470004", "63593006"},  # PAC, SVPB
    "PVC": {"427172004", "17338001", "164884008"},  # PVC, VPB, ventricular ectopics (the CPSC 2018 PVC class)
    "SB": {"426177001"},
    "STach": {"427084000"},
    "SA": {"427393009"},
    "TAb": {"164934002"},
    "TInv": {"59931005"},
    "PR": {"10370003"},  # pacing rhythm
    "STD": {"429622005"},  # ST depression (CPSC 2018 class)
    "STE": {"164931005"},  # ST elevation (CPSC 2018 class)
}

# class -> PTB-XL SCP statements
SCP = {
    "AF": {"AFIB"},
    "AFL": {"AFLT"},
    "IAVB": {"1AVB"},
    "RBBB": {"CRBBB"},
    "IRBBB": {"IRBBB"},
    "LBBB": {"CLBBB"},
    "LAnFB": {"LAFB"},
    "LQRSV": {"LVOLT"},
    "LQT": {"LNGQT"},
    "NSIVCB": {"IVCD"},
    "NSR": {"SR"},
    "PAC": {"PAC"},
    "PVC": {"PVC"},
    "SB": {"SBRAD"},
    "STach": {"STACH"},
    "SA": {"SARRH"},
    "TAb": {"NT_"},
    "TInv": {"INVT"},
    "PR": {"PACE"},
    "STD": {"STD_"},
    "STE": {"STE_"},
}

CLASSES = list(SNOMED)
assert set(SNOMED) == set(SCP)

# the nine CPSC 2018 classes (for literature comparison)
CPSC9 = ["NSR", "AF", "IAVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE"]

STANDARD_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def snomed_to_vector(codes):
    codes = {c.strip() for c in codes}
    return [int(bool(SNOMED[c] & codes)) for c in CLASSES]


def scp_to_vector(scp_codes):
    codes = set(scp_codes)
    return [int(bool(SCP[c] & codes)) for c in CLASSES]
