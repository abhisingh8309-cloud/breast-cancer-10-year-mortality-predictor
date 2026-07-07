"""
feature_info.py
----------------
Tracks precise feature group associations and lists matching option vectors
for the unified categorical dropdown selection elements.
"""

CATEGORIES = [
    "Patient Demographics",
    "Tumor & Cancer Characteristics",
    "Molecular & Genetic Information",
    "Treatment & Clinical Outcomes",
    "Other",
]

KNOWN_FEATURES = {
    "age_at_diagnosis": ("Patient Demographics", "Age of the patient when breast cancer was diagnosed."),
    "sex": ("Patient Demographics", "Gender of the patient."),
    "inferred_menopausal_state": ("Patient Demographics", "Menopausal status inferred from age and clinical info."),
    "neoplasm_histologic_grade": ("Tumor & Cancer Characteristics", "How abnormal the cancer cells appear under a microscope (1-3)."),
    "tumor_size": ("Tumor & Cancer Characteristics", "Size of the primary tumor, in mm."),
    "tumor_stage": ("Tumor & Cancer Characteristics", "Stage of cancer showing extent of disease spread."),
    "lymph_nodes_examined_positive": ("Tumor & Cancer Characteristics", "Number of lymph nodes found to contain cancer cells."),
    "nottingham_prognostic_index": ("Tumor & Cancer Characteristics", "Prognostic score from tumor size, node status, and grade."),
    "er_status": ("Molecular & Genetic Information", "Estrogen receptor status (0 = negative, 1 = positive)."),
    "pr_status": ("Molecular & Genetic Information", "Progesterone receptor status (0 = negative, 1 = positive)."),
    "her2_status": ("Molecular & Genetic Information", "HER2 receptor status (0 = negative, 1 = positive)."),
    "her2_status_measured_by_snp6": ("Molecular & Genetic Information", "HER2 status determined using SNP6 analysis."),
    "mutation_count": ("Molecular & Genetic Information", "Total number of genetic mutations identified in the tumor."),
    "chemotherapy": ("Treatment & Clinical Outcomes", "Whether chemotherapy was administered (0 = No, 1 = Yes)."),
    "hormone_therapy": ("Treatment & Clinical Outcomes", "Whether hormone therapy was received (0 = No, 1 = Yes)."),
    "radio_therapy": ("Treatment & Clinical Outcomes", "Whether radiotherapy was given (0 = No, 1 = Yes)."),
    "cohort": ("Treatment & Clinical Outcomes", "Study group or clinical cohort the patient belongs to."),
}

DUMMY_PREFIXES = {
    "pam50_+_claudin-low_subtype": ("Molecular & Genetic Information", "Breast cancer subtype from gene expression profiling."),
    "integrative_cluster": ("Molecular & Genetic Information", "Genomic cluster from integrative molecular analysis."),
    "tumor_other_histologic_subtype": ("Tumor & Cancer Characteristics", "Histological subtype of the tumor."),
}

# Accurate baseline layout dropdown strings formatted to evaluate into pandas dummies
SUBTYPE_OPTIONS = ["lobular", "medullary", "metaplastic", "mixed", "mucinous", "other", "tubular_cribriform"]
PAM50_OPTIONS = ["luminal_a", "luminal_b", "her2", "basal", "normal", "claudin-low", "nc"]
CLUSTER_OPTIONS = ["2", "3", "4er+", "4er-", "5", "6", "7", "8", "9", "10"]

def clean_suffix(val: str) -> str:
    """Standardizes text keys to match the notebook formatting pipeline."""
    return str(val).strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")

def describe(feature: str):
    if feature in KNOWN_FEATURES:
        category, desc = KNOWN_FEATURES[feature]
        return category, desc, feature.replace("_", " ").title()

    for prefix, (category, desc) in DUMMY_PREFIXES.items():
        if feature.startswith(prefix):
            variant = feature[len(prefix):].lstrip("_")
            label = f"{prefix.replace('_', ' ').title()}: {variant.replace('_', ' ').title()}"
            return category, f"{desc} (1 if this patient is '{variant}', else 0)", label

    return "Other", "Additional model input.", feature.replace("_", " ").title()

def group_features(feature_names):
    grouped = {c: [] for c in CATEGORIES}
    for f in feature_names:
        category, desc, label = describe(f)
        grouped[category].append((f, label, desc))
    return {c: items for c, items in grouped.items() if items}
