"""Cache locations for the Stella application used in the paper."""

from project_paths import ROOT

CALIBRATION = ROOT / "code/.cache/firm_networks/stella_revtq"
DENSE = CALIBRATION.with_name("stella_revtq_dense")
UNBALANCED = CALIBRATION.with_name("stella_revtq_unbalanced")

# Separate paper applications: each uses its own shocks and propagation map.
VARIANTS = (
    ("Stella (2015): Sparse", CALIBRATION, "stella_revtq_firm_network"),
    ("Stella (2015): Dense", DENSE, "stella_revtq_dense_firm_network"),
)
