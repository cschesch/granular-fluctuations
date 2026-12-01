"""Read quarterly revtq into the reconstruction's saleq fields."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from mgp_core import ROOT
from wrds_inputs import wrds_path
from applications.stella.stella_provenance import file_fingerprints, verify_fingerprints

REVENUE_FIELD = 'revtq'
QFILE = wrds_path('stella_quarterly')


def read_quarterly(columns, *, path=None):
    path = QFILE if path is None else Path(path)
    source_columns = [REVENUE_FIELD if c == 'saleq' else c for c in columns]
    frame = pd.read_csv(path, usecols=source_columns, dtype={'gvkey': str})
    return frame.rename(columns={REVENUE_FIELD: 'saleq'}) if 'saleq' in columns else frame


def input_description():
    return {'quarterly_source': str(QFILE.relative_to(ROOT)) if QFILE.is_relative_to(ROOT) else str(QFILE),
            'input_revenue_field': REVENUE_FIELD,
            'revenue_missingness': 'Source field only; no filling from saleq',
            'legacy_names': 'saleq variable and filenames are compatibility names for the stated input_revenue_field'}


def verify_input_provenance(provenance):
    expected = provenance['input_file_fingerprints']
    current = file_fingerprints([QFILE], ROOT)
    if provenance.get('input_revenue_field') != REVENUE_FIELD or any(expected.get(k) != v for k,v in current.items()):
        raise ValueError('ADF and adjusted sales use different quarterly revenue inputs; rebuild them')
    verify_fingerprints(expected, ROOT)
