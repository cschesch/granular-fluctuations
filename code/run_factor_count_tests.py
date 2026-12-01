#!/usr/bin/env python3
"""Run the single factor-test routine on the exact M=10 application panels.

Only reuse a fit when the grouped observations, numerical code, and
optimizer settings match. Use --force to refit every rank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import factor_rank
from applications.figure_layout import HIERARCHY
from applications.factor_count_panels import (
    additional_panels, core_panels, election_panels, innovation_panels, network_panels,
)
from compute_applications_coefficients import available_items
from mgp_core import OUTPUT_DIR, RUN_OUTPUT_CACHE, atomic_write_pickle

RESULTS = RUN_OUTPUT_CACHE / 'factor_count_tests'
SUMMARY = RUN_OUTPUT_CACHE / 'factor_count_tests_summary'


def fingerprint(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    digest = hashlib.sha256(np.asarray(x.shape, dtype=np.int64).tobytes())
    digest.update(x.tobytes())
    return digest.hexdigest()


def application_inputs(available):
    inputs = {}
    for build in (core_panels, additional_panels, innovation_panels, election_panels, network_panels):
        for panel in build(available):
            if panel.item in inputs or panel.m != 10:
                raise ValueError(f'Expected one M=10 panel for {panel.item}')
            metadata = dict(section=panel.section, item=panel.item, dataset=panel.dataset,
                            T=panel.t, N=panel.n, M=panel.m)
            inputs[panel.item] = (panel.dataset, metadata, panel.x, fingerprint(panel.x))
    expected = {item for _, items in HIERARCHY for item in items if item in available}
    if set(inputs) != expected:
        raise ValueError(f'Panel manifest differs from available applications: {set(inputs) ^ expected}')
    return [inputs[item] for _, items in HIERARCHY for item in items if item in expected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--ml-starts', type=int, default=128)
    parser.add_argument('--adf-starts', type=int, default=64)
    parser.add_argument('--max-nfev', type=int, default=5000)
    parser.add_argument('--only', nargs='+', help='Application labels, for targeted verification.')
    args = parser.parse_args()
    config = dict(ml_starts=args.ml_starts, adf_starts=args.adf_starts,
                  max_nfev=args.max_nfev, alpha=.05)
    code_hash = hashlib.sha256(Path(factor_rank.__file__).read_bytes()).hexdigest()
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    RESULTS.mkdir(parents=True, exist_ok=True)
    available = available_items()
    if args.only:
        unavailable = set(args.only) - available
        if unavailable:
            parser.error(f'Applications unavailable in Figure 1: {sorted(unavailable)}')
        available = set(args.only)
    panels = application_inputs(available)
    summaries, details = [], []
    for stem, meta, x, input_hash in panels:
        target = RESULTS / f'{stem}.pkl'
        signature = (input_hash, code_hash, config_hash)
        saved = pd.read_pickle(target) if target.exists() and not args.force else {}
        if tuple(saved.get(k) for k in ('input_fingerprint', 'numerical_hash', 'config_hash')) != signature:
            print(f"[fit] {meta['item']}: T={meta['T']}, M=10", flush=True)
            table, numerical = factor_rank.factor_rank_tests(x, **config)
            table.attrs.pop('fits', None)
            saved = dict(table=table, summary=numerical, input_fingerprint=input_hash,
                         numerical_hash=code_hash, config_hash=config_hash)
            atomic_write_pickle(saved, target)
        else:
            print(f"[cached] {meta['item']}", flush=True)
        for method, result in saved['summary']['tests'].items():
            summaries.append({**meta, 'method': method, **result})
        details.append(saved['table'].assign(dataset=meta['dataset'], item=meta['item']))
    if not summaries:
        print('[skip] Factor-count tests: no application panels are available')
    frame = pd.DataFrame(summaries, columns=list(summaries[0]) if summaries else
                         ['section', 'item', 'M', 'method', 'factor_count', 'status'])
    frame.to_csv(SUMMARY.with_suffix('.csv'), index=False)
    atomic_write_pickle(frame, SUMMARY.with_suffix('.pkl'))
    tests = pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    tests.to_csv(RUN_OUTPUT_CACHE / 'factor_count_tests_details.csv', index=False)
    write_text_results(frame, tests)


def write_text_results(summary, tests):
    lines = ['Gaussian likelihood-ratio tests at 5% (10 groups per application)']
    if tests.empty:
        lines.append('Unavailable: no application panels')
    else:
        for rank in (1, 2, 3):
            tested = tests.loc[tests.r.eq(rank), 'pvalue_gaussian_lr'].dropna()
            lines.append(f'{rank} factor(s) rejected in {tested.lt(.05).sum()} of {len(tested)} applications')
        all_rejected = summary.loc[summary.method.eq('gaussian_lr'), 'all_ranks_rejected'].sum()
        lines.append(f'All testable ranks rejected in {all_rejected} applications')
    (OUTPUT_DIR / 'factor_count_text_results.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
