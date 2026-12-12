"""Inspect a canonical Parquet footer and registry without writing data."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def coverage(repo: Path, *, include_research: bool = False):
    registry = json.loads((repo / 'feature_registry.json').read_text())['features']
    panel = pq.ParquetFile(repo / 'data/processed/canonical_panel.parquet')
    present = set(registry) & set(panel.schema_arrow.names)
    report = {
        'registered': len(registry), 'present_in_schema': len(present),
        'physical_columns': len(panel.schema_arrow.names),
        'absent_from_schema': sorted(set(registry) - present),
        'active_schema_note': 'Schema presence does not prove a valid point-in-time source or current model use.',
        'unwired_sources': ['announcements','quarterly financials','unversioned annual financials',
                            'daily FII/DII flows','derivatives open interest and put-call ratio'],
    }

    if include_research:
        path = repo / 'results/dataset_experiments/candidate_coverage.json'
        report['research_coverage'] = json.loads(path.read_text()) if path.is_file() else None
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--include-research', action='store_true')
    args = parser.parse_args()
    print(json.dumps(coverage(args.repo, include_research=args.include_research), indent=2))
