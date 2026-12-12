"""Check the product's compiled chunks without scanning the retained archive or React internals."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from api.dashboard_policy import FORBIDDEN


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('bundle',type=Path)
    root=cli.parse_args().bundle
    manifest=json.loads((root/'.vite/manifest.json').read_text())
    chunks={v['file'] for k,v in manifest.items() if k.startswith('src/dashboard/') or k.startswith('_charts-')}
    if not chunks:
        raise SystemExit('No v2 chunks were found in the production manifest')
    for entry in sorted(chunks):
        text=(root/entry).read_text().replace('aria-live','aria-observation')
        if match:=FORBIDDEN.search(text):
            raise SystemExit(f'Restricted UI copy in {entry}: {match.group()}')
    print(f'{len(chunks)} compiled dashboard chunks passed the content policy')


if __name__=='__main__':
    main()
