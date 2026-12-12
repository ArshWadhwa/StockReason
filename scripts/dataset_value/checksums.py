"""Seal and verify the pre-existing StockReason evidence."""
import argparse
import hashlib
from pathlib import Path


def paths():
    for folder in ('data', 'models', 'results/predictions', 'results/ranking_upgrade/corrected'):
        yield from Path(folder).rglob('*')
    yield from Path('results/ranking_upgrade').glob('*.json')
    yield Path('STOCKREASON_SYSTEM_AUDIT.md')
    yield Path('FIX_REPORT.md')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal','verify'))
    parser.add_argument('manifest', type=Path)
    arg = parser.parse_args()
    if arg.mode == 'seal':
        with arg.manifest.open('x') as result:
            for path in sorted({p for p in paths() if p.is_file()}):
                result.write(f'{digest(path)}  {path}\n')
    else:
        records = [line.split('  ',1) for line in arg.manifest.read_text().splitlines()]
        bad = [path for expected,path in records if not Path(path).is_file() or digest(Path(path)) != expected]
        print(f'{len(records)} protected files compared; {len(bad)} changed')
        if bad:
            raise SystemExit('\n'.join(bad))


if __name__ == '__main__':
    main()
