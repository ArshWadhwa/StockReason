import json
from pathlib import Path
import subprocess, sys


def test_read_only_coverage_distinguishes_present_and_unused_fields():
    result = subprocess.run([sys.executable, 'scripts/feature_coverage.py'], capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    assert info['registered'] == 80 and info['present_in_schema'] == 68
    assert info['absent_from_schema'] and 'announcements' in info['unwired_sources']
    assert Path('data/DATA_CONTRACTS.md').is_file()
