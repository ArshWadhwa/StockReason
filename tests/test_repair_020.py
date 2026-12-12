from pathlib import Path


def test_active_code_map_names_the_authoritative_readers():
    doc = Path('docs/ACTIVE_CODE_MAP.md').read_text()
    for name in ('api/data_hub.py','src/evaluation/ranking_experiment.py','src/inference/releases.py',
                 'src/evaluation/legacy_replay.py','report_material/code_excerpts'):
        assert name in doc
