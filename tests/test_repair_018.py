from pathlib import Path


def test_dependency_lock_captures_actual_environment_and_offline_check():
    lock = Path('requirements.lock').read_text()
    assert 'lightgbm==' in lock and 'pandas==' in lock and 'pytest==' in lock
    assert 'HF_HUB_OFFLINE=1' in Path('scripts/check_offline.sh').read_text()
    assert 'no:cacheprovider' in Path('scripts/check_offline.sh').read_text()
