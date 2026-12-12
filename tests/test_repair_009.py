import shutil
from pathlib import Path
from fastapi.testclient import TestClient
from api.main import app
import api.data_hub as hub


def test_modified_artifact_fails_health_and_research_loading(tmp_path, monkeypatch):
    for path in Path('models').iterdir():
        if path.is_file():
            shutil.copyfile(path, tmp_path / path.name)
    monkeypatch.setattr(hub, 'MODELS_DIR', tmp_path)
    client = TestClient(app)
    assert client.get('/api/health').json()['artifact_integrity'] == 'verified'
    path = tmp_path / 'excess_calibration_21d.json'
    with path.open('a') as stream:
        stream.write(' ')
    assert client.get('/api/health').json()['artifact_integrity'] == 'unavailable'
    assert client.get('/api/health').json()['ready'] is False
