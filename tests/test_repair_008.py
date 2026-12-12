from fastapi.testclient import TestClient
from api.main import app


def test_public_reports_label_archived_and_release_metrics():
    client = TestClient(app)
    for path in ('/api/model/report', '/api/system/status'):
        result = client.get(path).json()
        assert result['archival_rank_reference']['label'] == 'archival, different artifact'
        serving = result['serving_artifacts']
        assert serving['lightgbm_21d.txt']['experiment_id']
        assert serving['lightgbm_21d.txt']['target'] == 'log1p_nominal_return'
        assert serving['lightgbm_21d.txt']['approval_state'] == 'research_only'
