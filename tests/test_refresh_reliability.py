from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from api.refresh_status import local_refresh_status
from scripts.refresh import refresh_scores, sources
from scripts.refresh.publish import score_folds
from scripts.refresh.rollover import NEXT

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 13, 5, tzinfo=UTC)
MANIFEST = {'as_of': '2026-12-11', 'refresh': {
    'upstream_completed_session': '2026-12-11',
    'last_successful_refresh': '2026-12-12T13:00:00Z'}}


def test_stale_failure_and_recovery(tmp_path):
    status = lambda t: local_refresh_status(tmp_path, MANIFEST, t)
    assert status(NOW)['status'] == 'fresh'
    assert status(NOW + timedelta(days=4))['status'] == 'stale'
    folder = tmp_path / 'logs/refresh'
    folder.mkdir(parents=True)
    for suffix, offset, state in [('z', 0, 'blocked'), ('a', 1, 'no_new_session')]:
        stamp = NOW + timedelta(seconds=offset)
        (folder / f'20261213-{suffix}.json').write_text(json.dumps({
            'ended_at': stamp.isoformat(), 'status': state}))
        assert status(stamp)['status'] == ('stale' if state == 'blocked' else 'fresh')


def test_crash_does_not_switch_pointer(tmp_path, monkeypatch):
    pointer = tmp_path / 'data/refresh/accepted/current.json'
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({'as_of': MANIFEST['as_of']}))
    original = pointer.read_bytes()
    def crash(*args):
        raise RuntimeError('test')
    monkeypatch.setattr(refresh_scores, '_refresh_pipeline', crash)
    assert refresh_scores.refresh_pipeline(tmp_path, None)['status'] == 'blocked'
    assert pointer.read_bytes() == original
    assert local_refresh_status(tmp_path, MANIFEST)['status'] == 'stale'


@pytest.mark.parametrize('code, attempts', [(403, 1), (429, 1), (503, 3)])
def test_transient_retry_limit(monkeypatch, code, attempts):
    calls = []
    class Offline:
        def open(self, request, timeout):
            calls.append(request)
            raise HTTPError(request.full_url, code, 'test', {}, None)
    monkeypatch.setattr(sources, 'build_opener', lambda _: Offline())
    monkeypatch.setattr(sources.time, 'sleep', lambda _: None)
    with pytest.raises(sources.SourceError):
        sources.PublicSources()._open(sources.STATUS)
    assert len(calls) == attempts


def test_annual_dispatch_on_replayed_features():
    bundle = json.loads((ROOT/NEXT/'manifest.json').read_text())
    replay = pd.read_parquet(ROOT/bundle['replay_source'])
    latest = replay.loc[replay.date == replay.date.max()].copy()
    # Synthetic calendar shift tests routing only. No future outcomes are used.
    shifted = latest.assign(date=pd.Timestamp('2027-01-04'))
    schema = pq.ParquetFile(ROOT/refresh_scores.TAPE).schema_arrow
    scores, folder = score_folds(ROOT, pd.concat([latest, shifted], ignore_index=True), schema)
    assert folder == ROOT/NEXT
    assert scores.score_full.notna().all()
    assert scores.score_liquid.notna().equals(scores.liquid)
    assert not np.array_equal(scores.score_full.head(len(latest)), scores.score_full.tail(len(latest)))
    with pytest.raises(ValueError, match='No verified'):
        score_folds(ROOT, latest.assign(date=pd.Timestamp('2028-01-03')), schema)


def test_same_provider_date_after_weekday_cutoff(tmp_path):
    monday = datetime(2026, 12, 14, 17, tzinfo=UTC)
    assert local_refresh_status(tmp_path, MANIFEST, monday - timedelta(minutes=1))['status'] == 'fresh'
    assert local_refresh_status(tmp_path, MANIFEST, monday)['status'] == 'stale'


def test_refresh_hold_skips_upstream_and_expires(tmp_path):
    from scripts.refresh.hold import active_hold

    config = tmp_path / 'config'
    config.mkdir()
    expires = datetime.now(UTC) + timedelta(days=7)
    (config / 'refresh_hold.json').write_text(json.dumps({
        'as_of': MANIFEST['as_of'],
        'bundle': 'data/refresh/accepted/saved/dashboard',
        'until': expires.isoformat(),
    }))

    class NoUpstream:
        def discover(self):
            raise AssertionError('The refresh hold must skip upstream discovery.')

    for report in (
        refresh_scores.run(tmp_path, NoUpstream()),
        refresh_scores.refresh_pipeline(tmp_path, NoUpstream()),
    ):
        assert report['status'] == 'paused'
        assert report['rankings_as_of'] == MANIFEST['as_of']
        assert report['added_sessions'] == 0
    assert local_refresh_status(tmp_path, MANIFEST)['paused_until'] == expires.isoformat()
    assert active_hold(tmp_path, expires - timedelta(seconds=1)) is not None
    assert active_hold(tmp_path, expires) is None
