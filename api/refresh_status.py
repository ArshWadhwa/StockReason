"""Compute status from the latest completed check and the actual snapshot age."""
from datetime import UTC, date, datetime, timedelta
import json
from zoneinfo import ZoneInfo

from scripts.refresh.hold import active_hold

STATES = {'published', 'no_new_session', 'blocked', 'validation_blocked', 'awaiting_feature_parity',
          'staged_pending_validation', 'new_session_available', 'refresh_started'}
IST = ZoneInfo('Asia/Kolkata')


def instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError('Missing timezone')
    return stamp.astimezone(UTC)


def local_refresh_status(root, manifest, now=None):
    now = now or datetime.now(UTC)
    refresh = manifest.get('refresh', {})
    sessions = set(refresh.get('calendar_sessions', []))
    upstream = refresh.get('upstream_completed_session')
    history = []
    broken = None
    for path in sorted((root/'logs/refresh').glob('20*.json'), reverse=True)[:60]:
        try:
            row = json.loads(path.read_text())
            state = row.get('status')
            if state not in STATES:
                continue
            stamp = instant(row.get('ended_at') or row.get('checked_at') or row.get('last_successful_refresh'))
            observed = [d['date'] for d in row.get('sessions', []) if d['raw_eq_rows'] > 0]
            rejected = [{'date': d['date'], 'reasons': d['reasons']} for d in row.get('sessions', [])
                        if d['status'] == 'rejected']
            reported = row.get('upstream', {}).get('date') or row.get('upstream_completed_session')
            if reported:
                date.fromisoformat(reported)
                if not upstream or reported > upstream:
                    upstream = reported
            sessions.update(observed)
            history.append(dict(time=stamp.isoformat(), status=state, sessions_added=row.get('added_sessions', 0),
                                reason=row.get('reason') or '; '.join(row.get('global_blocks', [])) or None,
                                rejected=rejected))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
                broken = max(broken or modified, modified)
            except OSError:
                broken = now
    history.sort(key=lambda item: item['time'], reverse=True)
    latest = history[0] if history else {}
    as_of = manifest['as_of']
    gap = None
    if upstream == as_of:
        gap = 0
    elif upstream and upstream in sessions and upstream > as_of:
        gap = sum(as_of < day <= upstream for day in sessions)
    status = 'unavailable' if gap is None else 'fresh' if gap == 0 else 'aging' if gap <= 3 else 'stale'
    warning = None
    checked = latest.get('time') or refresh.get('last_successful_refresh')
    if broken and (not checked or broken >= instant(checked)):
        warning = 'The latest refresh record could not be verified.'
    elif latest.get('status') == 'no_new_session' and latest.get('reason'):
        warning = latest['reason']
    elif latest.get('status') in {'blocked', 'validation_blocked'}:
        warning = 'The latest refresh failed input or publication checks.'
    elif latest.get('status') in {'refresh_started', 'awaiting_feature_parity', 'staged_pending_validation'}:
        warning = 'A refresh started and has yet to finish verification.'
    elif checked:
        age = now.astimezone(IST).date() - date.fromisoformat(as_of)
        elapsed = now - instant(checked)
        if age.days > 3 or elapsed > timedelta(hours=72) or min(age, elapsed) < timedelta(0):
            warning = 'The snapshot or its last check is outside the freshness window.'
        elif gap == 0:
            local = now.astimezone(IST)
            deadline = local.replace(hour=22, minute=30, second=0, microsecond=0)
            if local < deadline:
                deadline -= timedelta(days=1)
            while deadline.weekday() >= 5:
                deadline -= timedelta(days=1)
            if date.fromisoformat(as_of) < deadline.date():
                warning = 'No newer snapshot confirmed after the weekday cutoff. A holiday or delayed file is possible.'
    if warning:
        status = 'stale'
    elif status == 'unavailable':
        warning = 'The latest completed session could not be confirmed.'
    if hold := active_hold(root, now):
        return dict(status='paused', warning=None, sessions_behind=None, last_completed_session=upstream,
                    last_successful_refresh=refresh.get('last_successful_refresh'), attempts=history[:8],
                    paused_until=hold.until.isoformat())
    return dict(status=status, warning=warning, sessions_behind=gap, last_completed_session=upstream,
                last_successful_refresh=refresh.get('last_successful_refresh'), attempts=history[:8])
