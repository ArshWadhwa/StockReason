"""Read the local refresh journal without making any network requests."""
from datetime import date
from pathlib import Path
import json

JOURNAL_STATES={'published','no_new_session','blocked','validation_blocked','awaiting_feature_parity',
                'staged_pending_validation','new_session_available'}


def local_refresh_status(root, manifest):
    refresh=manifest.get('refresh',{})
    sessions=set(refresh.get('calendar_sessions',[]))
    upstream=refresh.get('upstream_completed_session')
    history=[]
    for path in sorted((root/'logs/refresh').glob('*.json'),reverse=True)[:30]:
        try:
            row=json.loads(path.read_text())
        except (OSError,ValueError):
            continue
        state=row.get('status')
        if state not in JOURNAL_STATES:
            continue
        reported=row.get('upstream',{}).get('date') or row.get('upstream_completed_session')
        if reported and (not upstream or reported>upstream):
            upstream=reported
        observed=[d['date'] for d in row.get('sessions',[]) if d['raw_eq_rows']>0]
        sessions.update(observed)
        history.append({'time':row.get('ended_at') or row.get('checked_at') or row.get('last_successful_refresh'),
                        'status':state,'sessions_added':row.get('added_sessions',0),
                        'reason':row.get('reason') or '; '.join(row.get('global_blocks',[])) or None,
                        'rejected':[{'date':v['date'],'reasons':v['reasons']} for v in row.get('sessions',[]) if v['status']=='rejected']})
    as_of=manifest['as_of']
    gap=None
    if upstream:
        date.fromisoformat(upstream)
        if upstream==as_of:
            gap=0
        elif upstream in sessions and upstream>as_of:
            gap=len([d for d in sessions if as_of<d<=upstream])
    status='unavailable' if gap is None else 'fresh' if gap==0 else 'aging' if gap<=3 else 'stale'
    return {'status':status,'sessions_behind':gap,'last_completed_session':upstream,
            'last_successful_refresh':refresh.get('last_successful_refresh'),'attempts':history[:8]}
