"""Inspect and stage an after-close StockReason refresh, subject to parity gates."""
import argparse
import fcntl
from datetime import UTC, date, datetime
from hashlib import file_digest
import re
import json
import os
import subprocess
from pathlib import Path
import sys
from uuid import uuid4

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.refresh.sources import PublicSources, SourceError, market_paths

from scripts.refresh.validation import compare_stage
from scripts.refresh.hold import active_hold

TAPE = 'results/dataset_experiments/baseline_scores.parquet'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(data,out,indent=2,default=str)
        out.write('\n')


def latest_score(root, frozen=False):
    pointer=root/'data/refresh/accepted/current.json'
    if not frozen and pointer.is_file():
        return date.fromisoformat(json.loads(pointer.read_text())['as_of'])
    stamp = pq.read_table(root/TAPE,columns=['date'])['date'].to_pandas().max()
    return stamp.date()


def run(root, source, *, download=False):
    if hold := active_hold(root):
        return hold.report()
    started=datetime.now(UTC)
    run_id=started.strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    log=root/'logs/refresh'/f'{run_id}.json'
    report={'run_id':run_id,'started_at':started.isoformat(),'added_sessions':0}
    try:
        local=latest_score(root)
        report['rankings_as_of']=local
        upstream=source.discover()
        files=set(market_paths(upstream['date'].year))
        report['upstream']={**upstream,'files':{k:v for k,v in upstream['files'].items() if k in files}}
        if upstream['date'] < local:
            report['reason'] = 'Upstream trading date regressed.'
        if upstream['date'] <= local:
            report['status']='no_new_session'
        elif not download:
            report['status']='new_session_available'
        else:
            stage=root/'data/refresh/staging'/run_id
            stage.mkdir(parents=True,exist_ok=False)
            download_report=source.stage(upstream,stage,latest_score(root, frozen=True).year)
            for name, entry in download_report.items():
                entry['rows']=pq.ParquetFile(stage/name).metadata.num_rows
            write(stage/'provenance.json',{'run_id':run_id,'revision':upstream['revision'],
                                          'status':upstream['status'],'downloaded_at':datetime.now(UTC).isoformat(),
                                          'files':download_report})
            report['stage']=str(stage.relative_to(root))
            report['status']='staged_pending_validation'
    except (OSError,ValueError,KeyError,SourceError) as error:
        report['status']='blocked'
        report['reason']=f'{type(error).__name__}: {error}' if isinstance(error,SourceError) else type(error).__name__
    report['ended_at']=datetime.now(UTC).isoformat()
    write(log,report)
    return report


def validate(root, stage_id):
    if not re.fullmatch(r'\d{8}T\d{6}Z-[0-9a-f]{8}',stage_id):
        raise ValueError('Expected an existing staging run ID.')
    stage=root/'data/refresh/staging'/stage_id
    manifest=json.loads((stage/'provenance.json').read_text())
    upstream=date.fromisoformat(manifest['status']['trading_date'])
    for name, record in manifest['files'].items():
        path=(stage/name).resolve()
        if not path.is_relative_to(stage.resolve()):
            raise ValueError('A staged source escaped the run directory.')
        with path.open('rb') as stream:
            if file_digest(stream,'sha256').hexdigest()!=record['sha256']:
                raise ValueError(f'Staged checksum mismatch for {name}.')
    attempt=datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    diagnostics=stage/'audit'
    diagnostics.mkdir(exist_ok=True)
    report=compare_stage(root,stage,latest_score(root,frozen=True),upstream,diagnostics/f'{attempt}-adjustment-diff.parquet')
    report['status']='validation_blocked' if report['global_blocks'] or not report['acceptable_prefix'] else 'awaiting_feature_parity'
    report['staging_run']=stage_id
    report['added_sessions']=0
    report['checked_at']=datetime.now(UTC).isoformat()
    write(root/'logs/refresh'/f'{attempt}-validation.json',report)
    return report


def refresh_pipeline(root, source):
    folder = root / 'logs/refresh'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'refresh.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if hold := active_hold(root):
            return hold.report()
        def event(status, reason=None):
            now = datetime.now(UTC)
            report = dict(status=status, reason=reason, ended_at=now.isoformat(), added_sessions=0)
            name = now.strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8] + '-refresh.json'
            write(folder / name, report)
            return report
        event('refresh_started')
        try:
            return _refresh_pipeline(root, source)
        except Exception as exc:
            return event('blocked', 'Refresh could not complete (' + type(exc).__name__ + ').')


def _refresh_pipeline(root, source):
    result=run(root,source,download=True)
    if result['status']!='staged_pending_validation':
        return result
    from scripts.refresh.prospective import build
    from scripts.refresh.publish import publish

    stage=root/result['stage']
    try:
        validation=validate(root,stage.name)
        if validation['status']!='awaiting_feature_parity':
            return validation
        path=next(p for p in sorted((root/'logs/refresh').glob('*-validation.json'),reverse=True)
                  if json.loads(p.read_text()).get('staging_run')==stage.name)
        feature_dir=root/'data/refresh/features'/stage.name
        feature_dir.mkdir(parents=True,exist_ok=False)
        features=feature_dir/'features.parquet'
        check=root/'logs/refresh'/f'{stage.name}-causal.json'
        if not build(root,stage,path,features,check):
            raise ValueError('The prospective feature cutoff gate failed.')
        return publish(root,stage,path,features,check)
    except (OSError,ValueError,KeyError,AssertionError) as error:
        report={'staging_run':stage.name,'added_sessions':0,'status':'blocked','reason':str(error),
                'ended_at':datetime.now(UTC).isoformat(),'rankings_as_of':latest_score(root)}
        write(root/'logs/refresh'/f'{stage.name}-blocked.json',report)
        return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    operation=parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--check-upstream',action='store_true')
    operation.add_argument('--download',action='store_true')
    operation.add_argument('--refresh',action='store_true',help='Download, validate, score and publish local after-close data.')
    operation.add_argument('--validate-stage',metavar='RUN_ID')
    args=parser.parse_args()
    if args.validate_stage:
        result=validate(ROOT,args.validate_stage)
    elif args.refresh:
        result=refresh_pipeline(ROOT,PublicSources())
        if result['status']=='published' and os.environ.get('STOCKREASON_RISK_INPUTS'):
            try:
                child=subprocess.run(['/bin/sh', str(ROOT/'scripts/quant_integration/run_daily_risk_ledger.sh')],
                                     cwd=ROOT, check=False)
                result['risk_ledger']={'status':'completed' if child.returncode==0 else 'unavailable',
                                       'exit_code':child.returncode}
            except OSError:
                result['risk_ledger']={'status':'unavailable'}
    else:
        result=run(ROOT,PublicSources(),download=args.download)
    print(json.dumps(result,indent=2,default=str))
    raise SystemExit(result['status'] in ('blocked','validation_blocked'))
