"""Versioned API for the immutable dashboard bundle."""
from contextlib import closing
from datetime import date, datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.refresh_status import local_refresh_status
from api.risk_anomalies import ANOMALIES
from api.stock_context import context as stock_context
from scripts.refresh.hold import active_hold

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'data/derived/dashboard'
PATH = 'data/derived/dashboard/'
EXP = 'results/dataset_experiments/'
TAPE = EXP+'baseline_scores.parquet'
SNAPSHOT = 'models/features_latest.parquet'
WALK = 'results/ranking_upgrade/ranking_walk_forward.json'
NEWS = 'data/raw/news/headlines.parquet'
SENTIMENT = 'data/processed/sentiment_features.parquet'
PILOT_PRICES = 'data/processed/price_features.parquet'
FILES = frozenset(('rankings_latest.json','stock_history.sqlite','evidence.json','limits.json','pilot.json'))
THRESHOLDS = {'fresh':3,'aging':10}
SYMBOL = re.compile(r'[A-Z0-9][A-Z0-9&._-]{0,31}')
Cohort = Literal['full','liquid']

DEFINITIONS = {
    'meta':'Saved source availability. Age is the number of calendar days since each source date in India.',
    'rankings':'Scores sorted descending by date and cohort. Ties use ticker order. Percentile is 100 × (size − rank + 1) ÷ size.',
    'stocks':'Latest scored stock, exact prior-session rank comparison, dated descriptive fields and verified archive history.',
    'evidence':'Walk-forward rank metrics, per-date nominal rank-bucket outcomes and the saved disjoint random-basket comparison.',
    'limits':'Measured feature coverage, source decisions and repair status from the saved research and audit.',
    'risk':'Annualized trailing realized volatility ranked within the selected scored cohort, plus offline pilot interval results.',
    'source':'Local provenance record. The checksum identifies the exact source bytes used by the build.',
    'sparklines':'Trailing adjusted daily closing prices from the verified stock_history.sqlite archive.',
}
FIELD_DEFINITIONS = {
    'rank': [TAPE,'Sort the selected cohort’s saved score descending; break ties by ticker.'],
    'percentile': [TAPE,'100 × (number scored − rank + 1) ÷ number scored.'],
    'quintile': [TAPE,'5 − floor(5 × (rank − 1) ÷ number scored). Q5 is highest.'],
    'rank_change': [TAPE,'Prior rank minus current rank, using the exact 21-session comparison date and the same cohort.'],
    'liquid': [TAPE,'Historical eligibility uses 60-session median traded value and the saved price and suspension filters.'],
    'close': ['Adjusted price history','Exact-date vendor raw close in INR, on the matching canonical series.'],
    'price_history': ['Adjusted price history','Daily adjusted close in INR, exact current symbol, series and ISIN, over the retained archive.'],
    'rank_history': [TAPE,'Saved rank percentiles on the research rebalance grid, plus current and comparison dates.'],
    'ret_21d': [SNAPSHOT,'Saved adjusted-close return over 21 observations.'],
    'ret_63d': [SNAPSHOT,'Saved adjusted-close return over 63 observations.'],
    'vol_20d': [SNAPSHOT,'Sample standard deviation of up to 20 daily returns × √252, using the saved feature.'],
    'vol_60d': [SNAPSHOT,'Sample standard deviation of up to 60 daily returns × √252, using the saved feature.'],
    'delivery_pct': [SNAPSHOT,'The saved percentage of traded units delivered.'],
    'promoter_pct': [SNAPSHOT,'The latest eligible disclosed promoter share of ownership used in the research snapshot.'],
    'fii_pct': [SNAPSHOT,'The latest eligible disclosed foreign institutional share of ownership used in the research snapshot.'],
    'turnover': ['Adjusted price history','Exact-date traded value in INR. The peer percentile is the saved research panel’s cross-sectional turnover rank.'],
    'profile_percentiles': [SNAPSHOT,'100 × average ascending rank ÷ nonmissing peer count within the selected cohort. Turnover keeps its saved reference cohort.'],
    'ic': [EXP+'baseline.json','Mean of daily Spearman correlations of predicted score and observed nominal 21-session returns.'],
    'nonoverlap_ic': [EXP+'baseline.json','Mean of daily rank correlations on the anchored, non-overlapping 21-session grid.'],
    'spread': [EXP+'baseline.json','Mean of the daily top-minus-bottom decile return spread from the ranking replay.'],
    'buckets': [TAPE,'Form score buckets on each date from all scored names. Average known outcomes within each date and bucket, then average date means equally.'],
    'observed': [EXP+'basket_win_rate_observed.json','Form baskets before reading outcomes. Average observed member outcomes, then count wins on the 21-session grid.'],
    'complete': [EXP+'basket_win_rate.json','Only use a selected leg when each of its members has an observed outcome.'],
    'interval': [PILOT_PRICES,'Offline saved result from the pilot’s 21-session split-conformal risk module, with purged calibration.'],
    'headlines': [NEWS,'Saved pilot headlines with their original date and publisher.'],
    'sentiment': [SENTIMENT,'Mean archived text sentiment score from saved pilot headlines.'],
}


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def source_matches_digest(path: Path, expected: str) -> bool:
    if digest(path) == expected:
        return True
    if path.suffix.lower() in {'.json', '.md', '.csv', '.txt'}:
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected
    return False


def signature(path: Path):
    st=path.stat()
    return st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def age_status(as_of, today):
    if not as_of:
        return {'age':None,'status':'unavailable'}
    days=(today-date.fromisoformat(as_of)).days
    return {'age':days,'status':'unavailable' if days<0 else 'fresh' if days<=THRESHOLDS['fresh'] else
            'aging' if days<=THRESHOLDS['aging'] else 'stale'}


class DashboardUnavailable(Exception):
    pass


class DashboardStore:
    def __init__(self, bundle=BUNDLE, root=ROOT):
        self.bundle=Path(bundle)
        self.root=Path(root)
        self.lock=RLock()
        self.token=None
        self.manifest_hash=None
        self.manifest=None
        self.error=None
        self.source_state=()

    def _signature(self):
        paths=[self.bundle/'manifest.json',*(self.bundle/p for p in sorted(FILES))]
        state=[]
        for path in paths:
            try:
                state.append(signature(path))
            except OSError:
                state.append(None)
        return tuple(state)

    def _source_path(self, relative):
        path=(self.root/relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise DashboardUnavailable('The source record contains an invalid path.')
        return path

    def _source_state(self, names):
        versions=[]
        for name in names:
            try:
                versions.append(signature(self._source_path(name)))
            except OSError:
                versions.append(None)
        return tuple(versions)

    def verified(self, force=False):
        with self.lock:
            state=self._signature()
            prior_sources=(self.manifest or {}).get('sources',{})
            if force or self.token!=state or self._source_state(prior_sources)!=self.source_state:
                self.token=state
                self.error=None
                try:
                    path=self.bundle/'manifest.json'
                    raw=path.read_bytes()
                    manifest=json.loads(raw)
                    if manifest.get('status')!='available':
                        raise DashboardUnavailable('The saved data build is unavailable.')
                    if manifest['version']!=2 or set(manifest['artifacts'])!=FILES or not manifest['sources']:
                        raise DashboardUnavailable('The data manifest is incomplete.')
                    if any(digest(self.bundle/name)!=info['sha256'] for name,info in manifest['artifacts'].items()):
                        raise DashboardUnavailable('A dashboard file failed its checksum check.')
                    self.source_state=self._source_state(manifest['sources'])
                    if any(
                        self._source_path(name).is_file() and not source_matches_digest(self._source_path(name), info['sha256'])
                        for name,info in manifest['sources'].items()
                    ):
                        raise DashboardUnavailable('A saved research source failed its checksum check.')
                    model_manifest=manifest.get('refresh',{}).get('model_manifest')
                    if model_manifest in manifest['sources']:
                        model=json.loads(self._source_path(model_manifest).read_text())
                        manifest['lineage']['model_built_at']=model.get('built_at')
                    if self._signature()!=state or self._source_state(manifest['sources'])!=self.source_state:
                        raise DashboardUnavailable('The dashboard bundle changed during verification.')
                    if not manifest['artifacts']['rankings_latest.json']['rows']:
                        raise DashboardUnavailable('The saved ranking is empty.')
                    self.manifest_hash=hashlib.sha256(raw).hexdigest()
                    self.manifest=manifest
                except DashboardUnavailable as problem:
                    self.error=str(problem)
                except (OSError,ValueError,KeyError,TypeError):
                    self.error='A required saved dashboard file or research source is missing or invalid.'
            if self.error:
                raise DashboardUnavailable(self.error)
            return self.manifest

    @lru_cache(maxsize=64)
    def _payload(self, name, file_hash):
        try:
            with (self.bundle/name).open() as stream:
                return json.load(stream)
        except (OSError,ValueError):
            raise DashboardUnavailable('The verified dashboard file could not be read.') from None

    def payload(self, name):
        m=self.verified()
        return self._payload(name,m['artifacts'][name]['sha256'])

    @lru_cache(maxsize=128)
    def _series(self, symbol, cohort, file_hash):
        path=self.bundle/'stock_history.sqlite'
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
                conn.row_factory=sqlite3.Row
                prices=conn.execute('SELECT date,close FROM price_history WHERE symbol=? ORDER BY date',(symbol,))
                adjusted=[dict(r) for r in prices]
                ranks=conn.execute('SELECT date,rank,percentile,size FROM rank_history WHERE symbol=? AND cohort=? ORDER BY date',(symbol,cohort))
                return adjusted,[dict(r) for r in ranks]
        except sqlite3.Error:
            raise DashboardUnavailable('The verified history could not be read.') from None

    def series(self, symbol, cohort):
        m=self.verified()
        return self._series(symbol,cohort,m['artifacts']['stock_history.sqlite']['sha256'])

    @lru_cache(maxsize=512)
    def _sparkline(self, symbol, points, file_hash):
        path=self.bundle/'stock_history.sqlite'
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
                rows=conn.execute(
                    'SELECT date, close FROM price_history WHERE symbol=? ORDER BY date DESC LIMIT ?',
                    (symbol,points),
                ).fetchall()
                ordered=list(reversed(rows))
                closes=[round(float(r[1]),4) for r in ordered if r[1] is not None]
                dates=[str(r[0]) for r in ordered if r[1] is not None]
                return {
                    'dates':dates,
                    'closes':closes,
                    'start_close':closes[0] if closes else None,
                    'end_close':closes[-1] if closes else None,
                }
        except sqlite3.Error:
            raise DashboardUnavailable('The verified history could not be read.') from None

    def sparklines(self, symbols, points=21):
        m=self.verified()
        file_hash=m['artifacts']['stock_history.sqlite']['sha256']
        return {sym:self._sparkline(sym,points,file_hash) for sym in symbols}


router=APIRouter(prefix='/api/v2')
dashboard_store=DashboardStore()


@lru_cache(maxsize=5)
def refreshed_store(path):
    return DashboardStore(path,ROOT)


def active_dashboard(default):
    if default is not dashboard_store:
        return default
    parent=ROOT/'data/refresh/accepted'
    if hold := active_hold(ROOT):
        pinned = (ROOT / hold.bundle).resolve()
        if not pinned.is_relative_to(parent.resolve()):
            raise ValueError('Refresh hold must reference an accepted dashboard bundle.')
        return refreshed_store(pinned)
    try:
        pointer=json.loads((parent/'current.json').read_text())
        bundle=(ROOT/pointer['bundle']).resolve()
        if not bundle.is_relative_to(parent.resolve()):
            return default
        candidate=refreshed_store(bundle)
        return candidate if candidate.verified()['as_of']==pointer['as_of'] else default
    except (OSError,ValueError,KeyError,DashboardUnavailable):
        return default


def _store(request):
    return active_dashboard(request.app.state.dashboard_store)


def bundle_manifest_path(store):
    return str((store.bundle/'manifest.json').relative_to(store.root))


def problem(message, kind, code=503):
    return JSONResponse({'status':'unavailable','reason':message,'as_of':None,
                         'source':[PATH+'manifest.json'],'definition':DEFINITIONS[kind]},status_code=code)


def envelope(store, kind, data, sources):
    m=store.verified()
    return {'status':'available','as_of':m['as_of'],'snapshot_sha256':store.manifest_hash,'source':sources,'definition':DEFINITIONS[kind],'data':data}


def describe_fields(manifest):
    vendors={name:entry[0] for name,entry in manifest['freshness_sources'].items()}
    info=manifest.get('refresh',{})
    if info:
        vendors.update({TAPE:info['tape'], SNAPSHOT:info['features'], EXP+'baseline.json':info['baseline'],
                        EXP+'basket_win_rate_observed.json':info['basket_observed'],
                        EXP+'basket_win_rate.json':info['basket_complete']})
    return {field:{'source':vendors.get(source,source),'definition':note}
            for field,(source,note) in FIELD_DEFINITIONS.items()}


def current_ranking(store, cohort):
    payload=store.payload('rankings_latest.json')
    return payload,payload['cohorts'][cohort]


@router.get('/meta')
def meta(request: Request):
    from api.rc_snapshot import load, source
    store=_store(request)
    try:
        m=store.verified()
        today=datetime.now(ZoneInfo('Asia/Kolkata')).date()
        sources=[{'label':label,'path':path,'as_of':day,**age_status(day,today)}
                 for label,(path,day) in m['freshness_sources'].items()]
        data={'sources':sources,'lineage':m['lineage'],'counts':m['counts'],'build_commit':m['build_commit'],
              'built_at':m['built_at'],'manifest_hash':store.manifest_hash,'thresholds':THRESHOLDS,
              'fields':describe_fields(m),'prices':m['prices'],
              'artifacts':[{'label':v['label'],'path':v['path'],**m['sources'].get(v['path'],{})} for v in sources]}
        if m.get('refresh') or (store is dashboard_store and (ROOT/'logs/refresh').exists()):
            data['refresh']=local_refresh_status(store.root,m)
        if request.app.state.dashboard_store is not dashboard_store:
            return envelope(store, 'meta', data, [bundle_manifest_path(store)])
        snapshot = load()
        rc = snapshot[0]
        data['release_candidate'] = {'snapshot_id': rc['snapshot_id'],
            'market_date': rc['market_date'], 'release_version': rc['model_release_version'],
            'qualification': 'release_candidate_prospective_pending',
            'predictions_sha256': rc['predictions_sha256']}
        data['market_archive'] = {'as_of': m['as_of'], 'sha256': store.manifest_hash}
        data['manifest_hash'] = rc['predictions_sha256']
        data['counts'] = {'full': rc['engine_eligibility']['return_ranking_v1'],
                          'liquid': int(snapshot[2]['return_rank_liquid'].notna().sum())}
        data['lineage'] = {**data['lineage'], 'model': 'v0.14.1-rc1 / p04_t1_58f',
                           'calendar_training_end': '2026-11-11',
                           'last_fit_observation': '2026-11-11', 'horizon': 21}
        return {'status': 'available', 'as_of': rc['market_date'],
                'snapshot_sha256': rc['predictions_sha256'],
                'qualification': 'release_candidate_prospective_pending',
                'source': [source(rc)],
                'definition': DEFINITIONS['meta'], 'data': data}
    except (OSError, ValueError, KeyError, DashboardUnavailable) as error:
        return problem(str(error),'meta')


@router.get('/rankings')
def rankings(request: Request, cohort: Cohort='full'):
    if request.app.state.dashboard_store is dashboard_store:
        from api.rc_snapshot import load, ranking_rows, source
        try:
            snapshot = load()
            metadata = snapshot[0]
            store = _store(request)
            context = {r['symbol']: r for r in current_ranking(store, cohort)[1]} if store.verified()['as_of'] == metadata['market_date'] else {}
            rows = ranking_rows(cohort, context, snapshot)
            return {'status': 'available', 'as_of': metadata['market_date'],
                    'snapshot_id': metadata['snapshot_id'], 'snapshot_sha256': metadata['predictions_sha256'],
                    'release_version': metadata['model_release_version'],
                    'qualification': 'release_candidate_prospective_pending',
                    'source': [source(metadata)],
                    'definition': DEFINITIONS['rankings'],
                    'data': {'cohort': cohort, 'rows': rows, 'prior_date': None}}
        except (OSError, ValueError, KeyError, DashboardUnavailable) as error:
            return problem(f'Release-candidate rankings unavailable: {error}', 'rankings')

    store=_store(request)
    try:
        payload,rows=current_ranking(store,cohort)
        data={'cohort':cohort,'rows':rows,'prior_date':payload['prior_date']}
        files=describe_fields(store.verified())
        return envelope(store,'rankings',data,[files['rank']['source'],files['ret_21d']['source']])
    except DashboardUnavailable as error:
        return problem(str(error),'rankings')


@router.get('/stocks/{symbol}')
def stocks(request: Request, symbol: str, cohort: Cohort='full'):
    if request.app.state.dashboard_store is dashboard_store:
        from api.rc_snapshot import load, market_context, ranking_rows, prediction, price_history, source
        symbol = symbol.upper()
        if not SYMBOL.fullmatch(symbol):
            return problem('Unknown symbol.', 'stocks', 404)
        try:
            snapshot = load()
            metadata = snapshot[0]
            day = metadata['market_date']
            model = prediction(symbol, snapshot)
            if model is None:
                return problem('Unknown symbol.', 'stocks', 404)
            store = _store(request)
            manifest = store.verified()
            same_day = manifest['as_of'] == day
            context = {r['symbol']: r for r in current_ranking(store, 'full')[1]} if same_day else {}
            quote = market_context(day, context).get(symbol, {})
            identity = {'symbol': symbol, 'name': quote.get('name'), 'liquid': model['liquid']}
            selected = next((r for r in ranking_rows(cohort, context, snapshot) if r['symbol'] == symbol), None)
            archive_prices, _ = store.series(symbol, cohort)
            prices = [p for p in archive_prices if p['date'] <= day] or price_history(symbol, day)
            history = [{k: selected[k] for k in ('date', 'rank', 'percentile', 'size')}] if selected else []
            warning = ANOMALIES.get(day, {}).get(symbol)
            ownership, activity, actions = None, None, []
            if same_day:
                try:
                    ownership, activity, actions = stock_context(store.root, manifest, symbol, prices)
                except (OSError, ValueError, KeyError):
                    pass
            data = {'cohort': cohort, 'identity': identity, 'ranked': selected, 'prior_date': None,
                    'quote': {k: quote.get(k) for k in ('close', 'close_date', 'ret_21d', 'delivery_pct', 'vol_20d', 'vol_60d')},
                    'prices': prices, 'history': history, 'pilot': None, 'pilot_news_end': None,
                    'volatility_warning': warning, 'rank_history_warning_from': warning['date'] if warning else None,
                    'institutional_pct': ownership, 'price_activity': activity, 'corporate_actions': actions,
                    'prediction': model}
            return {'status': 'available', 'as_of': day,
                    'snapshot_id': metadata['snapshot_id'], 'snapshot_sha256': metadata['predictions_sha256'],
                    'release_version': metadata['model_release_version'],
                    'qualification': 'release_candidate_prospective_pending',
                    'source': [source(metadata), describe_fields(manifest)['price_history']['source']],
                    'definition': DEFINITIONS['stocks'], 'data': data}
        except (OSError, ValueError, KeyError, DashboardUnavailable) as error:
            return problem(f'Release-candidate stock unavailable: {error}', 'stocks')

    store=_store(request)
    symbol=symbol.upper()
    if not SYMBOL.fullmatch(symbol):
        return problem('Unknown symbol.','stocks',404)
    try:
        payload,rows=current_ranking(store,cohort)
        identity=next((r for r in payload['cohorts']['full'] if r['symbol']==symbol),None)
        if not identity:
            return problem('Unknown symbol.','stocks',404)
        selected=next((r for r in rows if r['symbol']==symbol),None)
        prices,history=store.series(symbol,cohort)
        pilot=store.payload('pilot.json')
        data={'cohort':cohort,'identity':{k:identity[k] for k in ('symbol','name','liquid')},
              'ranked':selected,'prior_date':payload['prior_date'],'prices':prices,'history':history,
              'pilot':pilot['symbols'].get(symbol),'pilot_news_end':pilot['coverage']['news']}
        manifest=store.verified()
        warning=ANOMALIES.get(manifest['as_of'],{}).get(symbol)
        try:
            ownership,activity,actions=stock_context(store.root,manifest,symbol,prices)
        except (OSError, ValueError, KeyError):
            ownership,activity,actions=None,None,[]
        data.update(volatility_warning=warning, rank_history_warning_from=warning['date'] if warning else None,
                    institutional_pct=ownership, price_activity=activity, corporate_actions=actions)
        fields=describe_fields(manifest)
        return envelope(store,'stocks',data,[fields['rank']['source'],fields['ret_21d']['source'],fields['price_history']['source'],PILOT_PRICES,NEWS,SENTIMENT])
    except (OSError, ValueError, KeyError, DashboardUnavailable) as error:
        return problem('Verified stock history is unavailable.' if not isinstance(error, DashboardUnavailable) else str(error),'stocks')


@router.get('/evidence')
def evidence(request: Request):
    store=_store(request)
    try:
        sources=[EXP+'baseline.json',TAPE,WALK,'results/ranking_upgrade/legacy_replay.json',
                 EXP+'basket_win_rate_observed.json',EXP+'basket_win_rate.json']
        fields=describe_fields(store.verified())
        sources.extend(fields[k]['source'] for k in ('ic','buckets','observed','complete'))
        return envelope(store,'evidence',store.payload('evidence.json'),list(dict.fromkeys(sources)))
    except DashboardUnavailable as error:
        return problem(str(error),'evidence')


@router.get('/limits')
def limits(request: Request):
    store=_store(request)
    try:
        data={**store.payload('limits.json')}
        if store.verified().get('refresh') or (store is dashboard_store and (ROOT/'logs/refresh').exists()):
            data['refresh']=local_refresh_status(store.root,store.verified())
        return envelope(store,'limits',data,['feature_registry.json','DATASET_VALUE_REPORT.md',
                        'FIX_REPORT.md','STOCKREASON_SYSTEM_AUDIT.md',WALK])
    except DashboardUnavailable as error:
        return problem(str(error),'limits')


@router.get('/risk')
def risk(request: Request, cohort: Cohort='full'):
    store=_store(request)
    try:
        payload,rows=current_ranking(store,cohort)
        lower,upper=payload['bands']
        known=[r for r in rows if r['vol_20d'] is not None and r['vol_20d_percentile'] is not None]
        known.sort(key=lambda r:(r['vol_20d'],r['symbol']))
        calm=sum(r['vol_20d_percentile']<=lower for r in known)
        high=sum(r['vol_20d_percentile']>upper for r in known)
        pilot=store.payload('pilot.json')
        latest=[{'symbol':symbol,**item['interval']} for symbol,item in pilot['symbols'].items() if item['interval']]
        fields=('symbol','name','vol_20d','vol_20d_percentile')
        data={'cohort':cohort,'thresholds':payload['bands'],'values':[p['vol_20d'] for p in known],
              'bands':{'calm':calm,'normal':len(known)-calm-high,'high':high,'unavailable':len(rows)-len(known)},
              'lowest':[{k:r[k] for k in fields} for r in known[:8]],
              'highest':[{k:r[k] for k in fields} for r in reversed(known[-8:])],
              'intervals':latest,'pilot_size':len(pilot['symbols'])}
        return envelope(store,'risk',data,[describe_fields(store.verified())['vol_20d']['source'],PILOT_PRICES])
    except DashboardUnavailable as error:
        return problem(str(error),'risk')


@router.get('/sparklines')
def sparklines(request: Request, symbols: str='', points: int=21):
    store=_store(request)
    try:
        n=max(2,min(int(points),63))
        cleaned=[]
        for raw in symbols.split(','):
            sym=raw.strip().upper()
            if sym and SYMBOL.fullmatch(sym) and sym not in cleaned:
                cleaned.append(sym)
            if len(cleaned)>=24:
                break
        series=store.sparklines(cleaned,n) if cleaned else {}
        fields=describe_fields(store.verified())
        return envelope(store,'sparklines',{'points':n,'sparklines':series},[fields['price_history']['source']])
    except DashboardUnavailable as error:
        return problem(str(error),'sparklines')


@router.get('/source')
def source_detail(request: Request, path: str):
    store=_store(request)
    try:
        m=store.verified()
        if path not in m['sources']:
            return problem('Source not found in the saved manifest.','source',404)
        return envelope(store,'source',{'path':path,**m['sources'][path]},[bundle_manifest_path(store)])
    except DashboardUnavailable as error:
        return problem(str(error),'source')
