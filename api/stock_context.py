"""Supplement saved price and rank histories with verified, dated context."""
from functools import lru_cache
from math import isclose, isfinite

import pandas as pd
import pyarrow.parquet as pq

from scripts.quant_integration.daily_risk_ledger import check, read, under


@lru_cache(maxsize=64)
def rows(path, digest, symbol, columns):
    file = check(path, digest)
    schema = set(pq.ParquetFile(file).schema_arrow.names)
    if not set(columns) <= schema:
        return []
    filters = [('symbol', '==', symbol)]
    if 'series' in schema:
        filters.append(('series', '==', 'EQ'))
    return pd.read_parquet(file, columns=list(columns), filters=filters).to_dict('records')


def context(root, manifest, symbol, prices):
    sources = manifest['sources']
    refresh = manifest.get('refresh', {})
    features = refresh.get('features')
    owned = rows(under(root, features), sources[features]['sha256'], symbol,
                 ('date', 'institutional_pct')) if features in sources else []
    current = next((r['institutional_pct'] for r in owned
                    if str(r['date'])[:10] == manifest['as_of']), None)
    ownership = float(current) if current is not None and isfinite(current) else None
    quotes = {}
    for key, record in sources.items():
        if '/prices_adjusted/nse_' not in key or not prices:
            continue
        for quote in rows(under(root, key), record['sha256'], symbol,
                          ('date','open','high','low','adj_close','adj_factor_cumulative','volume')):
            day = str(quote['date'])[:10]
            quotes.setdefault(day, []).append(quote)
    activity = {}
    for price in prices:
        match = [r for r in quotes.get(price['date'], ())
                 if r['adj_close'] is not None and isclose(price['close'], r['adj_close'], rel_tol=1e-6)]
        if len(match) != 1:
            continue
        q = match[0]
        factor = q['adj_factor_cumulative']
        activity[price['date']] = {
            **{k: float(q[k]*factor) if q[k] is not None and factor is not None
               and isfinite(q[k]*factor) else None for k in ('open','high','low')},
            'volume': int(q['volume']) if q['volume'] is not None and isfinite(q['volume']) else None,
        }
    actions = []
    for key, record in sources.items():
        if not key.endswith('/sources/provenance.json'):
            continue
        provenance = check(under(root, key), record['sha256'])
        for name, file in read(provenance)['files'].items():
            if not name.startswith('actions/nse_'):
                continue
            for item in rows(under(provenance.parent, name), file['sha256'], symbol, ('ex_date','type')):
                day = str(item['ex_date'])[:10]
                if prices and prices[0]['date'] <= day <= prices[-1]['date']:
                    marker = {'date': day, 'type': item['type']}
                    if marker not in actions:
                        actions.append(marker)
    return ownership, activity, actions
