"""Experimental feature and label builders. No serving imports or write access to inputs."""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

CACHE = Path('/tmp/stockreason-dataset-value')
OUT = Path('results/dataset_experiments')
DATA = Path('data')
QUARTER = DATA/'external/company_financials/quarterly_SAMPLE_2018_2026/data/train.parquet'


def build_prices():
    db = duckdb.connect(config={'memory_limit':'1600MB','threads':1,'temp_directory':'/tmp/stockreason-dataset-value-price','preserve_insertion_order':False})
    db.execute(f"""
    copy (
      with vendor as (
        select date,symbol,series,isin,open,high,low,prev_close,turnover,close raw_close,
          adj_close,adj_factor_cumulative,
          count(*) over (partition by date,symbol,series) as n
        from read_parquet('data/indian-markets/prices_adjusted/nse_*.parquet')
      )
      select p.symbol,p.date,p.close,p.ret_21d,p.ret_63d,p.ret_126d,
        p.target_return_nominal_21d nominal,p.target_realization_date_21d realized,
        v.* exclude(symbol,date,series,n)
      from read_parquet('data/processed/canonical_panel.parquet') p
      left join vendor v on p.symbol=v.symbol and p.date=v.date and p.series=v.series and v.n=1
      order by p.symbol,p.date
    ) to '{CACHE/'prices.parquet'}' (format parquet)
    """)


def lag_previous_session(frame, sessions, columns):
    """Values come from exactly the prior observed exchange session."""
    prev = pd.Series(sessions[:-1], index=sessions[1:])
    group = frame.groupby('symbol', observed=True, sort=False)
    return group[columns].shift().where(frame.date.map(prev).eq(group.date.shift()),np.nan,axis=0)


def valid_symbol_date(rows, history, key, day):
    joined = rows.merge(history, left_on=key, right_on='isin', how='left')
    joined = joined.loc[joined[day].ge(joined.valid_from) & joined[day].le(joined.valid_to)]
    joined = joined.loc[~joined.duplicated('row_id',keep=False)]
    return joined.set_index('row_id').symbol


def first_known_quarters(source, nse_history, bse_history, sessions, canonical):
    """Use an explicit public report date. No date proxy and no forward filling a revision."""
    if {'report_date','quarter_end','exchange_code'} - set(source):
        raise ValueError('Quarterly features require filing availability and identifiers')
    df = source.reset_index(drop=True).copy()
    df['row_id'] = df.index
    df['report_date'] = pd.to_datetime(df.report_date, errors='coerce').dt.normalize()
    df['quarter_end'] = pd.to_datetime(df.quarter_end, errors='coerce').dt.normalize()
    df['exchange_code'] = df.exchange_code.astype('string').str.strip().str.upper()
    measurements = ['revenue_inr','net_profit_inr','ebitda_inr']
    df['basis'] = df.basis.replace('',pd.NA)
    valid_date = df.report_date.notna() & df.quarter_end.notna() & df.report_date.ge(df.quarter_end)
    df['symbol'] = df.exchange_code.where(df.exchange_code.isin(canonical))
    # An exact ticker must be valid on the report date in the local NSE listing history.
    direct = df.loc[df.symbol.notna(),['row_id','symbol','report_date']].merge(
        nse_history[['symbol','valid_from','valid_to']].drop_duplicates(), on='symbol')
    listed = direct.loc[direct.report_date.ge(direct.valid_from)&direct.report_date.le(direct.valid_to),'row_id']
    df['symbol'] = df.symbol.where(df.row_id.isin(listed))
    bse = df.loc[df.exchange_code.str.startswith('BSE:',na=False),['row_id','exchange_code','report_date']].copy()
    bse['scrip'] = bse.exchange_code.str.removeprefix('BSE:')
    matches = bse.merge(bse_history,left_on='scrip',right_on='symbol',how='inner')
    matches = matches.loc[matches.report_date.ge(matches.valid_from)&matches.report_date.le(matches.valid_to),
                          ['row_id','isin','report_date']].drop_duplicates()
    matches = matches.loc[~matches.duplicated('row_id',keep=False)]
    by_isin = valid_symbol_date(matches,nse_history,'isin','report_date')
    mapped_bse = df.row_id.map(by_isin).astype('string')
    df['symbol'] = df.symbol.fillna(mapped_bse.where(mapped_bse.isin(canonical)))
    raw_mapping = {
        'raw_rows':len(df), 'invalid_dates':int((~valid_date).sum()),
        'same_day_as_quarter_end':int(df.report_date.eq(df.quarter_end).sum()),
        'mapped_rows':int(df.symbol.notna().sum()), 'bse_mapped_rows':int(len(by_isin)),
        'mapped_symbols':int(df.symbol.nunique()), 'basis_missing':int(df.basis.isna().sum()),
    }
    # Once the same quarter and basis have been disclosed, suppress all later revisions.
    usable = df.loc[valid_date & df.symbol.notna() & df.basis.notna()].sort_values('report_date')
    usable = usable.drop_duplicates(['symbol','quarter_end','basis','report_date',*measurements])
    key = ['symbol','quarter_end','basis']
    valid_first = usable.loc[usable.report_date.eq(usable.groupby(key).report_date.transform('min'))]
    valid_first = valid_first.loc[~valid_first.duplicated(key,keep=False)]
    idx = sessions.searchsorted(valid_first.report_date, side='right')
    valid_first = valid_first.loc[idx < len(sessions)].assign(available=sessions[idx[idx < len(sessions)]])
    raw_mapping['eligible_first_rows'] = len(valid_first)
    raw_mapping['eligible_symbols'] = valid_first.symbol.nunique()
    return valid_first, raw_mapping


def quarterly_signals(filings):
    rows = []
    financial = ['revenue_inr','net_profit_inr','ebitda_inr']
    for (symbol,basis), group in filings.groupby(['symbol','basis']):
        known, changes = {}, {}
        for row in group.sort_values(['available','quarter_end']).itertuples():
            # Previous amounts and surprises are looked up only among already released quarters.
            quarter = row.quarter_end.to_period('Q')
            current = np.array([np.nan if pd.isna(getattr(row,k)) else getattr(row,k) for k in financial], dtype=float)
            if quarter in known:
                continue
            prior = known.get(quarter-1,np.full(3,np.nan))
            yoy = known.get(quarter-4,np.full(3,np.nan))
            qoq = (current-prior)/np.where(prior>0,prior,np.nan)
            yoy_growth = (current-yoy)/np.where(yoy>0,yoy,np.nan)
            past = [changes[q][0] for q in (quarter-1,quarter-2,quarter-3,quarter-4)
                    if q in changes and np.isfinite(changes[q][0])]
            surprise = qoq[0]-np.mean(past) if len(past)>=2 else np.nan
            known[quarter] = current
            changes[quarter] = qoq
            rows.append([symbol,basis,row.available,row.quarter_end,*qoq,*yoy_growth,
                         current[1]/current[0] if current[0]>0 else np.nan,
                         current[2]/current[0] if current[0]>0 else np.nan,surprise])
    cols = ['symbol','basis','available','quarter_end',
            *[f'quarter_qoq_{f}' for f in financial],*[f'quarter_yoy_{f}' for f in financial],
            'quarter_profit_margin','quarter_ebitda_margin','quarter_growth_surprise']
    out = pd.DataFrame(rows,columns=cols)
    if out.empty:
        return out
    # At the same publication date prefer consolidated figures. Never replace an earlier date.
    out['preferred'] = out.basis.eq('consolidated')
    out = out.sort_values(['symbol','available','quarter_end','preferred']).drop_duplicates(['symbol','available'],keep='last')
    return out.drop(columns=['preferred','basis','quarter_end'])


def style_signals(price, sessions):
    group = price.groupby('symbol',observed=True,sort=False)
    previous = group.adj_close.shift()
    same_factor = price.adj_factor_cumulative.eq(group.adj_factor_cumulative.shift()) & price['isin'].eq(group['isin'].shift())
    previous_session = price.date.map(pd.Series(sessions[:-1],index=sessions[1:]))
    same_session = previous_session.eq(group.date.shift())
    # Ratio cancels any constant later split factor. Do not use a cross-factor daily ratio.
    r = (price.adj_close/previous - 1).where(same_factor & same_session)
    def market(name):
        close = pd.read_parquet(DATA/f'external/sector_indices/{name}.parquet')['Close'].reindex(sessions)
        return price.date.map(close.pct_change(fill_method=None))
    m = market('NIFTY_500')
    mid = market('NIFTY_MIDCAP_50')
    tilt = mid-m
    valid = r.notna() & m.notna() & tilt.notna()
    r,m,mid,tilt = (v.where(valid).astype('float32') for v in (r,m,mid,tilt))
    def roll(values,n=63):
        return values.groupby(price.symbol,observed=True,sort=False).transform(lambda v:v.rolling(n,min_periods=45 if n==63 else n).mean())
    rm,mm,tm = roll(r),roll(m),roll(tilt)
    vr,vm,vt = roll(r*r)-rm*rm,roll(m*m)-mm*mm,roll(tilt*tilt)-tm*tm
    crm,crt,cmt = roll(r*m)-rm*mm,roll(r*tilt)-rm*tm,roll(m*tilt)-mm*tm
    determinant = vm*vt-cmt*cmt
    b1 = (crm*vt-crt*cmt)/determinant.where(determinant>1e-12)
    b2 = (crt*vm-crm*cmt)/determinant.where(determinant>1e-12)
    style = pd.DataFrame({
        'style_beta_500':crm/vm.where(vm>0),
        'style_beta_midcap':(roll(r*mid)-rm*roll(mid))/(roll(mid*mid)-roll(mid)**2).replace(0,np.nan),
        'style_residual_21':21*(roll(r,21)-b1*roll(m,21)-b2*roll(tilt,21)),
        'style_idio_vol':np.sqrt((vr-b1*crm-b2*crt).clip(lower=0)*252),
    })
    return lag_previous_session(price.join(style),sessions,list(style))


def adjusted_labels(price):
    # Fixed realization date and same ISIN prevent ticker reuse making a target.
    indexed = price.set_index(['date','symbol'])
    realized = pd.MultiIndex.from_arrays([price.realized,price.symbol])
    observed = indexed[['adj_close','isin']].reindex(realized)
    return (observed.adj_close.to_numpy()/price.adj_close-1).where(
        price.nominal.notna() & price['isin'].notna() & price['isin'].ne('') & price['isin'].eq(observed['isin'].to_numpy())
    )


def run():
    if not (CACHE/'prices.parquet').exists():
        build_prices()
    price = pd.read_parquet(CACHE/'prices.parquet')
    price['symbol'] = price.symbol.astype('category')
    price = price.sort_values(['symbol','date']).reset_index(drop=True)
    sessions = pd.DatetimeIndex(sorted(price.date.unique()))
    adjusted = adjusted_labels(price)
    features = price[['date','symbol']].assign(adjusted_label=adjusted.astype('float32'))
    price['micro_open_gap'] = (price.open/price.prev_close-1).where(price.prev_close.gt(0))
    price['micro_range_turnover'] = ((price.high-price.low)/price.raw_close)/(price.turnover.where(price.turnover>0)/1e6)
    features = features.join(lag_previous_session(price,sessions,['micro_open_gap','micro_range_turnover']))
    print('Price labels and independent microstructure built',flush=True)
    features = features.join(style_signals(price,sessions))
    print('Lagged stock-specific index features built',flush=True)
    h1,h2 = [pd.read_parquet(DATA/f'indian-markets/symbol_history/{market}.parquet') for market in ('nse','bse')]
    for history in (h1,h2):
        for key in ('valid_from','valid_to'):
            history[key] = pd.to_datetime(history[key]).astype('datetime64[ns]')
    filings, mapping = first_known_quarters(pd.read_parquet(QUARTER),h1,h2,sessions,set(price.symbol.cat.categories))
    quarter = quarterly_signals(filings)
    if not quarter.empty:
        q_names = list(quarter.drop(columns=['symbol','available']))
        base = features.loc[features.symbol.isin(quarter.symbol),['date','symbol']].copy()
        quarter['symbol'] = quarter.symbol.astype(features.symbol.dtype)
        quarter['available'] = quarter.available.astype(base.date.dtype)
        base['_row'] = base.index
        joined = pd.merge_asof(base.sort_values('date'),quarter.sort_values('available'),left_on='date',right_on='available',
                               by='symbol',direction='backward',tolerance=pd.Timedelta(days=180))
        if not joined.available.dropna().le(joined.loc[joined.available.notna(),'date']).all():
            raise ValueError('Quarterly feature availability check failed')
        features = features.join(joined.set_index('_row')[q_names])
    for col in features.columns.difference(['date','symbol']):
        features[col] = features[col].astype('float32').replace([np.inf,-np.inf],np.nan)
    features.to_parquet(CACHE/'candidate_features.parquet',index=False)
    coverage = {str(year):{c:int(n) for c,n in g.notna().sum().items() if c not in ('date','symbol')}
                for year,g in features.groupby(features.date.dt.year)}
    (OUT/'candidate_coverage.json').write_text(json.dumps({'quarterly_mapping':mapping,'by_year_nonnull':coverage},indent=2,default=int)+'\n')


if __name__ == '__main__':
    run()
