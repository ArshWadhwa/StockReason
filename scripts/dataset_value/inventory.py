"""Read-only inventory of the candidate inputs using bounded-memory scans."""
import csv
import gzip
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

D = Path('data')
O = Path('results/dataset_experiments')
S = D/'external/sector_indices'
I = D/'indian-markets'
Q = D/'external/company_financials/quarterly_SAMPLE_2018_2026/data/train.parquet'
E = D/'external/corporate_announcements/nse_corporate_announcements_2024_onward.parquet'


def literal(s):
    return "'" + str(s).replace("'","''") + "'"


def ref(s):
    return '"' + s.replace('"','""') + '"'


def source(path):
    read = 'read_parquet' if '.parquet' in str(path) else 'read_csv_auto'
    return f'{read}({literal(path)}, union_by_name=true)'


def specs():
    yield 'canonical', D/'processed/canonical_panel.parquet','symbol','date',['date','symbol']
    for side in ('nse','bse'):
        for family in ('nse' if side=='nse' else 'bse','prices_adjusted','actions','metrics','symbol_history','universe','delivery'):
            dates = {'actions':'ex_date','symbol_history':'valid_from','universe':'rebalance_date'}
            patterns = {'actions':f'{side}_*.parquet','prices_adjusted':f'{side}_*.parquet','metrics':f'{side}_*.parquet',
                        'symbol_history':f'{side}.parquet','universe':f'{side}_liquid.parquet','delivery':f'{side}/year=*/*.parquet'}
            key = {'actions':['symbol','ex_date','type'],'symbol_history':['isin','symbol','valid_from'],
                   'universe':['rebalance_date','symbol'], 'metrics':['date','symbol']}
            yield f'{family}_{side}',I/family/patterns.get(family,'year=*/*.parquet'),'symbol',dates.get(family,'date'),key.get(family,['date','symbol','series'])
    yield 'quarterly',Q,'exchange_code','report_date',['exchange_code','quarter_end','basis']
    yield 'announcements',E,'symbol','dissemination_ts',['seq_id']
    for file in sorted((D/'external/company_financials/Phddata/downloads').glob('*.gz')):
        yield file.name,file,'symbol','fy_end_year',['symbol','basis','fy_end_year'] if file.name.startswith('fin_') else ['symbol','fy']
    for file in sorted(S.glob('*.parquet')):
        yield file.stem,file,None,'Date',['Date']
    yield 'sector_history_csv',S/'sector_more_2015_2026/dataset/NIFTY.csv','index_name','trade_date',['index_name','trade_date']
    for name in ('_flat','_wide','_qoq_delta','_signals'):
        yield name,D/f'{name}.csv','ticker','period',['ticker','period']
    yield 'pilot_news',D/'raw/news/headlines.parquet','ticker','timestamp',['ticker','timestamp','title']
    yield 'pilot_sentiment',D/'processed/sentiment_features.parquet','ticker','date',['ticker','date']


def run():
    db = duckdb.connect(config={'memory_limit':'2200MB','threads':1,'preserve_insertion_order':False,'temp_directory':'/tmp/stockreason-dataset-value-duck'})
    panel = source(D/'processed/canonical_panel.parquet')
    history = source(I/'symbol_history/nse.parquet')
    db.execute(f'create temp table canonical as select distinct symbol from {panel}')
    db.execute(f'create temp table canonical_id as select distinct h.isin from {history} h join canonical c using(symbol) where h.isin is not null')
    result = []
    for name,path,symbol,date,key in specs():
        print(f'inventory {name}',flush=True)
        relation = source(path)
        listed = db.execute(f'describe select * from {relation}').fetchall()
        names = {row[0]:row[1] for row in listed}
        fields = [k for k in key if k in names]
        symbol = symbol if symbol in names else None
        if date not in names:
            date = next((k for k in ('fy','latest_period','date','timestamp') if k in names),None)
        expr = ['count(*)']
        if symbol:
            expr += [f'count(distinct {ref(symbol)})',f'count(distinct case when cast({ref(symbol)} as varchar) in (select symbol from canonical) then {ref(symbol)} end)']
        if 'isin' in names:
            expr += ['count(distinct case when isin in (select isin from canonical_id) then isin end)']
        if date:
            expr += [f'min({ref(date)})', f'max({ref(date)})']
        if len(fields)==len(key) and fields:
            expr += ['count(*) - count(distinct row('+','.join(map(ref,fields))+'))']
        sampled_cols = list(names)
        expr += [f'count(*) - count({ref(c)})' for c in sampled_cols]
        vals = iter(db.execute('select '+','.join(expr)+f' from {relation}').fetchone())
        item = dict(dataset=name,path=str(path),rows=next(vals),columns=names,key=fields)
        if symbol:
            item['distinct_identifiers'] = next(vals)
            item['direct_canonical_overlap'] = next(vals) if symbol!='index_name' else (next(vals) and None)
            if symbol=='index_name':
                item['direct_canonical_overlap']=None
        if 'isin' in names:
            item['canonical_isins_overlap_unfiltered_by_date'] = next(vals)
        if date:
            item.update(date_field=date,first=next(vals),last=next(vals))
        if len(fields)==len(key) and fields:
            item['extra_rows_at_key'] = next(vals)
        item['null_counts'] = {c:next(vals) for c in sampled_cols}
        item['source_temporal_fields'] = {c:t for c,t in names.items() if any(x in c.lower() for x in ('date','time','period','fy','_ts','valid_','timestamp','checked_at'))}
        result.append(item)
    needle = ('open_interest','put_call_ratio','pcr','fii_flow','dii_flow','fii_net','dii_net')
    hits = []
    for path in D.rglob('*'):
        if not path.is_file() or '/.git/' in str(path) or '/.cache/' in str(path):
            continue
        cols=[]
        if path.suffix=='.parquet':
            cols=pq.ParquetFile(path).schema_arrow.names
        elif path.suffix in ('.csv','.gz'):
            opener = gzip.open if path.suffix=='.gz' else open
            with opener(path,'rt',encoding='utf-8-sig') as stream:
                cols=next(csv.reader(stream),[])
        for value in [path.name,*cols]:
            if any(word in value.lower().replace('-','_').replace(' ','_') for word in needle):
                hits.append((str(path),value))
    (O/'inventory.json').write_text(json.dumps({'datasets':result,'flows_derivatives_matches':hits},indent=2,default=str)+'\n')


if __name__=='__main__':
    run()
