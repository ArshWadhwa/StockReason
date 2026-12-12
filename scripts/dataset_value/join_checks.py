"""Confirm action-window differences, filing coverage and candidate-input gaps."""

import numpy as np
import pandas as pd

from scripts.dataset_value.diagnostics import vendor_frames
from scripts.dataset_value.experiment import CACHE, OUT, write_json
from scripts.dataset_value.inventory import I, Q


def structural_window_errors():
    price=pd.read_parquet(CACHE/'prices.parquet',
                          columns=['date','symbol','isin','close','adj_close','ret_21d','ret_63d','ret_126d'])
    price=price.sort_values(['symbol','date']).reset_index(drop=True)
    actions=vendor_frames('actions/nse_*.parquet',['isin','ex_date','type']).dropna()
    actions=actions.loc[actions.type.isin(['bonus','split','demerger','rights'])].drop_duplicates()
    action_days={key:np.sort(pd.to_datetime(g.ex_date).to_numpy()) for key,g in actions.groupby(['isin','type'])}
    group=price.groupby('symbol',sort=False)
    observed=price.groupby('isin',sort=False).indices
    result={}
    for h in (21,63,126):
        first=group.date.shift(h)
        same=price['isin'].eq(group['isin'].shift(h)) & first.notna()
        end=price.date
        base=price[f'ret_{h}d']
        raw=price.close/group.close.shift(h)-1
        adjusted=price.adj_close/group.adj_close.shift(h)-1
        summary={}
        for (isin,kind),events in action_days.items():
            positions=observed.get(isin)
            if positions is None:
                continue
            valid=positions[same.iloc[positions].to_numpy()]
            starts=np.searchsorted(events,first.iloc[valid].to_numpy(),side='right')
            ends=np.searchsorted(events,end.iloc[valid].to_numpy(),side='right')
            selected=valid[(starts<ends)&base.iloc[valid].notna().to_numpy()]
            count=summary.setdefault(kind,[0,0,0])
            count[0]+=len(selected)
            count[1]+=int(raw.iloc[selected].sub(base.iloc[selected]).abs().gt(1e-5).sum())
            count[2]+=int(adjusted.iloc[selected].sub(base.iloc[selected]).abs().gt(1e-5).sum())
        result[str(h)]={k:dict(zip(['windows','raw_disagreements','adjusted_disagreements'],v)) for k,v in summary.items()}
    return result


def financial_checks():
    q=pd.read_parquet(Q,columns=['exchange_code','quarter_end','report_date','basis','source','sector'])
    q['bse_numeric']=q.exchange_code.str.match(r'^BSE:\d+$',na=False)
    q['report_same_as_quarter_end']=pd.to_datetime(q.report_date,errors='coerce').eq(pd.to_datetime(q.quarter_end,errors='coerce'))
    prices=pd.read_parquet(CACHE/'candidate_features.parquet')
    columns=[c for c in prices if c.startswith('quarter_')]
    covered=prices.loc[prices[columns].notna().any(axis=1),['date','symbol']]
    by_year={str(year):{'stock_days':len(g),'symbols':g.symbol.nunique()}
             for year,g in covered.groupby(covered.date.dt.year)}
    latest=q.loc[q.report_same_as_quarter_end].groupby('source').size().sort_values(ascending=False)
    examples={}
    for p in sorted((I.parent/'external/company_financials/Phddata/downloads').glob('brsr_*.gz')):
        frame=pd.read_csv(p,nrows=3,low_memory=False)
        id_cols=[name for name in frame if name in ('fy','symbol','section','principle','metric','label','field','data_type','source')]
        examples[p.name]={'columns':list(frame),'non_null_in_first_three':frame.notna().sum().to_dict(),
                          'sample_identifier_fields':frame[id_cols].fillna('').to_dict(orient='records')}
    return {'quarterly_numeric_bse_rows':int(q.bse_numeric.sum()),
            'quarterly_numeric_bse_codes':int(q.loc[q.bse_numeric,'exchange_code'].nunique()),
            'quarterly_report_same_as_end_by_source':latest.to_dict(),
            'quarterly_any_feature_symbols':covered.symbol.nunique(),
            'quarterly_any_feature_stock_days':len(covered),'quarterly_any_feature_by_year':by_year,
            'brsr_sample':examples}


if __name__=='__main__':
    write_json(OUT/'diagnostic_action_windows.json',structural_window_errors())
    write_json(OUT/'diagnostic_quarterly_brsr.json',financial_checks())
