import React, { useState } from 'react';
import { api } from '../api';
import type { SignalData, PredictionData, ForecastResult } from '../types';
import { SlidersHorizontal, Calendar, AlertCircle } from 'lucide-react';

interface SignalsViewProps {
  signal: SignalData | null;
  prediction: PredictionData | null;
  loading: boolean;
  onOpenBenchmarks?: () => void;
}

// Category classification for visual grouping
export const SignalsView: React.FC<SignalsViewProps> = ({ signal, prediction, loading }) => {

  // Interactive Forecast Simulator state (POST /api/forecast)
  const [simPriceEdit, setSimPriceEdit] = useState<{ ticker: string; value: string } | null>(null);
  const [simHorizon, setSimHorizon] = useState<number>(21);
  const [simModel, setSimModel] = useState<'baseline' | 'lightgbm' | 'catboost'>('baseline');
  const [simResultState, setSimResultState] = useState<{ ticker: string; result: ForecastResult } | null>(null);
  const [simLoading, setSimLoading] = useState<boolean>(false);
  const [simError, setSimError] = useState<string | null>(null);

  const simPrice =
    simPriceEdit && signal && simPriceEdit.ticker === signal.ticker
      ? simPriceEdit.value
      : signal?.current_price
        ? String(signal.current_price)
        : '';
  const simResult =
    simResultState && signal && simResultState.ticker === signal.ticker
      ? simResultState.result
      : null;

  const handleRunForecast = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!signal) return;
    const priceNum = Number(simPrice);
    if (!Number.isFinite(priceNum) || priceNum <= 0) {
      setSimError('Enter a valid positive reference price (INR).');
      return;
    }
    try {
      setSimLoading(true);
      setSimError(null);
      const res = await api.runForecast({
        symbol: signal.ticker,
        current_price: priceNum,
        horizon_days: simHorizon,
        model_type: simModel,
        reference_date: signal.price_origin_date,
      });
      setSimResultState({ ticker: signal.ticker, result: res });
    } catch (err: any) {
      setSimError(err?.message || 'Forecast simulation failed');
    } finally {
      setSimLoading(false);
    }
  };

  if (loading || !signal || !prediction) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <div className="ledger-panel skeleton" style={{ height: '180px' }} />
        <div className="ledger-panel skeleton" style={{ height: '300px' }} />
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      <section className="ledger-panel">
        <h2>Research only</h2>
        <p>Stock recommendations and probabilities are unavailable.</p>
        <h3>Watchlist context · {signal.name}</h3>
        <p>Price as of {signal.price_origin_date}</p>
        <dl>
          <dt>RSI</dt><dd>{signal.watchlist_context.rsi ?? 'Unavailable'}</dd>
          <dt>50-session moving average</dt><dd>{signal.watchlist_context.sma_50 ?? 'Unavailable'}</dd>
          <dt>India VIX</dt><dd>{signal.watchlist_context.india_vix ?? 'Unavailable'}</dd>
          <dt>News sentiment</dt><dd>{signal.watchlist_context.sentiment ?? 'Unavailable'}</dd>
        </dl>
      </section>

      {/* ── Interactive v0.14.0 Forecast Simulator (POST /api/forecast) ── */}
      <div className="ledger-panel" style={{ borderLeft: '4px solid var(--accent)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '12px', marginBottom: '14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <SlidersHorizontal size={18} style={{ color: 'var(--accent)' }} />
            <div>
              <div className="ledger-panel-title">Interactive Forecast & National Stock Exchange Calendar Simulator</div>
              <div style={{ fontSize: '12px', color: 'var(--dash-muted)' }}>
                Replays an archived scenario through <code style={{ fontFamily: 'var(--mono)' }}>POST /api/forecast</code> with nominal price reconstruction, National Stock Exchange holiday skipping, and automatic fail-safe fallback
              </div>
            </div>
          </div>
          {prediction.target_trading_date && (
            <span style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontFamily: 'var(--mono)',
              fontSize: '11px',
              padding: '4px 10px',
              borderRadius: '6px',
              background: 'var(--paper)',
              border: '1px solid var(--rule)',
              color: 'var(--ink)',
              fontWeight: '600',
            }}>
              <Calendar size={12} style={{ color: 'var(--accent)' }} />
              21-Day National Stock Exchange Target: {prediction.target_trading_date}
            </span>
          )}
        </div>

        <form onSubmit={handleRunForecast} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '12px', alignItems: 'end' }}>
          <div>
            <label style={{ display: 'block', fontSize: '11px', fontWeight: '600', color: 'var(--dash-muted)', marginBottom: '5px' }}>
              Reference Price (₹)
            </label>
            <input
              type="number"
              step="0.05"
              min="1"
              value={simPrice}
              onChange={(e) => setSimPriceEdit({ ticker: signal.ticker, value: e.target.value })}
              style={{
                width: '100%',
                padding: '9px 11px',
                borderRadius: '8px',
                border: '1px solid var(--rule)',
                fontFamily: 'var(--mono)',
                fontSize: '13px',
                color: 'var(--ink)',
                background: '#ffffff',
              }}
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '11px', fontWeight: '600', color: 'var(--dash-muted)', marginBottom: '5px' }}>
              Horizon (Trading Days)
            </label>
            <select
              value={simHorizon}
              onChange={(e) => setSimHorizon(Number(e.target.value))}
              className="dash-select"
              style={{ padding: '9px 11px' }}
            >
              <option value={1}>1 Session (Next Day)</option>
              <option value={5}>5 Sessions (1 Week)</option>
              <option value={21}>21 Sessions (1 Month · Primary)</option>
              <option value={63}>63 Sessions (1 Quarter)</option>
              <option value={126}>126 Sessions (6 Months)</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '11px', fontWeight: '600', color: 'var(--dash-muted)', marginBottom: '5px' }}>
              Inference Model
            </label>
            <select
              value={simModel}
              onChange={(e) => setSimModel(e.target.value as 'baseline' | 'lightgbm' | 'catboost')}
              className="dash-select"
              style={{ padding: '9px 11px' }}
            >
              <option value="baseline">No-Change Random Walk (Promoted)</option>
              <option value="lightgbm">LightGBM 21-Day (Experimental)</option>
              <option value="catboost">CatBoost 21-Day (Experimental)</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={simLoading}
            className="ledger-btn-accent"
            style={{ height: '39px', justifyContent: 'center', fontWeight: '700' }}
          >
            {simLoading ? 'Running…' : 'Run Forecast'}
          </button>
        </form>

        {simError && (
          <div style={{ marginTop: '12px', padding: '10px 12px', borderRadius: '8px', background: 'var(--loss-bg)', color: 'var(--loss)', fontSize: '12px', fontFamily: 'var(--mono)' }}>
            {simError}
          </div>
        )}

        {simResult && (
          <div style={{
            marginTop: '18px',
            padding: '20px 22px',
            background: 'linear-gradient(135deg, #ffffff 0%, var(--paper) 100%)',
            borderRadius: '12px',
            border: '2px solid var(--accent-border)',
            boxShadow: '0 4px 14px rgba(59, 111, 212, 0.08)',
          }}>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '18px', alignItems: 'center', marginBottom: '12px' }}>
              <div>
                <div className="ledger-label" style={{ fontSize: '11px', fontWeight: '700' }}>Simulated Predicted Price</div>
                <div style={{ fontFamily: 'var(--serif)', fontSize: '36px', lineHeight: '1.05', color: 'var(--ink)', marginTop: '4px', fontVariantNumeric: 'tabular-nums' }}>
                  ₹{simResult.predicted_price.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </div>
              </div>
              <div>
                <div className="ledger-label" style={{ fontSize: '11px', fontWeight: '700' }}>Scenario return</div>
                <div style={{ fontFamily: 'var(--serif)', fontSize: '34px', lineHeight: '1.05', color: simResult.predicted_return >= 0 ? 'var(--gain)' : 'var(--loss)', marginTop: '4px', fontVariantNumeric: 'tabular-nums' }}>
                  {simResult.predicted_return >= 0 ? '+' : ''}{(simResult.predicted_return * 100).toFixed(2)}%
                </div>
              </div>
              <div>
                <div className="ledger-label">Target National Stock Exchange Date</div>
                <div style={{ fontFamily: 'var(--mono)', fontSize: '16px', fontWeight: '700', color: 'var(--ink)', marginTop: '6px' }}>
                  {simResult.target_trading_date ?? 'Unavailable'}
                </div>
              </div>
              <div>
                <div className="ledger-label">Model & Gate</div>
                <div style={{ fontFamily: 'var(--mono)', fontSize: '12px', fontWeight: '700', color: 'var(--accent)', marginTop: '6px' }}>
                  {simResult.model_name}
                </div>
                <div style={{ fontFamily: 'var(--mono)', fontSize: '11px', color: 'var(--hold)' }}>
                  {simResult.model_status}
                </div>
              </div>
            </div>

            {simResult.price_prediction_interval_80 && (
              <div style={{ fontSize: '13px', fontFamily: 'var(--mono)', color: '#334155', marginBottom: '8px' }}>
                80% Split-Conformal Price Band {simResult.risk_origin_date && `as of ${simResult.risk_origin_date}`}: <strong>₹{simResult.price_prediction_interval_80[0].toLocaleString('en-IN')} – ₹{simResult.price_prediction_interval_80[1].toLocaleString('en-IN')}</strong>
                {simResult.price_prediction_interval_90 && (
                  <span> · 90% Band: <strong>₹{simResult.price_prediction_interval_90[0].toLocaleString('en-IN')} – ₹{simResult.price_prediction_interval_90[1].toLocaleString('en-IN')}</strong></span>
                )}
              </div>
            )}

            {simResult.warnings.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', marginTop: '8px', paddingTop: '8px', borderTop: '1px dashed #cbd5e1' }}>
                {simResult.warnings.map((w, idx) => (
                  <div key={idx} style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: '#92400e' }}>
                    <AlertCircle size={12} style={{ flexShrink: 0 }} />
                    <span>{typeof w === "string" ? w : w.code}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

    </div>
  );
};
