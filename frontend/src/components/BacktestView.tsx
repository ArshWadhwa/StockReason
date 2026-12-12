import type { BacktestData } from '../types';

interface BacktestViewProps {
  backtest: BacktestData | null;
  loading?: boolean;
}

export function BacktestView({ backtest, loading }: BacktestViewProps) {
  return (
    <section className="ledger-panel">
      <h2>Backtest</h2>
      {loading ? <p role="status">Loading backtest…</p> : (
        <p>Verified backtest results are unavailable{backtest ? ' for this release' : ''}.</p>
      )}
    </section>
  );
}
