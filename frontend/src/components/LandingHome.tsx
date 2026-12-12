import type { MarketOverviewData, SignalData } from '../types';
import { BrandMark } from './BrandMark';

interface LandingHomeProps {
  overview: MarketOverviewData | null;
  signals: SignalData[];
  onOpenDashboard: () => void;
}

export function LandingHome({ overview, signals, onOpenDashboard }: LandingHomeProps) {
  return (
    <main className="landing-wrapper">
      <section className="shell">
        <div className="ledger-panel">
          <BrandMark />
          <h1>StockReason</h1>
          <p>Historical Indian equity data and research benchmarks.</p>
          <button className="ledger-action" onClick={onOpenDashboard}>Open dashboard</button>
        </div>
        <section className="ledger-panel" aria-label="Market watchlist">
          <h2>Market watchlist</h2>
          {overview?.market_regime && <p>{overview.market_regime}</p>}
          {signals.length === 0 ? <p role="status">Market data unavailable.</p> : (
            <ul>
              {signals.map(stock => (
                <li key={stock.ticker}>
                  <strong>{stock.name}</strong> · {stock.ticker} · {
                    stock.current_price == null ? 'Price unavailable' :
                      `₹${stock.current_price.toLocaleString('en-IN')}`
                  } · {stock.price_origin_date} · Research only
                </li>
              ))}
            </ul>
          )}
        </section>
      </section>
    </main>
  );
}
