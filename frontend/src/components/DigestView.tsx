import type { DailyDigestData } from '../types';

interface DigestViewProps {
  digest: DailyDigestData | null;
  loading: boolean;
}

export function DigestView({ digest, loading }: DigestViewProps) {
  return (
    <section className="ledger-panel">
      <h2>Research digest</h2>
      {loading ? <p role="status">Loading digest…</p> : digest ? (
        <>
          {digest.digest_date && <p>Data as of {digest.digest_date}</p>}
          <p>{digest.market_summary}</p>
        </>
      ) : <p>Digest unavailable.</p>}
    </section>
  );
}
