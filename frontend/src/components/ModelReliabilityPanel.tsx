import React, { useEffect, useState } from 'react';
import type { ModelReport } from '../types';
import { api } from '../api';

interface ModelReliabilityPanelProps {
  onOpenBenchmarks?: () => void;
}

export const ModelReliabilityPanel: React.FC<ModelReliabilityPanelProps> = ({ onOpenBenchmarks }) => {
  const [report, setReport] = useState<ModelReport | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadReport() {
      try {
        setLoading(true);
        const data = await api.getModelReport();
        setReport(data);
      } catch (err: any) {
        console.error('Failed to load model reliability report:', err);
        setError('Could not fetch model reliability report');
      } finally {
        setLoading(false);
      }
    }
    loadReport();
  }, []);

  if (loading) {
    return <div className="ledger-panel skeleton" style={{ height: '240px' }} />;
  }

  if (error || !report) {
    return null;
  }

  return (
    <section className="ledger-panel">
      <h2>{report.model_name}</h2>
      <p>{report.verdict}</p>
      <p>Calibration and executable backtest statistics are unavailable.</p>
      {onOpenBenchmarks && <button type="button" onClick={onOpenBenchmarks}>Open benchmarks</button>}
    </section>
  );
};
