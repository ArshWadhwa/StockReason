import { lazy, StrictMode, Suspense } from 'react'
import { createRoot } from 'react-dom/client'

const App = location.pathname.startsWith('/archive') ?
  lazy(() => import('./archive/LegacyArchive')) : lazy(() => import('./dashboard/Dashboard'))

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Suspense fallback={<main role="status">Loading StockReason…</main>}><App /></Suspense>
  </StrictMode>,
)
