import { createContext, useContext } from 'react'
import type { Cohort, Meta } from './types'

type AppContext = {
  cohort: Cohort
  meta: Meta | undefined
  asOf: string | undefined
  search: (text?: string) => void
  navigate: (path: string) => void
  notify: (text: string) => void
}
export const DashboardContext = createContext<AppContext | null>(null)
export function useDashboard() {
  const context = useContext(DashboardContext)
  if (!context) throw new Error('Research interface context is unavailable.')
  return context
}
export const stockPath = (symbol: string) => '/stocks/' + encodeURIComponent(symbol)
