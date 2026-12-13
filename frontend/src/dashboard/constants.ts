export const bands = { calm: 25, turbulent: 75, lowerHalf: 50, low: 0.3, high: 0.6, top: 5 }
export const exampleAmount = 10000,
  pageSize = 30
export const devKey = 'stockreason.devMode'
export const devSetting = (search: string, saved: string | null) =>
  (({ 0: false, 1: true })[new URLSearchParams(search).get('dev') ?? ''] ?? saved === 'true') as boolean
