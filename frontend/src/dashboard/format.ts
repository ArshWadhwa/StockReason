const integer = new Intl.NumberFormat('en-IN', {maximumFractionDigits: 0})
const decimal = new Intl.NumberFormat('en-IN', {maximumFractionDigits: 2, minimumFractionDigits: 2})
const date = new Intl.DateTimeFormat('en-GB', {day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC'})
const rupee = new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR',maximumFractionDigits:2})
export const dash = '—'
export const valid = (n: number | null | undefined): n is number => typeof n === 'number' && Number.isFinite(n)
export const count = (n: number | null | undefined) => valid(n) ? integer.format(n) : dash
export const fixed = (n: number | null | undefined, digits=2) => valid(n) ? n.toFixed(digits) : dash
export const inr = (n: number | null | undefined) => valid(n) ? rupee.format(n) : dash
export const pct = (n: number | null | undefined, multiplier=100) => valid(n) ? decimal.format(n*multiplier)+'%' : dash
export const signed = (n: number | null | undefined, suffix='%', factor=100) =>
  valid(n) ? (n>0 ? '+' : n<0 ? '−' : '')+decimal.format(Math.abs(n)*factor)+suffix : dash
export function day(value: string | null | undefined) {
  if (!value) return dash
  if (/^\d{4}$/.test(value)) return value
  const parsed=new Date(value.length===10 ? value+'T00:00:00Z' : value)
  return Number.isFinite(parsed.valueOf()) ? date.format(parsed) : dash
}
const indiaDateTime = new Intl.DateTimeFormat('en-IN', {
  day:'2-digit', month:'short', year:'numeric', hour:'2-digit', minute:'2-digit',
  timeZone:'Asia/Kolkata', timeZoneName:'short',
})
export function indiaTime(value: string | null | undefined) {
  const parsed = value ? new Date(value) : null
  return parsed && Number.isFinite(parsed.valueOf()) ? indiaDateTime.format(parsed) : 'Unavailable'
}
export const cohortName = (cohort: 'full'|'liquid') => cohort==='full' ? 'All scored' : 'Liquid 400'
export const rankPercentile = (rank: number, n: number) => rank>0 && rank<=n ? 100*(n-rank+1)/n : null
export const rankQuintile = (rank: number, n: number) => rank>0 && rank<=n ? 5-Math.floor(5*(rank-1)/n) : null

export function compactInr(value:number){
 const abs=Math.abs(value)
 if(abs>=1e7)return inr(value/1e7)+' Cr'
 if(abs>=1e5)return inr(value/1e5)+' L'
 return inr(value)
}
