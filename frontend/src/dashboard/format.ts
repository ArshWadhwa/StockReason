const integer = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 })
const decimal = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2, minimumFractionDigits: 2 })
const date = new Intl.DateTimeFormat('en-GB', {
  day: '2-digit',
  month: 'short',
  year: 'numeric',
  timeZone: 'UTC',
})
const rupee = new Intl.NumberFormat('en-IN', {
  style: 'currency',
  currency: 'INR',
  minimumFractionDigits: 0,
  maximumFractionDigits: 2,
})
const shareRupee = new Intl.NumberFormat('en-IN', {
  style: 'currency',
  currency: 'INR',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
})
export const dash = '—'
export const valid = (n: number | null | undefined): n is number =>
  typeof n === 'number' && Number.isFinite(n)
export const count = (n: number | null | undefined) => (valid(n) ? (n < 0 ? '−' : '') + integer.format(Math.abs(n)) : dash)
export const whole = (n: number | null | undefined) =>
  valid(n) ? (n < 0 ? '−' : '') + integer.format(Math.round(Math.abs(n))) : dash
export const fixed = (n: number | null | undefined, digits = 2) =>
  valid(n) ? (n < 0 ? '−' : '') + Math.abs(n).toFixed(digits) : dash
export const inr = (n: number | null | undefined) =>
  valid(n) ? (n < 0 ? '−' : '') + rupee.format(Math.abs(n)) : dash
export const priceInr = (n: number | null | undefined) =>
  valid(n) ? (n < 0 ? '−' : '') + shareRupee.format(Math.abs(n)) : dash
export const close = (n: number | null | undefined) => priceInr(n)
export const indexPoints = (n: number | null | undefined, isSigned = false) =>
  valid(n) ? (n < 0 ? '−' : isSigned && n > 0 ? '+' : '') + integer.format(Math.round(Math.abs(n))) : dash
export const rank = (n: number | null | undefined) =>
  valid(n) && n > 0 ? '#' + integer.format(Math.round(n)) : dash
export const volumeMultiple = (n: number | null | undefined, digits = 1) =>
  valid(n) ? fixed(n, digits) + '×' : dash
export const wholeInr = (n: number | null | undefined) =>
  valid(n) ? (n < 0 ? '−' : '') + '₹' + integer.format(Math.round(Math.abs(n))) : dash
export const pct = (n: number | null | undefined, multiplier = 100) =>
  valid(n) ? (n < 0 ? '−' : '') + decimal.format(Math.abs(n) * multiplier) + '%' : dash
export const signed = (n: number | null | undefined, suffix = '%', factor = 100) =>
  valid(n) ? (n > 0 ? '+' : n < 0 ? '−' : '') + decimal.format(Math.abs(n) * factor) + suffix : dash
export function day(value: string | null | undefined) {
  if (!value) return dash
  if (/^\d{4}$/.test(value)) return value
  const parsed = new Date(value.length === 10 ? value + 'T00:00:00Z' : value)
  return Number.isFinite(parsed.valueOf()) ? date.format(parsed) : dash
}
const indiaDateTime = new Intl.DateTimeFormat('en-IN', {
  day: '2-digit',
  month: 'short',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  timeZone: 'Asia/Kolkata',
  timeZoneName: 'short',
})
export function indiaTime(value: string | null | undefined) {
  const parsed = value ? new Date(value) : null
  return parsed && Number.isFinite(parsed.valueOf()) ? indiaDateTime.format(parsed) : 'Unavailable'
}
export const cohortName = (cohort: 'full' | 'liquid') => (cohort === 'full' ? 'All scored' : 'Liquid 400')
export const rankPercentile = (rank: number, n: number) =>
  rank > 0 && rank <= n ? (100 * (n - rank + 1)) / n : null
export const rankQuintile = (rank: number, n: number) =>
  rank > 0 && rank <= n ? 5 - Math.floor((5 * (rank - 1)) / n) : null

export function compactInr(value: number) {
  const abs = Math.abs(value)
  if (abs >= 1e7) return inr(value / 1e7) + ' Cr'
  if (abs >= 1e5) return inr(value / 1e5) + ' L'
  return inr(value)
}

export const money = (v?: number | null) => (valid(v) ? priceInr(v) : null)
export const change = (v?: number | null) =>
  valid(v) ? (v < 0 ? '−' : v > 0 ? '+' : '') + (Math.abs(v) * 100).toFixed(1) + '%' : null
export const share = (v?: number | null) => (valid(v) ? fixed(v, 1) + '%' : null)
export const chance = (v?: number | null) =>
  valid(v)
    ? v <= 0
      ? '0%'
      : v >= 0.99
        ? '>99%'
        : v < 0.01
          ? '<1%'
          : Math.round(v * 100) + '%'
    : null
export const traded = (v?: number | null) =>
  valid(v)
    ? v >= 1e7
      ? '₹' + decimal.format(v / 1e7) + ' Cr'
      : v >= 1e5
        ? '₹' + count(v / 1e5) + ' lakh'
        : money(v)
    : null
export function dateText(v?: string | null, short = false) {
  if (!v || !Number.isFinite(Date.parse(v))) return null
  return new Date(v)
    .toLocaleDateString('en-GB', {
      timeZone: 'Asia/Kolkata',
      weekday: 'short',
      day: 'numeric',
      month: 'short',
      year: short ? undefined : 'numeric',
    })
    .replace('Sept', 'Sep')
}

export const probability = (v?: number | null) => (valid(v) ? (v * 100).toFixed(2) + '%' : null)
export const dailyMove = (v?: number | null) => (valid(v) ? '±' + (v * 100).toFixed(2) + '%/day' : null)
export const scale = (v: number) => Math.round(1 + 0.99 * v)
export function ordinal(n: number) {
  const v = Math.abs(Math.round(n))
  const mod100 = v % 100
  const suffix =
    mod100 >= 11 && mod100 <= 13
      ? 'th'
      : v % 10 === 1
        ? 'st'
        : v % 10 === 2
          ? 'nd'
          : v % 10 === 3
            ? 'rd'
            : 'th'
  return `${integer.format(v)}${suffix}`
}
const nameAcronyms = new Set(
  'ICICI HDFC IDFC SBI GAIL TCS NMDC OIL SRF IDBI NSE BSE ITC NTPC ONGC IOC BPCL HPCL HUDCO JSW IIFL JIO PVR INOX MRF LIC ABB IRCTC NBCC SJVN NHPC BHEL SAIL HAL BEL LT LTI L&T FII DII PNB BOB BOI PFC REC BEML BDL CONCOR RVNL IRFC KIOCL MOIL NALCO HCL HBL PI PB TVS BLW LNG SEZ'.split(
    ' ',
  ),
)
const MONOGRAM_TINTS: [string, string][] = [
  ['rgba(91, 124, 255, 0.14)', '#4361ee'],
  ['rgba(16, 185, 129, 0.14)', '#059669'],
  ['rgba(245, 158, 11, 0.15)', '#b45309'],
  ['rgba(139, 92, 246, 0.14)', '#7c3aed'],
  ['rgba(236, 72, 153, 0.13)', '#db2777'],
  ['rgba(14, 165, 233, 0.14)', '#0284c7'],
]

export function tickerStyle(symbol: string) {
  let h = 0
  for (let i = 0; i < symbol.length; i++) h = (h * 31 + symbol.charCodeAt(i)) >>> 0
  const [background, color] = MONOGRAM_TINTS[h % MONOGRAM_TINTS.length]
  return { background, color }
}

export const cleanName = (name: string) =>
  name
    .replace(/life insura(?:nce)? corp\.? of india/i, 'Life Insurance Corp. of India')
    .replace(/divi'?s lab[a-z]*/i, "Divi's Laboratories")
    .replace(/\btata consultancy serv(?:ices)? (?:lt|ltd)\.?$/i, 'Tata Consultancy Services Ltd.')
    .replace(/\bLT?\.?$/i, 'Ltd.')
    .replace(/\b(?:LTD|LIMITED)\.?/gi, 'Ltd.')
    .replace(/\bCO\.?(?=$|\s+Ltd\.)/gi, 'Co.')
    .replace(/\bCORP\.?/gi, 'Corp.')
    .replace(/[A-Za-z][A-Za-z0-9&]*/g, (word, offset, str) => {
      const upper = word.toUpperCase()
      if (offset > 0 && /['’]/.test(str[offset - 1]) && upper === 'S') return 's'
      if (offset > 0 && ['OF', 'AND', 'FOR', 'IN', 'THE'].includes(upper)) return upper.toLowerCase()
      if (nameAcronyms.has(upper)) return upper
      if (upper === 'SERV') return 'Services'
      if (word !== upper) return word
      return word[0] + word.slice(1).toLowerCase()
    })
    .replace(/\bDivi S\b/g, "Divi's")
    .replace(/\bSpecl\b/g, 'Speciality')
    .replace(/\bDef\b/g, 'Defence')
    .replace(/\bSpce\b/g, 'Space')
    .replace(/\bFrgs\b/g, 'Forgings')
    .replace(/\bEng\b/g, 'Engineering')

export const tone = (v?: number | null) => (!v ? '' : v > 0 ? 'gain' : 'loss')
export const total = (n?: number | null) => (valid(n) ? (n < 0 ? '−' : '') + '₹' + count(Math.abs(n)) : '—')
