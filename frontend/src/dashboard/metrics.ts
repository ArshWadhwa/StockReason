import { dateText, share, valid } from './format'
import { missing } from './copy'
export const span = (a: string, b: string) => dateText(a) + ' – ' + dateText(b)
export const rate = (v?: number | null) => (valid(v) ? (share(v * 100) ?? missing) : missing)
