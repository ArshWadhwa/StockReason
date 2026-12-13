import { createContext, useContext } from 'react'
export const Mode = createContext({ active: false, toggle: () => {} })
export const useDevMode = () => useContext(Mode)
const session = new Map<string, string>()
export function saved(key: string) {
  try {
    return localStorage.getItem(key)
  } catch {
    return session.get(key) ?? null
  }
}
export function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    session.set(key, value)
  }
}
