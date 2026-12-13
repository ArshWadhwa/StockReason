import {useEffect, useState} from 'react'
import type {Envelope} from './types'

const cache = new Map<string,Promise<Envelope<unknown>>>()
function get<T>(path: string) {
  let request=cache.get(path)
  if (!request) {
    request=fetch('/api/v2'+path).then(async response => {
      const body=await response.json()
      if (!response.ok) throw new Error(body.reason ?? 'The saved research data is unavailable.')
      return body
    }).catch((error:unknown) => {
      cache.delete(path)
      throw error
    })
    cache.set(path,request)
  }
  return request as Promise<Envelope<T>>
}
type State<T> = {path: string; value?: Envelope<T>; error?: string}
export function useData<T>(path: string) {
  const [state,setState]=useState<State<T>>({path})
  const [revision,setRevision]=useState(0)
  useEffect(() => {
    let active=true
    get<T>(path).then(value => {
      if (active) setState({path,value})
    }).catch((error:unknown) => {
      if (active) setState({path,error:error instanceof Error ? error.message : 'The saved data is unavailable.'})
    })
    return () => {active=false}
  },[path,revision])
  useEffect(() => {
    if (!path.startsWith('/risk-screener?') && !path.startsWith('/risk-modules?') && path!=='/risk-forward') return
    const recheck = () => {
      cache.delete(path)
      setRevision(n => n + 1)
    }
    const timer = window.setInterval(recheck, 60000)
    window.addEventListener('focus', recheck)
    return () => {
      window.clearInterval(timer)
      window.removeEventListener('focus', recheck)
    }
  },[path])
  useEffect(() => {
    if (path !== '/meta') return
    let active = true
    const check = async () => {
      cache.delete(path)
      try {
        const value = await get<T>(path)
        if (!active) return
        if (state.value && (state.value.data as {manifest_hash: string}).manifest_hash !==
            (value.data as {manifest_hash: string}).manifest_hash) {
          location.reload()
        } else {
          setState({path, value})
        }
      } catch {
        if (active) setState(previous => ({...previous, error: 'Freshness unavailable'}))
      }
    }
    const timer = window.setInterval(check, 60000)
    window.addEventListener('focus', check)
    return () => {
      active = false
      window.clearInterval(timer)
      window.removeEventListener('focus', check)
    }
  }, [path, state.value])
  return {...(state.path===path ? state : {path}),retry:()=>{
    cache.delete(path)
    setState({path})
    setRevision(x=>x+1)
  }}
}
