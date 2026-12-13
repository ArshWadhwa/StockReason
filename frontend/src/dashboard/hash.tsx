import {useState} from 'react'
export function CopyHash({value}:{value?:string|null}){
 const [copied,setCopied]=useState(false)
 if(!value)return <span>—</span>
 return <button className="hashButton" title={value} aria-label="Copy SHA-256 digest" onClick={async()=>{
   try {await navigator.clipboard.writeText(value);setCopied(true)} catch {setCopied(false)}
 }}><code>{value.slice(0,12)}…</code> {copied?'Copied':'Copy'}</button>
}
