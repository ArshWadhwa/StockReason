/** Offline browser smoke using the installed Chromium executable and its devtools protocol. */
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {setTimeout as sleep} from 'node:timers/promises'

const app = new URL(process.env.STOCKREASON_APP || 'http://localhost:5173')
assert.ok(['localhost','127.0.0.1','[::1]'].includes(app.hostname), 'The smoke test only accepts loopback URLs')
const browser = process.env.STOCKREASON_CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const shots = process.env.STOCKREASON_SCREENSHOTS
const base = await mkdtemp(join(tmpdir(),'stockreason-browser-'))
const chrome = spawn(browser,[
  '--headless=new','--disable-background-networking','--disable-component-update','--disable-sync','--disable-default-apps',
  '--disable-extensions','--disable-features=MediaRouter,OptimizationHints,AutofillServerCommunication',
  '--no-first-run','--no-default-browser-check','--disable-gpu','--remote-debugging-port=0',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1',
  '--user-data-dir='+base,'about:blank',
],{stdio:'ignore'})
const wait = async (get, label) => {
  for (let n=0;n<140;n++) {
    try { const v=await get(); if(v)return v } catch {}
    await sleep(100)
  }
  throw new Error('Timed out: '+label)
}
let socket
try {
  const config = await wait(()=>readFile(join(base,'DevToolsActivePort'),'utf8'),'Chrome debugging port')
  const port = config.split('\n')[0]
  const [tab] = await fetch('http://127.0.0.1:'+port+'/json/list').then(r=>r.json())
  socket = new WebSocket(tab.webSocketDebuggerUrl)
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true})})
  const waiting=new Map(), errors=[], network=[]
  let next=0
  function call(method,params={}) {
    return new Promise((resolve,reject)=>{
      const id=++next
      waiting.set(id,{resolve,reject})
      socket.send(JSON.stringify({id,method,params}))
    })
  }
  socket.addEventListener('message',event=>{
    const msg=JSON.parse(event.data)
    if (msg.id) {
      const entry=waiting.get(msg.id)
      if (entry) {waiting.delete(msg.id);if(msg.error)entry.reject(new Error(msg.error.message));else entry.resolve(msg.result)}
    }
    if (msg.method==='Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text)
    if (msg.method==='Runtime.consoleAPICalled' && msg.params.type==='error') {
      errors.push(msg.params.args.map(a=>a.value ?? a.description).join(' '))
    }
    if(msg.method==='Fetch.requestPaused') {
      const p=msg.params
      if(p.request.url.startsWith(app.origin+'/api/v2/'))network.push(p.request.url.slice(app.origin.length))
      const external=!p.request.url.startsWith(app.origin+'/') && !/^(?:data|blob):/.test(p.request.url)
      void call(external?'Fetch.failRequest':'Fetch.continueRequest',{
        requestId:p.requestId,...(external?{errorReason:'BlockedByClient'}:{})
      })
    }
  })
  await call('Runtime.enable')
  await call('Page.enable')
  await call('Page.addScriptToEvaluateOnNewDocument',{source:`{
    const original=window.setInterval, clear=window.clearInterval
    window.__smokeIntervals=new Map()
    window.setInterval=(callback,delay,...args)=>{const id=original(callback,delay,...args);window.__smokeIntervals.set(id,{callback,delay});return id}
    window.clearInterval=id=>{window.__smokeIntervals.delete(id);clear(id)}
  }`})
  await call('Fetch.enable',{patterns:[{urlPattern:'*'}]})
  const evalJs=async expression=>{
    const result=await call('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true})
    if(result.exceptionDetails)throw new Error(result.exceptionDetails.exception?.description ?? 'Browser script failed')
    return result.result.value
  }
  const resize=async (w,h,mobile=false)=>{
    await call('Emulation.setDeviceMetricsOverride',{width:w,height:h,deviceScaleFactor:1,mobile})
  }
  const go=async (path,heading,marker)=>{
    await call('Page.navigate',{url:new URL(path,app).href})
    await wait(()=>evalJs(`document.querySelector('h1')?.textContent===${JSON.stringify(heading)} && document.body.innerText.includes(${JSON.stringify(marker)})`),heading)
    assert.equal(await evalJs('document.querySelectorAll(".sr-error").length'),0)
  }
  const screenshot=async name=>{
    if(!shots)return
    await mkdir(shots,{recursive:true})
    const {data}=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})
    await writeFile(join(shots,name+'.png'),Buffer.from(data,'base64'))
  }
  const clickLabel=async label=>{
    const found=await evalJs(`[...document.querySelectorAll('button')].find(b=>b.textContent.trim().startsWith(${JSON.stringify(label)}))?.outerHTML`)
    assert.ok(found,label)
    await evalJs(`[...document.querySelectorAll('button')].find(b=>b.textContent.trim().startsWith(${JSON.stringify(label)})).click()`)
  }
  const pages=[
    ['home','/','Know the risk before you pick the stock.','Stock shortlists'],
    ['stocks-summary','/stocks?universe=liquid&view=Summary','Stocks','396 listings'],
    ['stocks-risk','/stocks?universe=liquid&view=Risk','Stocks','Recent daily move (20d)'],
    ['stock-tcs','/stocks/TCS?universe=full',null,'Compared with other stocks'],
    ['stock-interarch','/stocks/INTERARCH?universe=full',null,'Split boundary'],
    ['track','/track-record','How have the estimates done?','Return ranking evidence'],
    ['how','/how-it-works','How it works','Glossary'],
    ...['Data health','Snapshot and lineage','Forward ledger'].map((tab,i)=>['dev-'+i,'/developer?dev=1','Developer','Active production feeds',tab]),
  ]
  async function ready(path,heading,marker) {
    await call('Page.navigate',{url:new URL(path,app).href})
    await wait(()=>evalJs(`document.querySelector('h1') && (${heading ? `document.querySelector('h1').textContent===${JSON.stringify(heading)}` : 'true'}) && document.body.innerText.includes(${JSON.stringify(marker)}) && !document.querySelector('main [role="status"].loading')`),path+' '+marker)
    assert.equal(await evalJs("document.querySelectorAll('main [role=alert]').length"),0,path)
  }
  for (const theme of ['light','dark']) {
    for (const width of [1440,360]) {
      await resize(width,980,width===360)
      await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme},{name:'prefers-reduced-motion',value:'reduce'}]})
      for(const [key,path,heading,marker,tab] of pages){
        await ready(path,heading,marker)
        if(tab&&tab!=='Data health'){
          await clickLabel(tab)
          await wait(()=>evalJs(`document.body.innerText.includes(${JSON.stringify(tab==='Forward ledger'?'Snapshot hash verification':'Manifest SHA-256')})`),tab)
        }
        const overflow=await evalJs('document.documentElement.scrollWidth-innerWidth')
        assert.ok(overflow<=1,key+' '+theme+' '+width+' overflow '+overflow)
        if(key==='stock-interarch'){
          await wait(()=>evalJs('!!document.querySelector(".rankTrace")'), 'verified pre-split rank trace')
          const check=await evalJs('({warning:[...document.querySelectorAll(".riskDossier article")].slice(0,3).every(x=>x.textContent.includes("Under review")), ranks:!!document.querySelector(".rankTrace"), count:document.querySelectorAll(".historicalChart svg:last-of-type circle").length, liquid:[...document.querySelectorAll("main button")].some(b=>b.disabled&&b.title.includes("Not in Top 400"))})')
          assert.ok(check.warning&&check.ranks&&check.count>0&&check.liquid,JSON.stringify(check))
        }
        await screenshot(key+'-'+theme+'-'+width)
      }
      console.log(theme,width,'10 views')
    }
  }
  await resize(1440,980)
  for(const cohort of ['liquid','full']){
    await ready('/?dev=0&universe='+cohort,'Know the risk before you pick the stock.','Stock shortlists')
    const links=await evalJs(`[...document.querySelectorAll('a[data-expected]')].map(a=>({to:a.getAttribute('href'),n:+a.dataset.expected}))`)
    await clickLabel('Delivery breakout watch')
    links.push(...await evalJs(`[...document.querySelectorAll('a[data-expected]')].filter(a=>a.textContent.includes('See all matching')).map(a=>({to:a.getAttribute('href'),n:+a.dataset.expected}))`))
    for(const link of links){
      await ready(link.to,'Stocks',link.n?'Showing':'No stocks match')
      if(!link.n)continue
      const result=await evalJs(`(async()=>{
        const expected=Number(document.querySelector('.pager')?.dataset.rowCount)
        let blob
        const old=URL.createObjectURL, click=HTMLAnchorElement.prototype.click
        URL.createObjectURL=value=>{blob=value;return 'blob:local-csv'}
        HTMLAnchorElement.prototype.click=function(){}
        try { [...document.querySelectorAll('button')].find(b=>/CSV/.test(b.textContent)).click() }
        finally { URL.createObjectURL=old; HTMLAnchorElement.prototype.click=click }
        return {expected,rows:(await blob.text()).split(String.fromCharCode(13,10)).length-1}
      })()`)
      assert.deepEqual(result,{expected:link.n,rows:link.n},link.to)
    }
    console.log(cohort,links.length,'Home links and CSV parity')
  }
  await ready('/how-it-works?dev=0','How it works','Glossary')
  const cursor=network.length
  await evalJs('dispatchEvent(new KeyboardEvent("keydown",{key:"k",ctrlKey:true,bubbles:true,cancelable:true}))')
  await wait(()=>evalJs('Boolean(document.querySelector("dialog[open] input"))'),'keyboard search')
  await evalJs('document.querySelector("dialog input").focus()')
  await call('Input.insertText',{text:'TCS'})
  await wait(()=>evalJs('document.querySelector("#results")?.textContent.includes("TCS")'),'ticker result')
  const search=network.slice(cursor)
  assert.ok(search.includes('/api/v2/search-index'))
  assert.ok(!search.some(p=>p.includes('/rankings')||p.includes('/risk-screener')),JSON.stringify(search))
  await ready('/stocks?universe=liquid','Stocks','396 listings')
  const poll=network.length
  await evalJs('window.dispatchEvent(new Event("focus"))')
  await sleep(1200)
  const requests=network.slice(poll)
  assert.deepEqual([...new Set(requests)].sort(),['/api/v2/meta','/api/v2/risk-forward'])
  const tick=network.length
  const timer=await evalJs(`[...window.__smokeIntervals.values()].filter(x=>x.delay===60000).map(x=>{x.callback();return x.delay})`)
  assert.deepEqual(timer,[60000])
  await sleep(1200)
  assert.deepEqual([...new Set(network.slice(tick))].sort(),['/api/v2/meta','/api/v2/risk-forward'])
  assert.deepEqual(errors,[])
  console.log('Passed search-only API, focus polling, snapshot views, split history, responsive widths and CSV checks.')

} finally {
  socket?.close()
  chrome.kill('SIGTERM')
  await new Promise(resolve=>{if(chrome.exitCode!==null)resolve();else chrome.once('exit',resolve)})
  await rm(base,{recursive:true,force:true})
}
