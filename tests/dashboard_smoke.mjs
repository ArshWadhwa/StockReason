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
  const waiting=new Map(), errors=[]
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
      const external=!p.request.url.startsWith(app.origin+'/') && !/^(?:data|blob):/.test(p.request.url)
      void call(external?'Fetch.failRequest':'Fetch.continueRequest',{
        requestId:p.requestId,...(external?{errorReason:'BlockedByClient'}:{})
      })
    }
  })
  await call('Runtime.enable')
  await call('Page.enable')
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
  const clickLabel=async label=>assert.equal(await evalJs(`[...document.querySelectorAll('button')].find(b=>b.textContent.trim()===${JSON.stringify(label)})?.click() ?? (document.body.innerText.includes(${JSON.stringify(label)}))`),true)
  await resize(1440,1000)
  await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:'light'},{name:'prefers-reduced-motion',value:'reduce'}]})
  await go('/','Daily ranking overview','Highest relative rank')
  await screenshot('01-overview')
  const ranking=await evalJs("fetch('/api/v2/rankings').then(r=>r.json())")
  const stock=ranking.data.rows.find(r=>r.liquid)
  const top=ranking.data.rows[0]
  assert.ok(top?.symbol && stock?.symbol)
  await go('/rankings','Rankings',top.symbol)
  assert.ok(await evalJs('document.querySelectorAll(".sr-virtual-table tbody tr[data-index]").length < 40'))
  await screenshot('02-rankings')
  await clickLabel('Liquid 400')
  await wait(()=>evalJs('document.querySelector(".sr-rank-summary")?.textContent.includes("400 stocks")'),'liquid cohort')
  await clickLabel('Q5')
  assert.ok(await evalJs('location.search.includes("quintiles=5") && location.search.includes("universe=liquid")'))
  await clickLabel('Symbol')
  assert.equal(await evalJs('document.querySelector("th[aria-sort=ascending]").textContent.trim().startsWith("Symbol")'),true)
  await evalJs('dispatchEvent(new KeyboardEvent("keydown",{key:"k",ctrlKey:true,bubbles:true,cancelable:true}))')
  await wait(()=>evalJs('Boolean(document.querySelector("dialog[open]"))'),'keyboard search')
  await evalJs('document.querySelector("dialog button").click()')
  await go('/stocks/'+encodeURIComponent(stock.symbol),stock.symbol,'Profile versus universe')
  await screenshot('03-stock')
  await clickLabel('3M')
  await wait(()=>evalJs('document.querySelector(".sr-series input")?.max < 120'),'chart range')
  const pilot=await evalJs("fetch('/api/v2/risk').then(r=>r.json())")
  const pilotSymbol=pilot.data.intervals.find(i=>ranking.data.rows.find(j=>j.symbol===i.symbol&&j.liquid))?.symbol
  assert.ok(pilotSymbol)
  await go('/stocks/'+encodeURIComponent(pilotSymbol),pilotSymbol,'Stock research archive')
  await clickLabel('News & sentiment')
  await wait(()=>evalJs('document.body.innerText.includes("Pilot news ends")'),'pilot news attribution')
  await go('/evidence','Ranking evidence','Basket win rates')
  await screenshot('04-evidence')
  await clickLabel('Deciles')
  await wait(()=>evalJs('document.body.innerText.includes("D10 the highest")'),'decile chart')
  await evalJs("[...document.querySelectorAll('h2')].find(n=>n.textContent==='Basket win rates').scrollIntoView()")
  await screenshot('08-evidence-baskets')
  await go('/risk','Risk profile','Pilot 21-session intervals')
  await screenshot('05-risk')
  await go('/methodology','Methodology & limits','Dataset trials')
  await screenshot('06-methodology')
  await resize(360,800,true)
  await go('/','Daily ranking overview','Current rank distribution')
  assert.ok(await evalJs('document.documentElement.scrollWidth <= innerWidth + 1'))
  assert.ok(await evalJs('document.querySelector(".sr-mobile-brand").getBoundingClientRect().right < document.querySelector(".sr-search-toggle").getBoundingClientRect().left'))
  await evalJs(`document.querySelector('[aria-label="Switch color theme"]').click()`)
  await wait(()=>evalJs('document.querySelector(".sr-shell").dataset.theme==="dark"'),'dark theme')
  await screenshot('07-overview-mobile-dark')
  assert.deepEqual(errors,[])
  console.log('Browser checked six routes, saved-data charts, liquid persistence, filters, sorting, virtual rows, keyboard search, pilot news, mobile width and dark theme; no console errors.')
} finally {
  socket?.close()
  chrome.kill('SIGTERM')
  await new Promise(resolve=>{if(chrome.exitCode!==null)resolve();else chrome.once('exit',resolve)})
  await rm(base,{recursive:true,force:true})
}
