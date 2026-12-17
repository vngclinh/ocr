// Optional UI integration test using an existing Chromium and Node >=22.
import {spawn} from 'node:child_process';
import {writeFile, mkdir} from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';

const chrome = process.argv[2];
if (!chrome) throw new Error('Pass the full path to an installed Chromium/Chrome executable');
const port = 8137;
const python = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
const server = spawn(python, ['viewer.py', '--data', 'demo/DPI_300', '--results', 'results', '--port', String(port)], {windowsHide: true, stdio: 'pipe'});
let browser, socket;
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(fn, description) {
  for (let i = 0; i < 150; i++) { if (await fn()) return; await pause(100); }
  throw new Error('Timed out: ' + description);
}
try {
  await until(async () => { try {return (await fetch(`http://127.0.0.1:${port}/api/datasets`)).ok;} catch {return false;} }, 'viewer startup');
  browser = spawn(chrome, ['--headless', '--disable-gpu', '--no-first-run', '--no-default-browser-check', '--remote-debugging-port=0',
    '--user-data-dir=' + path.resolve('.ocr_cache/chromium-smoke'), 'about:blank'], {windowsHide: true, stdio: ['ignore', 'ignore', 'pipe']});
  const websocketUrl = await new Promise((resolve, reject) => {
    let output = '';
    const timer = setTimeout(() => reject(new Error('Chromium startup timeout: ' + output.slice(-500))), 15000);
    browser.stderr.on('data', data => { output += String(data); const match = output.match(/DevTools listening on (ws:\/\/\S+)/); if (match) { clearTimeout(timer); resolve(match[1]); } });
    browser.on('error', reject);
  });
  socket = new WebSocket(websocketUrl);
  await new Promise((resolve, reject) => {socket.addEventListener('open', resolve); socket.addEventListener('error', reject);});
  let sequence = 0;
  const pending = new Map(), errors = [];
  socket.addEventListener('message', event => {
    const payload = JSON.parse(String(event.data));
    if (payload.method === 'Runtime.exceptionThrown') errors.push(payload.params.exceptionDetails);
    if (pending.has(payload.id)) { const {resolve, reject} = pending.get(payload.id); pending.delete(payload.id); payload.error ? reject(payload.error) : resolve(payload.result); }
  });
  function command(method, params = {}, sessionId) {
    return new Promise((resolve, reject) => {const id = ++sequence; pending.set(id, {resolve, reject}); socket.send(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}));});
  }
  const {targetId} = await command('Target.createTarget', {url: 'about:blank'});
  const {sessionId} = await command('Target.attachToTarget', {targetId, flatten: true});
  const cdp = (method, params) => command(method, params, sessionId);
  await cdp('Runtime.enable'); await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false});
  await cdp('Page.navigate', {url: `http://127.0.0.1:${port}`});
  async function evaluate(expression) {
    const result = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  }
  await until(() => evaluate('document.querySelectorAll(".gtWord").length > 0'), 'GT boxes');
  assert.equal(await evaluate('document.querySelectorAll(".page").length'), 3);
  assert.equal(await evaluate('document.getElementById("image").naturalWidth'), 1000);
  const count = await evaluate('document.querySelectorAll(".gtWord").length');
  await evaluate(`document.getElementById('wordSearch').value='DEMO'; document.getElementById('wordSearch').dispatchEvent(new Event('input'))`);
  const filtered = await evaluate('document.querySelectorAll(".gtWord").length');
  assert.ok(filtered > 0 && filtered < count);
  await evaluate(`document.querySelector('.gtWord').dispatchEvent(new MouseEvent('click'));`);
  assert.match(await evaluate('document.getElementById("info").textContent'), /DEMO/);
  await evaluate(`document.getElementById('wordSearch').value=''; document.getElementById('wordSearch').dispatchEvent(new Event('input'));
    document.getElementById('pageFilter').value='missing'; document.getElementById('pageFilter').dispatchEvent(new Event('input')); document.querySelector('.page').click()`);
  await until(() => evaluate('document.getElementById("notice").textContent.includes("Thiếu ảnh PNG")'), 'missing image notice');
  assert.equal(await evaluate('document.getElementById("image").hidden'), true);
  await evaluate(`document.getElementById('pageFilter').value='all'; document.getElementById('pageFilter').dispatchEvent(new Event('input')); document.querySelector('.page').click()`);
  await until(() => evaluate('document.getElementById("pageTitle").textContent.includes("demo_invoice_p")'), 'return to invoice');
  const ocrRuns = await evaluate(`Array.from(document.getElementById('run').options).filter(o => o.value==='demo_ocr').map(o=>o.value)`);
  if (ocrRuns.length) {
    await evaluate(`document.getElementById('run').value='demo_ocr'; document.getElementById('run').dispatchEvent(new Event('change'));`);
    await until(() => evaluate('document.querySelectorAll(".predLine").length > 0'), 'OCR lines');
    await evaluate(`document.getElementById('predWords').checked=true; document.getElementById('predWords').dispatchEvent(new Event('change'));`);
    assert.ok(await evaluate('document.querySelectorAll(".predWord").length > 0'));
  }
  assert.equal(errors.length, 0, JSON.stringify(errors));
  await mkdir('demo', {recursive: true});
  const screenshot = await cdp('Page.captureScreenshot', {format: 'png'});
  await writeFile('demo/viewer-smoke.png', Buffer.from(screenshot.data, 'base64'));
  console.log(JSON.stringify({gtBoxes: count, searchMatches: filtered, missingImage: 'passed', ocrLayers: !!ocrRuns.length, browserExceptions: errors.length, screenshot: 'demo/viewer-smoke.png'}));
} finally {
  if (socket) socket.close();
  if (browser) browser.kill();
  server.kill();
}
