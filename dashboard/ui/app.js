/* AgentWeather interface. Receives one JSON payload from Streamlit (src/agentweather/dashboard_data.py) and draws it. */
'use strict';
const root = document.getElementById('root'), view = document.getElementById('view'), bg = root.querySelector('.bg');
// Streamlit marks its iframes scrolling="no", so the page itself cannot scroll: this inner element does.
const scroller = document.getElementById('scroll');
const $ = (s, r = root) => r.querySelector(s), $$ = (s, r = root) => [...r.querySelectorAll(s)];
// Every value from the data goes through esc() before it becomes markup.
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* private window */ } } };
const send = (type, data) => window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, '*');

let D = null, S = { v: 0, m: 0, on: false, tip: -1, eda: 'aqi', acc: 'aqi', score: 'rmse', shap: 0, rep: 0 };
let t = 0, tt = 0, cur = null, val = null, px = 0, py = 0, qx = 0, qy = 0, raf = 0, last = 0, force = 1, series = [], scene = '';
const CARDS = [
  { name: 'Air quality', key: 'aqi', unit: '' }, { name: 'Temperature', key: 't', unit: '°' }, { name: 'Rain chance', key: 'rp', unit: '%' },
  { name: 'Humidity', key: 'hu', unit: '%' }, { name: 'UV index', key: 'uv', unit: '' }, { name: 'Wind', key: 'ws', unit: '' }];
const SVG = ["<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M14 52A46 46 0 0 1 106 52\" fill=\"none\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path data-arc=\"0\" d=\"M14 52A46 46 0 0 1 106 52\" pathLength=\"100\" fill=\"none\" stroke=\"#ffb84d\" stroke-width=\"8\" stroke-linecap=\"round\" stroke-dasharray=\"0 200\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M8 32H112\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path d=\"M8 32H112\" stroke=\"url(#tg)\" stroke-width=\"8\" stroke-linecap=\"round\" opacity=\".9\"></path><defs><linearGradient id=\"tg\" gradientUnits=\"userSpaceOnUse\" x1=\"8\" y1=\"0\" x2=\"112\" y2=\"0\"><stop offset=\"0\" stop-color=\"#7cc4ff\"></stop><stop offset=\"1\" stop-color=\"#ffb84d\"></stop></linearGradient></defs><circle data-tdot=\"1\" cx=\"8\" cy=\"32\" r=\"8\" fill=\"#fff\"></circle></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path data-drop=\"0\" d=\"M16 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"1\" d=\"M38 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"2\" d=\"M60 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"3\" d=\"M82 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"4\" d=\"M104 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><clipPath id=\"hc\"><rect x=\"4\" y=\"6\" width=\"112\" height=\"46\" rx=\"14\"></rect></clipPath><g clip-path=\"url(#hc)\"><rect x=\"4\" y=\"6\" width=\"112\" height=\"46\" fill=\"rgba(255,255,255,.14)\"></rect><path data-water=\"1\" d=\"M-60 6q15-7 30 0t30 0 30 0 30 0 30 0 30 0 30 0V80H-60Z\" fill=\"#7cc4ff\" opacity=\".85\"></path></g></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M14 52A46 46 0 0 1 106 52\" fill=\"none\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path data-arc=\"4\" d=\"M14 52A46 46 0 0 1 106 52\" pathLength=\"100\" fill=\"none\" stroke=\"#ffb84d\" stroke-width=\"8\" stroke-linecap=\"round\" stroke-dasharray=\"0 200\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><circle cx=\"60\" cy=\"29\" r=\"25\" fill=\"none\" stroke=\"rgba(255,255,255,.3)\" stroke-width=\"1.500\" stroke-dasharray=\"2 4\"></circle><path data-arrow=\"1\" d=\"M60 10 68 44 60 38 52 44Z\" fill=\"#fff\"></path></svg>"];

/* ---------- small helpers ---------- */
const chip = (x, c = '') => `<span class="chip ${c}">${esc(x)}</span>`;
const panel = (h, body, more = '') => `<section class="panel"><div class="row" style="margin-bottom:12px"><h2>${h}</h2>${more}</div>${body}</section>`;
const title = (h, s) => `<div><h1>${h}</h1><p class="mut lead" style="margin-top:8px">${s}</p></div>`;
const stat = (v, l) => `<div class="panel" style="padding:16px 18px"><div class="num">${esc(v ?? '–')}</div><div class="mut" style="font-size:15px">${esc(l)}</div></div>`;
const empty = x => `<p class="empty">${esc(x)}</p>`;
const table = (cols, rows, wide = '') => `<div class="sc ${rows.length > 14 ? 'table2' : ''}"><table class="t ${wide}"><thead><tr>${cols.map(c => `<th scope="col">${esc(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map((c, i) => i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const seg = (name, items, on) => `<div class="seg">${items.map(([k, l]) => `<button type="button" data-set="${name}" data-val="${esc(k)}" aria-pressed="${k === on}">${esc(l)}</button>`).join('')}</div>`;
const LEVEL = { danger: ['Danger', 'bad', '#ff5a47'], warning: ['Warning', 'bad', '#ff7a66'], advisory: ['Advisory', 'warn', '#ffd966'] };
const lev = l => LEVEL[l] || [l, '', '#8fd0ff'];
const aqiColor = v => v > 200 ? '#c38be0' : v > 150 ? '#ff7a66' : v > 100 ? '#ffab4d' : v > 50 ? '#ffd966' : '#7fd6a0';
const nice = x => String(x).replace(/_/g, ' ');
const smooth = (d, lo, hi, w, h) => {
  const p = d.map((v, i) => [i / Math.max(1, d.length - 1) * w, h - (v - lo) / (hi - lo || 1) * h]); let s = `M${p[0][0].toFixed(1)} ${p[0][1].toFixed(1)}`;
  for (let i = 0; i < p.length - 1; i++) { const a = p[Math.max(0, i - 1)], b = p[i], c = p[i + 1], e = p[Math.min(p.length - 1, i + 2)]; s += `C${(b[0] + (c[0] - a[0]) / 6).toFixed(1)} ${(b[1] + (c[1] - a[1]) / 6).toFixed(1)} ${(c[0] - (e[0] - b[0]) / 6).toFixed(1)} ${(c[1] - (e[1] - b[1]) / 6).toFixed(1)} ${c[0].toFixed(1)} ${c[1].toFixed(1)}`; }
  return s;
};
const chart = (lines, h, label, extra = '') => `<svg role="img" aria-label="${esc(label)}" viewBox="0 0 520 ${h}" style="display:block;width:100%;height:auto;overflow:visible">${extra}${lines.map(([d, c]) => `<path class="draw" pathLength="1" d="${d}" fill="none" stroke="${c}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"></path>`).join('')}</svg>`;
const ends = (a, b, mid = '') => `<p class="mut" style="display:flex;justify-content:space-between;gap:10px;font-size:14px;margin-top:8px"><span>${esc(a)}</span><span style="color:#ffcf8a">${esc(mid)}</span><span>${esc(b)}</span></p>`;
const bars = (d, label, color) => { const ok = d.filter(v => v != null), lo = Math.min(0, ...ok), top = Math.max(...ok) - lo || 1; return `<div class="bars">${d.map((v, i) => `<div title="${v == null ? 'no data' : esc(+v.toFixed(2))}"><i style="height:${v == null ? 0 : Math.max(2, Math.round((v - lo) / top * 160))}px;background:${color(v)}"></i><span>${esc(label(i))}</span></div>`).join('')}</div>`; };
const hbars = (rows, signed) => { const mx = Math.max(...rows.map(r => Math.abs(r[1])), 1e-9), f = v => { const a = Math.abs(v); return (signed && v > 0 ? '+' : '') + v.toFixed(a >= 10 ? 1 : a >= .1 ? 2 : 3); }; return rows.map(([n, v]) => `<div class="hb" style="grid-template-columns:170px minmax(0,1fr) 58px"><span style="overflow-wrap:anywhere">${esc(nice(n))}</span><i style="width:${Math.abs(v) / mx * 100}%;background:${v >= 0 ? '#ffb84d' : '#7cc4ff'}"></i><span>${f(v)}</span></div>`).join(''); };

/* ---------- views ---------- */
const foot = () => `<p class="foot"><span>Built by Muhammad Haroon, <a href="https://github.com/haroon-ai1" target="_blank" rel="noopener">github.com/haroon-ai1</a></span><span>Data: Open-Meteo, OpenWeather, AQICN</span></p>`;
function headline() {
  const H = D.hours, i = H.findIndex(h => h.aqi > 150);
  if (i === 0) { const j = H.findIndex(h => h.aqi <= 150); if (j < 0) return 'Unhealthy air for the next 24 hours'; const z = H.findLastIndex(h => h.aqi > 150); return z < j ? `Unhealthy air until ${H[j].short}` : `Unhealthy air at times until ${H[z + 1]?.short ?? 'tomorrow'}`; }
  if (i > 0) return `Air turns unhealthy around ${H[i].short}`;
  const r = H.findIndex(h => h.rp >= 50); if (r >= 0) return r ? `Rain likely from ${H[r].short}` : 'Rain likely now';
  return 'No unhealthy air expected in the next 24 hours';
}
const tip = (n, text, style, final) => `<div class="tip" role="dialog" aria-label="Tip ${n} of 3" data-tip="${n - 1}" hidden style="${style}">${text}<div>${final ? '<span></span>' : '<button type="button" data-act="skip">Skip</button>'}<span>${n} of 3</span><button type="button" class="next" data-act="${final ? 'skip' : 'next'}">${final ? 'Got it' : 'Next'}</button></div></div>`;
function now() {
  if (!D.hours.length) return title('No forecast yet', 'The Forecast Agent writes one every hour, after new data arrives. Check the Hourly workflow in GitHub Actions if this stays empty.');
  const n = D.hours.length, marks = [...Array(Math.ceil(n / 3)).keys()].map(i => i * 3);
  return `<div class="hero"><div><p style="font-size:17px" data-when></p><div class="big"><span data-big></span><span style="font-size:.42em;padding-top:.18em;letter-spacing:0">°C</span></div><h1 data-cond style="font-size:34px;margin-top:10px"></h1><p class="mut" style="font-size:18px;margin-top:8px;max-width:230px">${esc(headline())}</p></div>
<section class="panel lift al" style="width:300px;align-self:flex-start"><h2 style="margin-bottom:8px">Alerts</h2><div class="alist">${D.alerts.length ? D.alerts.map(a => `<details class="al1" style="--c:${lev(a.level)[2]}"><summary><span>${esc(a.title)}<br><span class="mut" style="font-weight:400;font-size:15px">${esc(a.audience)}, until ${esc(a.until)}</span></span></summary><p class="mut">${esc(a.message)}</p></details>`).join('') : '<p class="mut al1">No active alerts.</p>'}</div></section></div>
<section style="padding-bottom:34px"><div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px;position:relative"><h2 data-mname></h2><div style="display:flex;gap:8px;flex:none"><button type="button" class="play" data-act="play"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="M4 2l10 6-10 6z"></path></svg><span>Play</span></button><button type="button" class="help" data-act="help" aria-label="Show the tips again">?</button></div>${tip(2, 'Or press Play and watch the whole day pass, from now to tomorrow.', 'right:0;bottom:58px;--ax:150px')}</div>
<div class="tl"><svg aria-hidden="true" viewBox="0 0 1000 150" preserveAspectRatio="none"><defs><linearGradient id="cg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".22"></stop><stop offset="1" stop-color="#fff" stop-opacity="0"></stop></linearGradient></defs><path data-area fill="url(#cg)"></path><path data-line fill="none" stroke="#fff" stroke-width="2" vector-effect="non-scaling-stroke"></path></svg>${marks.map(i => `<span class="lab" data-l="${i}"></span>`).join('')}${marks.map(i => `<span class="hr" style="left:${i / (n - 1) * 100}%">${String(D.hours[i].h).padStart(2, '0')}:00</span>`).join('')}<div class="stem"></div><input type="range" min="0" max="${n - 1}" step="1" aria-label="Hour of the forecast"><div class="dot"></div>${tip(1, 'Drag the orange dot to move through the next 24 hours.', 'left:-14px;top:-78px;--ax:8px')}</div></section>
<div style="position:relative"><div class="cards">${CARDS.map((c, i) => `<button type="button" data-m="${i}"><span style="font-size:15px">${c.name}</span><br><b data-v="${i}"></b>${SVG[i]}<span class="mut" data-n="${i}" style="font-size:14px"></span></button>`).join('')}</div>${tip(3, 'Tap any card to see that measure on the line above.', 'left:0;bottom:calc(100% + 14px);--ax:60px', 1)}</div>
<details class="more panel" style="padding:6px 22px"><summary>All 24 hours in a table</summary>${table(['Time', 'AQI', 'Category', 'Temp °C', 'Rain mm', 'Rain %', 'Humidity %', 'UV', 'Wind'], D.hours.map(h => [h.short, h.aqi, h.cat, h.t, h.mm, h.rp, h.hu, h.uv, `${h.ws ?? '–'} km/h ${h.from}`].map(x => esc(x ?? '–'))), 'wide')}<p class="mut" style="font-size:14px;margin:12px 0">Models in use: ${esc(Object.entries(D.models_used).map(([k, v]) => `${k}: ${v}`).join(', '))}</p></details>`;
}
function report() {
  if (!D.reports.length) return title('No weather report yet', 'The Weather Report Agent writes one every morning and after each new alert.');
  const i = Math.min(S.rep, D.reports.length - 1), r = D.reports[i];
  return `<div class="panel" style="padding:34px clamp(20px,4cqw,48px)"><div class="in stack" style="max-width:740px;font-size:20px;line-height:1.6;gap:14px"><h1>${esc(r.headline)}</h1><p class="mut" style="font-size:16px">${esc(r.time)}. ${r.llm ? `Written by ${esc(r.model)}` : 'Written from the built-in template, because the LLM was not available'}. Reason: ${esc(nice(r.trigger))}.</p>${r.body.map(p => `<p>${esc(p)}</p>`).join('')}</div></div>`
    + panel('All reports', table(['Headline', 'Time', 'Reason', 'Written by', ''], D.reports.map((x, j) => [esc(x.headline), esc(x.time), esc(nice(x.trigger)), x.llm ? 'LLM' : chip('Template', 'warn'), j === i ? 'Showing' : `<button type="button" data-set="rep" data-val="${j}" style="min-height:44px;text-decoration:underline">Read</button>`]), 'wide'));
}
function agents() {
  const A = D.agents; if (!A) return title('The agents have not run yet', 'They run every hour after new data arrives.');
  const s = A.stats;
  return title(`Last agent run: ${esc(A.lastRun)}`, `${A.status === 'ok' ? 'All four agents finished without errors.' : `Run status: ${esc(A.status)}.`} They run in this order, sharing state saved in the Forecast Ledger.`)
    + `<ol class="four in" style="align-items:start">${A.cards.map(c => `<li class="panel" style="padding:18px"><h2>${esc(c.name)}</h2>${c.steps.length ? `<ul class="steps" style="margin:8px 0 0;padding:0;list-style:none">${c.steps.map(x => `<li>${esc(x.what)}<br><span class="mut" style="font-size:14px">${esc(x.why)}</span></li>`).join('')}</ul>` : empty('Nothing logged in this run.')}</li>`).join('')}</ol>`
    + `<div class="four">${stat(s.runs, 'agent runs in 7 days')}${stat(s.success == null ? '–' : s.success + '%', s.calls ? `of ${s.calls} LLM calls worked` : 'no LLM calls yet')}${stat(s.latency == null ? '–' : s.latency + ' s', 'typical LLM reply time')}${stat(A.failedTotal, 'failed LLM calls in 14 days')}</div>`
    + panel('Alerts raised in the last 7 days', D.alertHistory.length ? table(['Alert', 'Raised', 'Level', 'For', 'Forecast', 'Limit', 'Text by'], D.alertHistory.map(a => [esc(a.title), esc(a.raised), chip(lev(a.level)[0], lev(a.level)[1]), esc(a.audience), esc(a.value ?? '–'), esc(a.threshold ?? '–'), esc(a.source)]), 'wide') : empty('No alerts in the last 7 days.'))
    + panel('Failed LLM calls', A.failed.length ? table(['Agent', 'Time', 'Problem', 'Model', 'Details'], A.failed.map(f => [esc(f.agent), esc(f.time), chip(nice(f.status), 'bad'), esc(f.model), esc(f.error)]), 'wide') : empty('No failed calls in the last 14 days.'))
    + panel('Recent runs', table(['Time', 'Status', 'Alerts', 'New', 'Report written', 'Drift checked', 'Retraining asked', 'Seconds'], A.recent.map(r => [esc(r.time), chip(r.status, r.status === 'ok' ? 'ok' : 'warn'), r.alerts, r.new, r.report ? 'Yes' : 'No', r.drift ? 'Yes' : 'No', r.retrain ? 'Yes' : 'No', esc(r.sec ?? '–')]), 'wide'));
}
const METRIC = [['aqi', 'Air quality'], ['temperature', 'Temperature'], ['rain', 'Rain'], ['humidity', 'Humidity'], ['uv', 'UV index'], ['wind', 'Wind']];
const UNIT = { aqi: 'AQI points', temperature: '°C', rain: 'mm', humidity: '%', uv: 'UV points', wind: 'km/h' };
function driftView() {
  const X = D.drift, one = (k, name) => { const g = X[k]; if (!g || !g.ratio.length) return panel(name, empty('No checks of this kind yet.')); const top = Math.max(1.4, ...g.ratio) * 1.08, y = 180 - 180 / top, d = g.ratio.length > 1 ? g.ratio : [g.ratio[0], g.ratio[0]]; const j = g.ratio.length - 1; return panel(name, chart([['M' + d.map((v, i) => `${(i / (d.length - 1) * 520).toFixed(1)} ${(180 - v / top * 180).toFixed(1)}`).join('L'), '#fff']], 180, `${name}: worst measure in each check, compared with its limit`, `<path d="M0 ${y}H520" stroke="#ffb84d" stroke-dasharray="5 6"></path>`) + ends(g.time[0], g.time[j], 'Drift above the dashed line') + `<p class="mut" style="font-size:15px;margin-top:8px">Latest check: ${esc(g.metric[j])} is highest, at ${Math.round(g.ratio[j] * 100)}% of its limit.</p>`); };
  const a = D.accuracy[S.acc]; let acc = empty('No forecast for this measure has reached its hour yet.');
  if (a) { const all = [...a.obs, ...a.fc], lo = Math.min(...all), hi = Math.max(...all); acc = `<p class="mut" style="margin-bottom:14px">White is measured, amber was forecast up to 24 hours earlier. Typical error (RMSE): ${esc(a.rmse)} ${esc(UNIT[S.acc])} over ${a.n} hours.</p>` + chart([[smooth(a.obs, lo, hi, 520, 110), '#fff'], [smooth(a.fc, lo, hi, 520, 110), '#ffb84d']], 110, 'Measured and forecast values') + ends(a.from, a.to); }
  const accPanel = panel('Forecast against what really happened', acc, seg('acc', METRIC, S.acc));
  if (!X) return title('No drift checks yet', 'The Drift Agent checks every few hours.') + accPanel;
  return title(X.eventsTotal ? `${X.eventsTotal} drift ${X.eventsTotal === 1 ? 'finding' : 'findings'} in the last 30 days` : 'No drift in the last 30 days', `${X.checks} checks. The Drift Agent compares live data with training data, and recent forecast errors with validation errors.`)
    + `<div class="two">${one('data', 'Data drift')}${one('model', 'Model drift')}</div>`
    + panel('Drift events', X.events.length ? table(['Measure', 'Time', 'Type', 'Score', 'Limit', 'Reason', 'Action taken'], X.events.map(e => [esc(e.metric), esc(e.time), e.type === 'data' ? 'Data' : 'Model', esc(e.score), esc(e.threshold), esc(e.why), esc(nice(e.action))]), 'wide') : empty('Nothing has crossed its limit.')) + accPanel;
}
function models() {
  const M = D.models; if (!M) return title('No training run yet', 'Models are trained every day, and again when drift is found.');
  const low = S.score !== 'r2', win = M.champions.filter(c => c.beats).length, rows = M.scores[S.score];
  const sh = M.shap[Math.min(S.shap, M.shap.length - 1)];
  return title(`${win} of ${M.champions.length} models beat the 24-hour baseline`, `The baseline simply repeats the value from 24 hours ago. Trained ${esc(M.trained)}, tested on ${esc(M.valFrom)} to ${esc(M.valTo)}.`)
    + panel(low ? 'Error on validation data, lower is better' : 'R² on validation data, higher is better', table(['Measure', ...M.families], rows.map(r => { const ok = r.v.filter(v => v != null), best = ok.length ? (low ? Math.min : Math.max)(...ok) : null; return [esc(r.target), ...r.v.map(v => v == null ? '–' : v === best ? chip(v, 'best') : esc(v))]; }), 'wide'), seg('score', [['rmse', 'RMSE'], ['mae', 'MAE'], ['r2', 'R²']], S.score))
    + (sh ? `<div class="row"><h2>Why the model says so (SHAP)</h2><label style="display:flex;gap:10px;align-items:center">Measure <select id="shap" data-sel="shap">${M.shap.map((x, i) => `<option value="${i}"${x === sh ? ' selected' : ''}>${esc(x.target)}</option>`).join('')}</select></label></div><div class="two">${panel('What matters most', `<p class="mut">Average effect on the ${esc(sh.model)} forecast.</p>` + hbars(sh.global, false))}${panel('What moved the latest forecast', '<p class="mut">Amber pushed it up, blue pulled it down.</p>' + hbars(sh.local, true))}</div>${sh.isChampion ? '' : `<p class="mut" style="font-size:15px">The model in use for this measure is a different one. SHAP is shown for ${esc(sh.model)}, the closest model it supports.</p>`}` : panel('Why the model says so (SHAP)', empty('No SHAP values stored yet.')))
    + panel('Models in use', table(['Measure', 'Model', 'Version', 'Better than baseline', 'Latest training'], M.champions.map(c => [esc(c.target), esc(c.model), c.version < 0 ? '–' : c.version, c.skill == null ? '–' : c.skill + '%', c.promoted ? chip('New model', 'ok') : chip('Kept')]), 'wide'));
}
function data() {
  const E = D.eda, m = E.metrics[S.eda], label = METRIC.find(x => x[0] === S.eda)[1], u = { aqi: 'AQI', temperature: '°C', rain: 'mm per hour', humidity: '%', uv: 'index', wind: 'km/h' }[S.eda];
  const color = { temperature: '#ffb84d', rain: '#8fd0ff', humidity: '#7cc4ff', uv: '#d5b3ff', wind: '#dfe8f4' }[S.eda], c = v => color || aqiColor(v);
  const head = title(`${E.rows.toLocaleString('en')} hours of history`, `From ${esc(E.from)} to ${esc(E.to)}. This is the data the models learn from.`) + `<div>${seg('eda', METRIC, S.eda)}</div>`;
  const more = `<div class="panel row"><span>Correlations, autocorrelation, how gaps were filled and every raw table.</span><button type="button" class="play" data-act="details">Open technical details</button></div>`;
  if (!m) return head + panel(label, empty('Not enough data yet.')) + more;
  const wk = m.week.filter(v => v != null);
  return head + `<div class="four">${stat(m.mean, `average, ${u}`)}${stat(`${m.min} to ${m.max}`, `lowest to highest, ${u}`)}${stat(m.filled == null ? '–' : m.filled + '%', 'hours where a gap was filled')}${stat(m.ac24 ?? '–', 'match with 24 h earlier (1 = same)')}</div>
<div class="two">${panel('Average by month', bars(m.month, i => 'JFMAMJJASOND'[i], c))}${panel('Average by hour of day', bars(m.hour, i => i % 6 ? '' : String(i).padStart(2, '0'), c))}${panel('Weekly average over time', wk.length > 1 ? chart([[smooth(wk, Math.min(...wk), Math.max(...wk), 520, 180), '#fff']], 180, `Weekly average ${label}`) + ends(E.from, E.to) : empty('Needs at least two weeks.'))}${panel('How often each level occurs', bars(m.hist, i => i % 3 ? '' : m.edges[i], () => '#9fb4cc'))}</div>`
    + (E.notes.length ? panel('What the data shows', `<ul style="margin:0;padding-left:20px;line-height:1.6">${E.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>`) : '') + more;
}
const VIEWS = [now, report, agents, driftView, models, data];

function draw(animate = true) {
  if (!D) return;
  if (D.empty) { view.innerHTML = `<div class="stack in" style="padding-top:60px">${title('Waiting for the first data', `Run the “One-time setup” workflow in your GitHub repository’s Actions tab. It collects the history, trains the models and makes the first forecast. This page then fills itself in.`)}</div>`; bg.dataset.s = 'clear'; bg.classList.add('sub'); return; }
  const late = D.ageHours > 3 ? `<p class="banner">The newest data is ${Math.round(D.ageHours)} hours old. The hourly job may have stopped.</p>` : '', demo = D.demo ? '<p class="banner">Demo mode: these numbers are simulated, not real measurements.</p>' : '';
  const bad = D.unreadable?.length ? `<p class="banner">Some data could not be read just now: ${esc(D.unreadable.join(', '))}. Those sections may look empty.</p>` : '';
  const keep = scroller.scrollTop;
  view.innerHTML = `<div class="top"><span style="font-size:17px;font-weight:500">${esc(D.city)}</span><span class="mut" style="font-size:15px">Latest data ${esc(D.updated)}${D.now.aqi == null ? '' : `, AQI ${D.now.aqi}`}${D.now.temp == null ? '' : `, ${Math.round(D.now.temp)}°C`}</span></div>${demo}${late}${bad}<div class="stack ${animate ? 'in' : ''}">${VIEWS[S.v]()}${foot()}</div>`;
  if (!animate) scroller.scrollTo(0, keep);
  sync();
}
function sync() {
  root.style.setProperty('--i', S.v); bg.classList.toggle('sub', S.v > 0);
  $$('.nav button').forEach((b, i) => i === S.v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'));
  $$('[data-m]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.m === S.m));
  $$('[data-tip]').forEach(b => { b.hidden = +b.dataset.tip !== S.tip; }); $('.dot')?.classList.toggle('hint', S.tip === 0);
  const h = $('[data-mname]'); if (h) h.textContent = `${CARDS[S.m].name}, next 24 hours`;
  const p = $('[data-act=play]'); if (p) { $('path', p).setAttribute('d', S.on ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M4 2l10 6-10 6z'); $('span', p).textContent = S.on ? 'Pause' : 'Play'; }
  const i = $('.tl input'); if (i) i.value = tt; force = 1; go();
}

/* ---------- motion ---------- */
const N = () => D.hours.length;
const fill = a => { let l = a.find(v => v != null) ?? 0; return a.map(v => l = v ?? l); };
const at = (d, x) => { const n = d.length; if (n < 2) return d[0] ?? 0; const i = Math.min(n - 2, Math.max(0, Math.floor(x))), f = x - i, p = d[Math.max(0, i - 1)], a = d[i], b = d[i + 1], c = d[Math.min(n - 1, i + 2)]; return a + .5 * f * (b - p + f * (2 * p - 5 * a + 4 * b - c + f * (3 * (a - b) + c - p))); };
const norm = d => { const lo = Math.min(...d), hi = Math.max(...d); return d.map(v => 128 - (v - lo) / (hi - lo || 1) * 84); };
const sceneAt = h => h.mm >= 7.6 ? 'storm' : h.rp >= 50 && h.mm >= .1 ? 'rain' : h.aqi > 100 ? 'haze' : 'clear';
function go() { if (!raf && D && !D.empty) { last = performance.now(); raf = requestAnimationFrame(tick); } }
function tick(n) {
  raf = 0; let far = force; force = 0; const k = calm.matches ? 1 : 1 - Math.exp(-Math.min(50, Math.max(8, n - last)) / 110), dt = Math.min(60, n - last); last = n;
  const ease = (a, b, e) => { if (Math.abs(b - a) < e) return b; far = 1; return a + (b - a) * k; };
  if (S.on) { far = 1; tt = Math.min(N() - 1, tt + dt / 650); const i = $('.tl input'); if (i) i.value = tt; if (tt >= N() - 1) { S.on = false; sync(); } }
  px = ease(px, qx, .002); py = ease(py, qy, .002);
  if (N()) { t = ease(t, tt, .004); const tar = norm(series[S.m]); cur = cur && cur.length === tar.length ? cur.map((v, i) => ease(v, tar[i], .1)) : tar; val = series.map((d, i) => val ? ease(val[i], at(d, t), .02) : at(d, t)); }
  paint(); const wet = rain(n); if ((far || wet) && !raf) raf = requestAnimationFrame(tick);
}
const sm = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
function paint() {
  if (!N()) { bg.dataset.s = 'clear'; return; }
  const W = root.clientWidth, i = Math.min(N() - 1, Math.max(0, Math.round(t))), H = D.hours[i], h = (D.hours[0].h + t) % 24, s = sceneAt(H), sub = S.v > 0;
  if (s !== scene) { scene = s; bg.dataset.s = s; }
  const dark = Math.max(sm(16.8, 19, h), 1 - sm(5.2, 7.2, h)), open = s === 'haze' || s === 'clear';
  $('.night').style.opacity = dark * .82;
  // Keep the cloud beside the temperature on wide screens and below the headline on phones, whatever is above it.
  if ($('.tl')) { const top0 = root.getBoundingClientRect().top, small = W < 760, y0 = (small ? $('.hero > div').getBoundingClientRect().bottom : $('.hero').getBoundingClientRect().top - 24) - top0; $('.cw').style.top = `${y0}px`; } else $('.cw').style.top = '';
  const oy = $('.tl') ? parseFloat($('.cw').style.top) || 70 : 70, orb = (el, p, o) => { el.style.transform = `translate(${W * (.12 + .7 * p) - 210}px,${(oy + (W < 760 ? -30 : 80)) - Math.sin(Math.PI * Math.min(1, Math.max(0, p))) * 130}px)`; el.style.opacity = open ? o * (sub ? .22 : 1) : 0; };
  orb($('.sun'), (h - 6.5) / 11, 1 - dark); orb($('.moon'), ((h + 6) % 24) / 12.5, dark);
  $('.cw').style.transform = `translate(${px * 34}px,${py * 18}px)`; $('.cw').style.opacity = sub ? .22 : 1; $('.hills').style.transform = `translateX(${px * -14}px) scale(1.03)`;
  const tl = $('.tl'); if (!tl) return;
  const [a, te, rn, hu, uv, ws] = val, set = (q, v) => { const e = $(q); if (e && e.textContent !== v) e.textContent = v; }, has = CARDS.map(c => D.hours.some(x => x[c.key] != null));
  const zero = v => Object.is(v, -0) ? 0 : v;
  set('[data-big]', has[1] ? String(zero(Math.round(te))) : '–');
  val.forEach((v, j) => set(`[data-v="${j}"]`, has[j] ? (j === 4 ? Math.max(0, v).toFixed(1) : zero(Math.round(j === 1 ? v : Math.max(0, v)))) + CARDS[j].unit : '–'));
  set('[data-when]', `${H.day}, ${String(H.h).padStart(2, '0')}:00`); const night = dark > .5;
  set('[data-cond]', { haze: night ? 'Hazy night' : 'Hazy', rain: 'Rain likely', storm: 'Very heavy rain', clear: night ? 'Dry night' : 'Dry' }[s]);
  [[0, a / 300, aqiColor(a)], [4, uv / 11, '#d5b3ff']].forEach(([c, v, col]) => { const e = $(`[data-arc="${c}"]`); e.setAttribute('stroke-dasharray', `${Math.min(100, Math.max(.01, v * 100))} 200`); e.setAttribute('stroke', col); });
  const lo = Math.min(...series[1]), hi = Math.max(...series[1]);
  $('[data-tdot]').setAttribute('cx', 8 + Math.min(1, Math.max(0, (te - lo) / (hi - lo || 1))) * 104); $('[data-water]').setAttribute('transform', `translate(${(t * 9) % 60},${46 - Math.max(0, hu) * .46})`);
  $$('[data-drop]').forEach((e, j) => e.setAttribute('opacity', .2 + .8 * Math.min(1, Math.max(0, rn / 20 - j))));
  // Wind direction is where it comes FROM; the arrow shows where it blows to. Turn the short way round between hours.
  const w0 = D.hours[Math.floor(t)]?.wd ?? 0, w1 = D.hours[Math.min(N() - 1, Math.floor(t) + 1)]?.wd ?? w0; $('[data-arrow]').setAttribute('transform', `rotate(${w0 + ((w1 - w0 + 540) % 360 - 180) * (t % 1) + 180} 60 29)`);
  set('[data-n="0"]', H.cat); set('[data-n="1"]', `High ${Math.round(hi)}°, low ${Math.round(lo)}°`); set('[data-n="2"]', `${H.mm ?? '–'} mm this hour`); set('[data-n="3"]', hu > 80 ? 'Damp' : hu > 40 ? 'Comfortable' : 'Dry');
  set('[data-n="4"]', uv >= 11 ? 'Extreme' : uv >= 8 ? 'Very high' : uv >= 6 ? 'High' : uv >= 3 ? 'Moderate' : uv >= .05 ? 'Low' : 'None'); set('[data-n="5"]', `km/h from ${H.from}`);
  const w = tl.clientWidth, n1 = N() - 1, x = t / n1; let d = ''; for (let j = 0; j <= 138; j++) d += (j ? 'L' : 'M') + (j / 138 * 1000).toFixed(1) + ' ' + at(cur, j / 138 * n1).toFixed(1);
  $('[data-line]').setAttribute('d', d); $('[data-area]').setAttribute('d', d + 'L1000 150L0 150Z');
  const y = at(cur, t); $('.dot').style.transform = `translate(${x * w}px,${y}px)`; $('.stem').style.transform = `translateX(${x * w}px)`; $('.stem').style.top = y + 'px';
  $$('.lab').forEach(e => { const j = +e.dataset.l, v = D.hours[j][CARDS[S.m].key], s2 = v == null ? '–' : (S.m === 4 ? v.toFixed(1) : zero(Math.round(v))) + CARDS[S.m].unit; e.style.transform = `translate(${j / n1 * w}px,${cur[j] - 42}px)`; if (e.textContent !== s2) e.textContent = s2; });
}
const drops = Array.from({ length: 150 }, () => ({ x: Math.random(), y: Math.random(), z: .4 + Math.random() * .6 })); let rl = 0, was = false;
function rain(n) {
  const c = $('.wet'), on = (scene === 'rain' || scene === 'storm') && S.v === 0; if (!on && !was) return false;
  const W = root.clientWidth, H = Math.min(900, root.clientHeight), R = Math.min(3, Math.max(2, devicePixelRatio || 1)); if (c.width !== Math.round(W * R) || c.height !== Math.round(H * R)) { c.width = Math.round(W * R); c.height = Math.round(H * R); }
  const g = c.getContext('2d'), dt = Math.min(50, n - (rl || n)) / 1000; rl = n; g.setTransform(R, 0, 0, R, 0, 0); g.clearRect(0, 0, W, H); was = on; if (!on) return false; g.lineCap = 'round';
  drops.forEach(d => { d.y += dt * d.z * 1.5; if (d.y > 1.05) { d.y = -.05; d.x = Math.random(); } const x = d.x * W - d.y * 60, y = d.y * H; g.strokeStyle = `rgba(214,232,255,${d.z * .42})`; g.lineWidth = d.z * 1.7; g.beginPath(); g.moveTo(x, y); g.lineTo(x - 5 * d.z, y + 26 * d.z); g.stroke(); });
  return !calm.matches;
}

(() => { const c = document.createElement('canvas'); c.width = c.height = 160; const g = c.getContext('2d'), d = g.createImageData(160, 160); for (let i = 0; i < d.data.length; i += 4) { d.data[i] = d.data[i + 1] = d.data[i + 2] = Math.random() * 255; d.data[i + 3] = 7; } g.putImageData(d, 0, 0); $('.grain').style.backgroundImage = `url(${c.toDataURL()})`; })();

/* ---------- input ---------- */
function to(v) { if (v === S.v || !D) return; S.v = v; S.on = false; root.style.setProperty('--i', v); view.classList.add('out'); setTimeout(() => { draw(); scroller.scrollTo(0, 0); view.classList.remove('out'); }, calm.matches ? 0 : 190); }
const endTips = () => { S.tip = -1; store.set('aw-tips', 'seen'); };
root.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
  if (d.go) to(+d.go);
  else if (d.m) { S.m = +d.m; sync(); }
  else if (d.set) { S[d.set] = d.set === 'rep' ? +d.val : d.val; draw(false); if (d.set === 'rep') scroller.scrollTo({ top: 0, behavior: calm.matches ? 'auto' : 'smooth' }); else $(`[data-set="${d.set}"][data-val="${d.val}"]`)?.focus({ preventScroll: true }); }
  else if (d.act === 'play') { if (!S.on && tt > N() - 1.1) tt = 0; S.on = !S.on; if (S.tip >= 0) endTips(); sync(); }
  else if (d.act === 'help') { S.tip = 0; sync(); } else if (d.act === 'next') { S.tip++; sync(); } else if (d.act === 'skip') { endTips(); sync(); }
  else if (d.act === 'details') send('streamlit:setComponentValue', { value: { page: 'details', at: Date.now() }, dataType: 'json' });
});
root.addEventListener('input', e => { if (e.target.matches('.tl input')) { tt = +e.target.value; if (S.on) { S.on = false; sync(); } go(); } });
root.addEventListener('change', e => { if (e.target.dataset.sel === 'shap') { S.shap = +e.target.value; draw(false); $('#shap')?.focus({ preventScroll: true }); } });
root.addEventListener('pointermove', e => { qx = e.clientX / innerWidth - .5; qy = e.clientY / innerHeight - .5; go(); });
new ResizeObserver(() => { force = 1; go(); }).observe(root);

/* ---------- Streamlit ---------- */
let seen = '';
addEventListener('message', e => {
  if (e.source !== window.parent || e.data?.type !== 'streamlit:render') return;
  const p = e.data.args?.payload; if (!p) return; const s = JSON.stringify(p); if (s === seen) return;
  const first = !D; seen = s; D = p;
  if (!D.empty) { series = CARDS.map(c => fill(D.hours.map(h => h[c.key]))); tt = Math.min(tt, Math.max(0, N() - 1)); t = Math.min(t, tt); val = cur = null; if (first && N() && !store.get('aw-tips')) S.tip = 0; }
  draw(first);
});
send('streamlit:componentReady', { apiVersion: 1 });
send('streamlit:setFrameHeight', { height: innerHeight || 800 });
// Ask for fresh data every 10 minutes while the page is open (the app caches reads for 5).
setInterval(() => { if (!document.hidden) send('streamlit:setComponentValue', { value: { refresh: Date.now() }, dataType: 'json' }); }, 600000);
