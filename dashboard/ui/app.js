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

function store0(k) { try { return localStorage.getItem(k); } catch { return null; } }
let D = null, S = { v: 0, m: 0, on: false, tip: -1, eda: 'aqi', acc: 'aqi', score: 'rmse', shap: 0, rep: 0, wait: false, l: store0('aw-lang') === 'ur' ? 'ur' : 'en' };
let X = { presets: { en: {}, ur: {} }, canType: false }, sLo = null, sHi = null;
let tt = 0, qx = 0, qy = 0, raf = 0, last = 0, force = 1, series = [], scene = '';
const CARDS = [
  { name: 'Air quality', key: 'aqi', unit: '', side: 'AQI', span: 40 }, { name: 'Temperature', key: 't', unit: '°', span: 6 }, { name: 'Rain chance', key: 'rp', unit: '%', span: 30 },
  { name: 'Humidity', key: 'hu', unit: '%', span: 20 }, { name: 'UV index', key: 'uv', unit: '', span: 3 }, { name: 'Wind', key: 'ws', unit: '', side: 'km/h', span: 10 }];
const SVG = ["<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M14 52A46 46 0 0 1 106 52\" fill=\"none\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path data-arc=\"0\" d=\"M14 52A46 46 0 0 1 106 52\" pathLength=\"100\" fill=\"none\" stroke=\"#ffb84d\" stroke-width=\"8\" stroke-linecap=\"round\" stroke-dasharray=\"0 200\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M8 32H112\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path d=\"M8 32H112\" stroke=\"url(#tg)\" stroke-width=\"8\" stroke-linecap=\"round\" opacity=\".9\"></path><defs><linearGradient id=\"tg\" gradientUnits=\"userSpaceOnUse\" x1=\"8\" y1=\"0\" x2=\"112\" y2=\"0\"><stop offset=\"0\" stop-color=\"#7cc4ff\"></stop><stop offset=\"1\" stop-color=\"#ffb84d\"></stop></linearGradient></defs><circle data-tdot=\"1\" cx=\"8\" cy=\"32\" r=\"8\" fill=\"#fff\"></circle></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path data-drop=\"0\" d=\"M16 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"1\" d=\"M38 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"2\" d=\"M60 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"3\" d=\"M82 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path><path data-drop=\"4\" d=\"M104 12c7 10 9 14 9 19a9 9 0 0 1-18 0c0-5 2-9 9-19Z\" fill=\"#8fd0ff\" opacity=\".2\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><clipPath id=\"hc\"><rect x=\"4\" y=\"6\" width=\"112\" height=\"46\" rx=\"14\"></rect></clipPath><g clip-path=\"url(#hc)\"><rect x=\"4\" y=\"6\" width=\"112\" height=\"46\" fill=\"rgba(255,255,255,.14)\"></rect><path data-water=\"1\" d=\"M-60 6q15-7 30 0t30 0 30 0 30 0 30 0 30 0 30 0V80H-60Z\" fill=\"#7cc4ff\" opacity=\".85\"></path></g></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><path d=\"M14 52A46 46 0 0 1 106 52\" fill=\"none\" stroke=\"rgba(255,255,255,.2)\" stroke-width=\"8\" stroke-linecap=\"round\"></path><path data-arc=\"4\" d=\"M14 52A46 46 0 0 1 106 52\" pathLength=\"100\" fill=\"none\" stroke=\"#ffb84d\" stroke-width=\"8\" stroke-linecap=\"round\" stroke-dasharray=\"0 200\"></path></svg>", "<svg aria-hidden=\"true\" viewBox=\"0 0 120 58\"><circle cx=\"60\" cy=\"29\" r=\"25\" fill=\"none\" stroke=\"rgba(255,255,255,.3)\" stroke-width=\"1.500\" stroke-dasharray=\"2 4\"></circle><path data-arrow=\"1\" d=\"M60 10 68 44 60 38 52 44Z\" fill=\"#fff\"></path></svg>"];

/* ---------- springs ---------- */
// Same model as Apple's: “response” is how quickly it reacts (seconds), “damping” 1 = no bounce. Any spring can be sent to a
// new target at any moment and keeps its speed, so nothing has to finish before the next touch counts.
class Spring {
  constructor(x, response, damping = 1) { this.x = this.to = x; this.v = 0; this.set(response, damping); }
  set(response, damping = 1) { this.w = 2 * Math.PI / response; this.z = damping; }
  jump(x) { this.x = this.to = x; this.v = 0; }
  step(dt, eps) { // exact solution, so the result does not depend on the frame rate
    if (calm.matches) { this.jump(this.to); return false; }
    const { w, z } = this, d = this.x - this.to; if (Math.abs(d) < eps && Math.abs(this.v) < eps * 12) { this.x = this.to; this.v = 0; return false; }
    if (z >= 1) { const e = Math.exp(-w * dt), b = this.v + w * d; this.x = this.to + (d + b * dt) * e; this.v = (this.v - w * b * dt) * e; }
    else { const q = w * Math.sqrt(1 - z * z), e = Math.exp(-z * w * dt), c = Math.cos(q * dt), n = Math.sin(q * dt), b = (this.v + z * w * d) / q; this.x = this.to + e * (d * c + b * n); this.v = e * (this.v * c - (z * w * b + q * d) * n); }
    return true;
  }
}
const css = k => getComputedStyle(root).getPropertyValue(k).trim();
const canSpring = CSS.supports('transition-timing-function', 'linear(0,1)');
const EASE = { smooth: canSpring ? css('--smooth') : 'cubic-bezier(.2,.8,.2,1)', bounce: canSpring ? css('--bounce') : 'cubic-bezier(.3,1.2,.4,1)' }, MS = { smooth: 503, bounce: 515 };
const T1 = new Spring(0, .3), PX = new Spring(0, .7), PY = new Spring(0, .7), OVER = new Spring(0, .35, .8), GROW = new Spring(1, .3, .7), RATE = new Spring(0, .5), LO = new Spring(0, .5), HI = new Spring(0, .5);
let line = [], hold = false; // line: one spring per hour of the chart
const buzz = () => { if (!calm.matches && navigator.userActivation?.isActive) try { navigator.vibrate?.(6); } catch { /* not allowed here */ } };

/* ---------- small helpers ---------- */
const chip = (x, c = '') => `<span class="chip ${c}">${esc(x)}</span>`;
const panel = (h, body, more = '') => `<section class="panel"><div class="row" style="margin-bottom:12px"><h2>${h}</h2>${more}</div>${body}</section>`;
const title = (h, s) => `<div><h1>${h}</h1><p class="mut lead" style="margin-top:8px">${s}</p></div>`;
const stat = (v, l) => `<div class="panel" style="padding:16px 18px"><div class="num">${esc(v ?? '–')}</div><div class="mut" style="font-size:15px">${esc(l)}</div></div>`;
const empty = x => `<p class="empty">${esc(x)}</p>`;
const table = (cols, rows, wide = '') => `<div class="sc ${rows.length > 14 ? 'table2' : ''}"><table class="t ${wide}"><thead><tr>${cols.map(c => `<th scope="col">${esc(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map((c, i) => i ? `<td class="${String(c).replace(/<[^>]*>/g, '').length > 26 ? 'long' : 'short'}">${c}</td>` : `<th scope="row">${c}</th>`).join('')}</tr>`).join('')}</tbody></table></div><p class="swipe mut">Swipe the table sideways to see more</p>`;
const seg = (name, items, on) => `<div class="seg">${items.map(([k, l]) => `<button type="button" data-set="${name}" data-val="${esc(k)}" aria-pressed="${k === on}">${esc(l)}</button>`).join('')}</div>`;
const LEVEL = { danger: ['Danger', 'bad', '#ff5a47'], warning: ['Warning', 'bad', '#ff7a66'], advisory: ['Advisory', 'warn', '#ffd966'] };
const lev = l => LEVEL[l] || [l, '', '#8fd0ff'];
const aqiColor = v => v > 300 ? '#d06a86' : v > 200 ? '#c38be0' : v > 150 ? '#ff7a66' : v > 100 ? '#ffab4d' : v > 50 ? '#ffd966' : '#7fd6a0';
const AQI = [[0, 50, '#7fd6a0', 'Good'], [50, 100, '#ffd966', 'Moderate'], [100, 150, '#ffab4d', 'Unhealthy for sensitive groups'], [150, 200, '#ff7a66', 'Unhealthy'], [200, 300, '#c38be0', 'Very unhealthy'], [300, 500, '#d06a86', 'Hazardous']];
const UV = [[0, 3, '#7fd6a0', 'Low'], [3, 6, '#ffd966', 'Moderate'], [6, 8, '#ffab4d', 'High'], [8, 11, '#ff7a66', 'Very high'], [11, 16, '#c38be0', 'Extreme']];
const zones = m => m === 0 ? AQI : m === 4 ? UV : [];
const legend = m => zones(m).map(([a, b, c, n]) => `<span class="${series[m]?.some(v => v >= a && v <= b) ? '' : 'off'}"><i style="background:${c}"></i>${n} ${m ? `${a}–${b}` : b > 300 ? '301+' : `${a ? a + 1 : 0}–${b}`}</span>`).join('');
const chev = '<svg class="chev" aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6l4 4 4-4"></path></svg>';
const nice = x => String(x).replace(/pm2_5/g, 'PM2.5').replace(/_/g, ' ').replace(/forced by caller/g, 'started by hand');
const smooth = (d, lo, hi, w, h) => {
  const p = d.map((v, i) => [i / Math.max(1, d.length - 1) * w, h - (v - lo) / (hi - lo || 1) * h]); let s = `M${p[0][0].toFixed(1)} ${p[0][1].toFixed(1)}`;
  for (let i = 0; i < p.length - 1; i++) { const a = p[Math.max(0, i - 1)], b = p[i], c = p[i + 1], e = p[Math.min(p.length - 1, i + 2)]; s += `C${(b[0] + (c[0] - a[0]) / 6).toFixed(1)} ${(b[1] + (c[1] - a[1]) / 6).toFixed(1)} ${(c[0] - (e[0] - b[0]) / 6).toFixed(1)} ${(c[1] - (e[1] - b[1]) / 6).toFixed(1)} ${c[0].toFixed(1)} ${c[1].toFixed(1)}`; }
  return s;
};
const chart = (lines, h, label, extra = '') => `<svg role="img" aria-label="${esc(label)}" viewBox="0 0 520 ${h}" style="display:block;width:100%;height:auto;overflow:visible">${extra}${lines.map(([d, c]) => `<path class="draw" pathLength="1" d="${d}" fill="none" stroke="${c}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"></path>`).join('')}</svg>`;
const ends = (a, b, mid = '') => `<p class="mut" style="display:flex;justify-content:space-between;gap:10px;font-size:14px;margin-top:8px"><span>${esc(a)}</span><span style="color:#ffcf8a">${esc(mid)}</span><span>${esc(b)}</span></p>`;
const bars = (d, label, color) => { const ok = d.filter(v => v != null), lo = Math.min(0, ...ok), top = Math.max(...ok) - lo || 1; return `<div class="bars">${d.map((v, i) => `<div title="${v == null ? 'no data' : esc(+v.toFixed(2))}"><i style="height:calc(var(--bh,160px)*${v == null ? 0 : Math.max(.012, (v - lo) / top).toFixed(4)});background:${color(v)}"></i><span>${esc(label(i))}</span></div>`).join('')}</div>`; };
const hbars = (rows, signed) => { const mx = Math.max(...rows.map(r => Math.abs(r[1])), 1e-9), f = v => { const a = Math.abs(v); return (signed && v > 0 ? '+' : '') + v.toFixed(a >= 10 ? 1 : a >= .1 ? 2 : 3); }; return rows.map(([n, v]) => `<div class="hb feat"><span>${esc(nice(n))}</span><i style="width:${Math.abs(v) / mx * 100}%;background:${v >= 0 ? '#ffb84d' : '#7cc4ff'}"></i><span>${f(v)}</span></div>`).join(''); };

/* ---------- views ---------- */
const foot = () => `<p class="foot"><span>Built by Muhammad Haroon, <a href="https://github.com/haroon-ai1" target="_blank" rel="noopener">github.com/haroon-ai1</a></span><span>Data: Open-Meteo, OpenWeather, AQICN</span></p>`;
function headline() {
  const H = D.hours.slice(Math.min(D.cur || 0, D.hours.length - 1)), i = H.findIndex(h => h.aqi > 150);
  if (i === 0) { const j = H.findIndex(h => h.aqi <= 150); if (j < 0) return 'Unhealthy air for the next 24 hours'; const z = H.findLastIndex(h => h.aqi > 150); return z < j ? `Unhealthy air until ${H[j].short}` : `Unhealthy air at times until ${H[z + 1]?.short ?? 'tomorrow'}`; }
  if (i > 0) return `Air turns unhealthy around ${H[i].short}`;
  const r = H.findIndex(h => h.rp >= 50); if (r >= 0) return r ? `Rain likely from ${H[r].short}` : 'Rain likely now';
  return 'No unhealthy air expected in the next 24 hours';
}
const tip = (n, text, style, final) => `<div class="tip" role="dialog" aria-label="Tip ${n} of 3" data-tip="${n - 1}" hidden style="${style}">${text}<div>${final ? '<span></span>' : '<button type="button" data-act="skip">Skip</button>'}<span>${n} of 3</span><button type="button" class="next" data-act="${final ? 'skip' : 'next'}">${final ? 'Got it' : 'Next'}</button></div></div>`;
const small = () => root.clientWidth < 761; let wasSmall = null;
function alertsPanel() {
  if (!D.alerts.length) return '<p class="mut" style="padding-top:6px">No active alerts.</p>';
  const groups = new Map(); D.alerts.forEach(a => { const k = a.title + a.level; groups.has(k) ? groups.get(k).push(a) : groups.set(k, [a]); });
  return [...groups.values()].map(g => { const [name, , c] = lev(g[0].level); return `<div class="ag1" style="--c:${c}"><div class="row" style="flex-wrap:nowrap;align-items:flex-start;gap:10px"><strong>${esc(g[0].title)}</strong><span class="lvl">${esc(name)}</span></div><p class="mut" style="font-size:15px">Until ${esc(g[0].until)}. Tap a group for advice.</p>${g.map(a => `<details><summary><span>${esc(a.audience)}${a.until === g[0].until ? '' : `, until ${esc(a.until)}`}</span>${chev}</summary><p class="mut">${esc(a.message)}</p></details>`).join('')}</div>`; }).join('');
}
function now() {
  if (!D.hours.length) return title('No forecast yet', 'The Forecast Agent writes one every hour, after new data arrives. Check the Hourly workflow in GitHub Actions if this stays empty.');
  const n = D.all.length, k = D.nowI, marks = [...Array(n).keys()].filter(i => (i - k) % 3 === 0 && i < n - 1), cut = k ? k / (n - 1) * 100 : 0, f = D.hours[0];
  return `<div class="hero"><div class="lead0"><p style="font-size:17px"><span data-when></span> <span class="tag" data-kind></span></p><div class="big"><span data-big></span><span style="font-size:.4em;padding-top:.2em;letter-spacing:0">°C</span></div><h1 data-cond style="font-size:32px;margin-top:6px"></h1><p class="mut" style="font-size:18px;margin-top:6px;max-width:250px">${esc(headline())}</p></div>
<details class="panel lift al" ${small() ? '' : 'open'}><summary><h2>${(c => c > 1 ? `${c} alerts` : c ? '1 alert' : 'Alerts')(new Set(D.alerts.map(a => a.title + a.level)).size)}</h2><span class="sum">${D.alerts.length ? `<i style="background:${lev(D.alerts[0].level)[2]}"></i>${esc(D.alerts[0].title)}` : 'None active'}</span>${chev}</summary><div class="alist">${alertsPanel()}</div></details></div>
<section style="padding-bottom:30px"><div style="display:flex;justify-content:space-between;align-items:center;gap:12px;position:relative"><h2 data-mname></h2><div style="display:flex;gap:8px;flex:none"><button type="button" class="play" data-act="play"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="M4 2l10 6-10 6z"></path></svg><span>Play</span></button><button type="button" class="help" data-act="help" aria-label="Show the tips again">?</button></div>${tip(2, 'Or press Play and watch the whole day pass, from now to tomorrow.', 'right:0;bottom:58px;--ax:150px')}</div>
<div class="legend" data-legend></div>
<div class="tl"><svg aria-hidden="true" viewBox="0 0 1000 150" preserveAspectRatio="none"><defs><linearGradient id="cg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".2"></stop><stop offset="1" stop-color="#fff" stop-opacity="0"></stop></linearGradient><linearGradient id="lg" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="150"></linearGradient><clipPath id="cp"><rect x="0" y="-10" width="${cut * 10}" height="170"></rect></clipPath><clipPath id="cf"><rect x="${cut * 10}" y="-10" width="1100" height="170"></rect></clipPath></defs><g data-bands></g><path data-area fill="url(#cg)" clip-path="url(#cf)"></path><path data-line="p" clip-path="url(#cp)" fill="none" stroke="#c3cedd" stroke-width="2" stroke-dasharray="5 5" vector-effect="non-scaling-stroke"></path><path data-line="f" clip-path="url(#cf)" fill="none" stroke="#fff" stroke-width="3" stroke-linejoin="round" vector-effect="non-scaling-stroke"></path></svg>${k ? `<div class="nowline" style="left:${cut}%"></div><span class="side l" style="right:${100 - cut}%">Measured</span><span class="side" style="left:${cut}%">Forecast</span>` : ''}${marks.map((i, a) => `<span class="lab${a % 2 ? ' skip' : ''}" data-l="${i}"></span>`).join('')}${marks.map((i, a) => `<span class="hr${a % 2 ? ' skip' : ''}" style="left:${i / (n - 1) * 100}%">${String(D.all[i].h).padStart(2, '0')}:00</span>`).join('')}<div class="stem"></div><input type="range" min="0" max="${n - 1}" step="1" aria-label="Hour to show"><div class="dot"></div><div class="bub" aria-hidden="true"><b></b><span></span></div>${tip(1, 'Drag the orange dot to look back at the last hours or ahead to tomorrow.', 'top:-78px;--ax:8px')}</div></section>
<div style="position:relative"><div class="cards">${CARDS.map((c, i) => `<button type="button" data-m="${i}"><span class="cn">${c.name}</span><span class="cv"><b data-v="${i}"></b>${c.side ? `<small>${c.side}</small>` : ''}</span>${SVG[i]}<span class="mut" data-n="${i}"></span></button>`).join('')}</div>${tip(3, 'Tap any card to see it on the line above.', 'left:0;bottom:calc(100% + 14px);--ax:60px', 1)}</div>
<details class="more panel"><summary><span><strong>All 24 hours in a table</strong><span class="mut peek">${D.hours.slice(0, 3).map(h => `${h.short.slice(-5)}: ${h.t == null ? '–' : Math.round(h.t) + '°'}, AQI ${h.aqi ?? '–'}`).join('  ·  ')}</span></span>${chev}</summary>${table(['Time', 'AQI', 'Category', 'Temp °C', 'Rain mm', 'Rain %', 'Humidity %', 'UV', 'Wind'], D.hours.map(h => [esc(h.short), h.aqi == null ? '–' : `<span class="aq" style="--c:${aqiColor(h.aqi)}">${h.aqi}</span>`, ...[h.cat, h.t, h.mm, h.rp, h.hu, h.uv, `${h.ws ?? '–'} km/h ${h.from}`].map(x => esc(x ?? '–'))]), 'wide')}<p class="mut" style="font-size:14px;margin:12px 0">Models in use: ${esc(Object.entries(D.models_used).map(([a, b]) => `${a}: ${b}`).join(', '))}</p></details>`;
}
function report() {
  if (!D.reports.length) return title('No weather report yet', 'The Weather Report Agent writes one every morning and after each new alert.');
  const i = Math.min(S.rep, D.reports.length - 1), r = D.reports[i];
  const ur = S.l === 'ur', has = r.bodyUr.length, by = ur ? (r.llmUr ? 'اردو ترجمہ: مصنوعی ذہانت' : 'خودکار اردو خلاصہ') : r.llm ? `Written by ${esc(r.model)}` : 'Written from the built-in template, because the LLM was not available';
  const body = !ur ? `<div class="in stack art"><h1>${esc(r.headline)}</h1><p class="mut by">${esc(r.time)}. ${by}. Reason: ${esc(nice(r.trigger))}.</p>${r.body.map(p => `<p>${esc(p)}</p>`).join('')}</div>`
    : has ? `<div class="in stack art ur" lang="ur" dir="rtl"><h1>${esc(r.headlineUr)}</h1><p class="mut by">${by}، <bdi dir="ltr">${esc(r.time)}</bdi></p>${r.bodyUr.map(p => `<p>${esc(p)}</p>`).join('')}</div>`
    : '<div class="stack art"><p class="ur" lang="ur" dir="rtl">اس رپورٹ کا اردو ترجمہ موجود نہیں۔ اگلی رپورٹ اردو میں بھی شائع ہو گی۔</p><p class="mut">This report was written before Urdu was added. The next one will have both.</p></div>';
  return `<div class="panel paper">${seg('l', [['en', 'English'], ['ur', 'اردو']], S.l)}${body}</div>`
    + panel('All reports', table(['Headline', 'Time', 'Reason', 'Written by', ''], D.reports.map((x, j) => [esc(x.headline), esc(x.time), esc(nice(x.trigger)), x.llm ? 'LLM' : chip('Template', 'warn'), j === i ? 'Showing' : `<button type="button" data-set="rep" data-val="${j}" style="min-height:44px;text-decoration:underline">Read</button>`]), 'wide'));
}
function agents() {
  const A = D.agents; if (!A) return title('The agents have not run yet', 'They run every hour after new data arrives.');
  const s = A.stats;
  return title(`Last agent run: ${esc(A.lastRun)}`, `${A.status === 'ok' ? 'All four agents finished without errors.' : `Run status: ${esc(A.status)}.`} They run in this order, sharing state saved in the Forecast Ledger.`)
    + `<ol class="four in ag" style="align-items:start">${A.cards.map(c => `<li class="panel" style="padding:18px"><h2>${esc(c.name)}</h2>${c.steps.length ? `<ul class="steps" style="margin:8px 0 0;padding:0;list-style:none">${c.steps.map(x => `<li>${esc(nice(x.what))}<br><span class="mut" style="font-size:14px">${esc(nice(x.why))}</span></li>`).join('')}</ul>` : empty('Nothing logged in this run.')}</li>`).join('')}</ol>`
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
  const late = D.ageHours > 3 ? `<p class="banner">The hourly update is late. This is the forecast made ${Math.round(D.ageHours)} hours ago.</p>` : '', demo = D.demo ? '<p class="banner">Demo mode: these numbers are simulated, not real measurements.</p>' : '';
  const bad = D.unreadable?.length ? `<p class="banner">Some data could not be read just now: ${esc(D.unreadable.join(', '))}. Those sections may look empty.</p>` : '';
  const keep = scroller.scrollTop, before = animate ? null : snapshot();
  view.innerHTML = `<div class="top"><span style="font-size:17px;font-weight:500">${esc(D.city)}</span><span class="row" style="gap:6px 14px"><span class="mut" style="font-size:15px">Measured ${esc(D.updated)}${D.now.aqi == null ? '' : `: AQI ${D.now.aqi}`}${D.now.temp == null ? '' : `, ${Math.round(D.now.temp)}°C`}</span></span></div>${demo}${late}${bad}<div class="stack ${animate ? 'in' : ''}">${VIEWS[S.v]()}${foot()}</div>`;
  if (before) { scroller.scrollTop = keep; carry(before); }
  E = null; sync(); thumbs(!animate); reveal(!animate);
}
/* A choice such as “Wind” redraws the page. Panels that stay the same must not blink, bars grow from their old height, and rows keep their sideways position. */
function snapshot() {
  return { html: $$('.panel').map(p => p.innerHTML), bars: $$('.bars').map(b => $$('i', b).map(i => i.offsetHeight)), side: $$('.seg,.sc').map(x => x.scrollLeft), open: $$('details').map(d => d.open) };
}
function carry(b) {
  $$('.seg,.sc').forEach((x, i) => { x.scrollLeft = b.side[i] || 0; });
  $$('details').forEach((d, i) => { if (b.open[i] != null) d.open = b.open[i]; });
  $$('.panel').forEach((p, i) => { if (p.innerHTML === b.html[i]) p.classList.add('same'); });
  $$('.bars').forEach((x, k) => { const old = b.bars[k]; const now = $$('i', x); if (!old || old.length !== now.length) return; x.classList.add('same'); if (calm.matches) return; now.forEach((e, i) => { const h = e.offsetHeight || 1; if (h !== old[i]) e.animate([{ transform: `scaleY(${old[i] / h})` }, { transform: 'none' }], { duration: 480, delay: Math.min(120, i * 6), easing: EASE.smooth, fill: 'backwards' }); }); });
}
/* The highlight of a button row is one object that glides to the chosen button. */
const seat = {};
function thumbs(glide) {
  $$('.seg').forEach(g => {
    const on = $('[aria-pressed=true]', g), id = on?.dataset.set; if (!on) return; const th = document.createElement('span'); th.className = 'thumb'; g.prepend(th);
    const a = seat[id], x = on.offsetLeft, w = on.offsetWidth; seat[id] = [x, w]; th.style.cssText = `transform:translateX(${x}px);width:${w}px`;
    if (glide && a && a[0] !== x && !calm.matches) th.animate([{ transform: `translateX(${a[0]}px)`, width: a[1] + 'px' }, { transform: `translateX(${x}px)`, width: w + 'px' }], { duration: MS.bounce, easing: EASE.bounce });
    if (g.scrollWidth > g.clientWidth) g.scrollTo({ left: x - (g.clientWidth - w) / 2, behavior: glide && !calm.matches ? 'smooth' : 'auto' });
  });
}
/* Charts draw themselves when they come into view, not while they are still off screen. */
const eye = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('seen'); eye.unobserve(e.target); } }), { root: scroller, rootMargin: '0px 0px -8% 0px' });
function reveal(now) { eye.disconnect(); $$('.panel').forEach(p => now ? p.classList.add('seen') : eye.observe(p)); }
function sync() {
  bg.classList.toggle('sub', S.v > 0);
  $$('.nav button').forEach((b, i) => i === S.v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'));
  $$('[data-m]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.m === S.m));
  $$('[data-tip]').forEach(b => { b.hidden = +b.dataset.tip !== S.tip; }); $('.dot')?.classList.toggle('hint', S.tip === 0);
  const h = $('[data-mname]'); if (h) h.textContent = small() ? CARDS[S.m].name : D.nowI ? `${CARDS[S.m].name}: last ${D.nowI} and next 24 hours` : `${CARDS[S.m].name}, next 24 hours`;
  const L = $('[data-legend]'); if (L) { L.innerHTML = legend(S.m); L.hidden = !zones(S.m).length; $('[data-bands]').innerHTML = zones(S.m).map(z => `<rect x="0" width="1000" fill="${z[2]}"></rect>`).join(''); $('#lg').innerHTML = zones(S.m).slice().reverse().map(z => `<stop stop-color="${z[2]}"></stop><stop stop-color="${z[2]}"></stop>`).join(''); $('[data-line=f]').setAttribute('stroke', zones(S.m).length ? 'url(#lg)' : '#fff'); }
  const p = $('[data-act=play]'); if (p) { $('path', p).setAttribute('d', S.on ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M4 2l10 6-10 6z'); $('span', p).textContent = S.on ? 'Pause' : 'Play'; }
  E = null; force = 1; go();
}

/* ---------- motion ---------- */
const N = () => D.all.length;
const fill = a => { let l = a.find(v => v != null) ?? 0; return a.map(v => l = v ?? l); };
// Smooth inside the measured part and inside the forecast part, straight between them: a curve across the join would invent values.
const at = (d, x) => {
  const n = d.length; if (n < 2) return d[0] ?? 0; const i = Math.min(n - 2, Math.max(0, Math.floor(x))), f = x - i, k = D.nowI, a = d[i], b = d[i + 1]; if (k && i === k - 1) return a + (b - a) * f;
  const lo = k && i >= k ? k : 0, hi = k && i < k ? k - 1 : n - 1, p = d[Math.max(lo, i - 1)], c = d[Math.min(hi, i + 2)]; return a + .5 * f * (b - p + f * (2 * p - 5 * a + 4 * b - c + f * (3 * (a - b) + c - p)));
};
// Never stretch a small change over the whole height: each measure has a smallest span it is drawn on.
const range = m => { const d = series[m], lo = Math.min(...d), hi = Math.max(...d), pad = Math.max(0, CARDS[m].span - (hi - lo)) / 2, a = m === 1 ? lo - pad : Math.max(0, lo - pad); return [a, Math.max(hi + pad, a + CARDS[m].span)]; };
const yOf = v => 132 - (v - sLo) / (sHi - sLo || 1) * 92;
const sceneAt = h => h.mm >= 7.6 ? 'storm' : (h.past || h.rp >= 50) && h.mm >= .1 ? 'rain' : h.aqi > 100 ? 'haze' : 'clear';
function go() { if (!raf && D && !D.empty) { last = performance.now() - 8; raf = requestAnimationFrame(tick); } }
let mSeen = null;
function tick(n) {
  raf = 0; let far = 0; const f = force; force = 0; const dt = Math.min(.05, Math.max(.001, (n - last) / 1000)); last = n;
  RATE.to = S.on ? 1 : 0; if (RATE.step(dt, .01)) far = 1; // Play speeds up and slows down instead of starting with a jerk
  if (S.on) { far = 1; tt = Math.min(N() - 1, tt + dt / .65 * RATE.x); if (tt >= N() - 1) { S.on = false; sync(); } }
  PX.to = qx; PY.to = qy; const air = PX.step(dt, .0015) | PY.step(dt, .0015); if (air) far = 1;
  let moved = f, shaped = f;
  if (N()) {
    T1.to = tt; if (T1.step(dt, .002)) { moved = 1; far = 1; } GROW.to = hold ? 1.38 : 1; if (OVER.step(dt, .1) | GROW.step(dt, .002)) { moved = 1; far = 1; }
    const [lo, hi] = range(S.m), d = series[S.m];
    if (line.length !== d.length) { line = d.map(v => new Spring(v, .5)); LO.jump(lo); HI.jump(hi); mSeen = S.m; shaped = 1; }
    else if (mSeen !== S.m) { // keep the shape on screen, change only what the heights mean
      const y = line.map(p => (p.x - LO.x) / (HI.x - LO.x || 1)), k = (hi - lo) / (HI.x - LO.x || 1); LO.jump(lo); HI.jump(hi); line.forEach((p, i) => { p.x = lo + y[i] * (hi - lo); p.v *= k; }); mSeen = S.m; shaped = 1; }
    LO.to = lo; HI.to = hi; if (LO.step(dt, .001) | HI.step(dt, .001)) { shaped = 1; far = 1; }
    const e = (hi - lo) / 1500; line.forEach((p, i) => { p.to = d[i]; if (p.step(dt, e)) { shaped = 1; far = 1; } });
    sLo = LO.x; sHi = HI.x;
  }
  if (moved || shaped || air) paint(moved, shaped, f); const wet = rain(n); if ((far || wet) && !raf) raf = requestAnimationFrame(tick);
}
/* Elements and sizes are looked up once per redraw or resize, never inside a frame. */
let E = null, G = null;
function look() {
  const one = q => $(q); E = { night: one('.night'), sun: one('.sun'), moon: one('.moon'), cw: one('.cw'), hills: one('.hills'), eyes: document.querySelector('#bot .look'), tl: one('.tl') };
  if (E.tl) Object.assign(E, { dot: one('.dot'), stem: one('.stem'), bub: one('.bub'), bb: one('.bub b'), bs: one('.bub span'), area: one('[data-area]'), lines: $$('[data-line]'), bands: $$('[data-bands] rect'), stops: $$('#lg stop'), labs: $$('.lab'), tip: one('.tl > .tip'), range: one('.tl input'),
    big: one('[data-big]'), when: one('[data-when]'), kind: one('[data-kind]'), cond: one('[data-cond]'), v: CARDS.map((c, i) => one(`[data-v="${i}"]`)), n: CARDS.map((c, i) => one(`[data-n="${i}"]`)), arc0: one('[data-arc="0"]'), arc4: one('[data-arc="4"]'), tdot: one('[data-tdot]'), water: one('[data-water]'), drop: $$('[data-drop]'), arrow: one('[data-arrow]') });
}
function measure() {
  const W = root.clientWidth, sml = W < 761, y0 = root.getBoundingClientRect().top; G = { W, sml, vh: scroller.clientHeight, oy: 70 };
  if (E.tl) { const y = $('.hero').getBoundingClientRect().top - y0 - (sml ? 2 : 24), r = E.tl.getBoundingClientRect(); Object.assign(G, { oy: y, w: E.tl.clientWidth, h: E.tl.clientHeight, bw: 0 }); E.cw.style.top = y + 'px'; } else E.cw.style.top = '';
}
const put = (e, v) => { if (e && e._t !== v) { e._t = v; e.textContent = v; } };
const css1 = (e, k, v) => { if (e && e['_' + k] !== v) { e['_' + k] = v; e.style[k] = v; } };
const attr = (e, k, v) => { if (e && e['_' + k] !== v) { e['_' + k] = v; e.setAttribute(k, v); } };

const sm = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
function paint(moved = 1, shaped = 1, all = 1) {
  if (!N()) { bg.dataset.s = 'clear'; return; }
  if (!E) look(); if (!G || all) measure();
  const t = T1.x, W = G.W, sml = G.sml, i = Math.min(N() - 1, Math.max(0, Math.round(t))), H = D.all[i], h = (D.all[0].h + t) % 24, s = sceneAt(H), sub = S.v > 0, px = PX.x, py = PY.x;
  if (s !== scene) { scene = s; bg.dataset.s = s; }
  const dark = Math.max(sm(16.8, 19, h), 1 - sm(5.2, 7.2, h)), open = s === 'haze' || s === 'clear';
  css1(E.night, 'opacity', (dark * .82).toFixed(3));
  const orb = (el, p, o) => { const up = Math.sin(Math.PI * Math.min(1, Math.max(0, p))); css1(el, 'transform', `translate3d(${(W * (sml && !sub ? .5 + .36 * p : (sub ? .12 + .7 * p : .34 + .5 * p)) - 210 + px * 12).toFixed(1)}px,${(sml ? G.oy - 110 - up * 46 : G.oy + 80 - up * 130).toFixed(1)}px,0) scale(${sml ? .62 : 1})`); css1(el, 'opacity', (open ? o * (sub ? .22 : 1) : 0).toFixed(3)); };
  orb(E.sun, (h - 6.5) / 11, 1 - dark); orb(E.moon, ((h + 6) % 24) / 12.5, dark);
  css1(E.cw, 'transform', `translate3d(${(px * 34).toFixed(1)}px,${(py * 18).toFixed(1)}px,0)`); css1(E.cw, 'opacity', sub ? '.22' : '1'); css1(E.hills, 'transform', `translate3d(${(px * -14).toFixed(1)}px,0,0) scale(1.03)`);
  if (E.eyes) css1(E.eyes, 'transform', `translate(${(px * 5).toFixed(2)}px,${(py * 3).toFixed(2)}px)`);
  if (!E.tl || !(moved || shaped)) return;
  const zero = v => Object.is(v, -0) ? 0 : v, w = G.w, ky = G.h / 150, n1 = N() - 1, Z = zones(S.m), val = series.map(d => at(d, t)), [a, te, rn, hu, uv] = val, cur = line.map(p => p.x);
  const txt = v => v == null ? '–' : (S.m === 4 ? v.toFixed(1) : zero(Math.round(v))) + CARDS[S.m].unit, night = dark > .5;
  put(E.big, H.t == null ? '–' : String(zero(Math.round(te))));
  val.forEach((v, j) => put(E.v[j], H[CARDS[j].key] == null ? '–' : (j === 4 ? Math.max(0, v).toFixed(1) : zero(Math.round(j === 1 ? v : Math.max(0, v)))) + CARDS[j].unit));
  put(E.when, `${H.day}, ${String(H.h).padStart(2, '0')}:00`); put(E.kind, H.past ? 'Measured' : 'Forecast');
  put(E.cond, { haze: night ? 'Hazy night' : 'Hazy', rain: H.past ? 'Rain' : 'Rain likely', storm: 'Very heavy rain', clear: night ? 'Dry night' : 'Dry' }[s]);
  [[E.arc0, a / 300, aqiColor(a)], [E.arc4, uv / 11, '#d5b3ff']].forEach(([e, v, col]) => { attr(e, 'stroke-dasharray', `${Math.min(100, Math.max(.01, v * 100)).toFixed(1)} 200`); css1(e, 'stroke', col); });
  const lo = Math.min(...series[1]), hi = Math.max(...series[1]);
  attr(E.tdot, 'cx', (8 + Math.min(1, Math.max(0, (te - lo) / (hi - lo || 1))) * 104).toFixed(1)); attr(E.water, 'transform', `translate(${((t * 9) % 60).toFixed(1)},${(46 - Math.max(0, hu) * .46).toFixed(1)})`);
  E.drop.forEach((e, j) => attr(e, 'opacity', (H.past ? .2 : .2 + .8 * Math.min(1, Math.max(0, rn / 20 - j))).toFixed(2)));
  // Wind direction is where it comes FROM; the arrow shows where it blows to. Turn the short way round between hours.
  const w0 = D.all[Math.floor(t)]?.wd ?? 0, w1 = D.all[Math.min(n1, Math.floor(t) + 1)]?.wd ?? w0; attr(E.arrow, 'transform', `rotate(${(w0 + ((w1 - w0 + 540) % 360 - 180) * (t % 1) + 180).toFixed(1)} 60 29)`);
  put(E.n[0], H.cat); put(E.n[1], `High ${Math.round(hi)}°, low ${Math.round(lo)}°`); put(E.n[2], H.past ? `${H.mm ?? '–'} mm fell` : `${H.mm ?? '–'} mm expected`); put(E.n[3], hu > 80 ? 'Damp' : hu > 40 ? 'Comfortable' : 'Dry');
  put(E.n[4], uv >= 11 ? 'Extreme' : uv >= 8 ? 'Very high' : uv >= 6 ? 'High' : uv >= 3 ? 'Moderate' : uv >= .05 ? 'Low' : 'None'); put(E.n[5], `From ${H.from}`);
  if (shaped) { // the line, its colours and its numbers only change with the measure, not while the dot moves
    let d = ''; for (let j = 0; j <= n1 * 6; j++) d += (j ? 'L' : 'M') + (j / n1 / 6 * 1000).toFixed(1) + ' ' + yOf(at(cur, j / 6)).toFixed(1);
    E.lines.forEach(e => e.setAttribute('d', d)); E.area.setAttribute('d', d + 'L1000 150L0 150Z');
    const cl = v => Math.min(150, Math.max(8, v)), off = v => Math.min(1, Math.max(0, yOf(v) / 150));
    E.bands.forEach((e, j) => { const top = cl(yOf(Z[j][1])), bot = cl(yOf(Z[j][0])); e.setAttribute('y', top); e.setAttribute('height', Math.max(0, bot - top)); const g = (Z.length - 1 - j) * 2; E.stops[g].setAttribute('offset', off(Z[j][1])); E.stops[g + 1].setAttribute('offset', off(Z[j][0])); });
    E.labs.forEach(e => { const j = +e.dataset.l; put(e, txt(D.all[j][CARDS[S.m].key])); css1(e, 'transform', `translate3d(${(j / n1 * w + (j && j === D.nowI ? 18 : 0)).toFixed(1)}px,${(yOf(cur[j]) * ky - (sml ? 26 : 38)).toFixed(1)}px,0)`); });
  }
  const z = Z.find(q => H[CARDS[S.m].key] <= q[1]), b1 = txt(H[CARDS[S.m].key]), b2 = `${String(H.h).padStart(2, '0')}:00${S.m === 0 ? ', ' + H.cat.toLowerCase() : z && S.m === 4 ? ', ' + z[3].toLowerCase() : S.m === 5 ? ' km/h' : ''}`;
  if (E.bs._t !== b2 || E.bb._t !== b1 || !G.bw) { put(E.bb, b1); put(E.bs, b2); G.bw = E.bub.offsetWidth; }
  const dx = t / n1 * w + OVER.x, y = yOf(at(cur, t)) * ky, bw = G.bw;
  css1(E.dot, 'transform', `translate3d(${dx.toFixed(1)}px,${y.toFixed(1)}px,0) scale(${GROW.x.toFixed(3)})`); css1(E.stem, 'transform', `translate3d(${dx.toFixed(1)}px,${y.toFixed(1)}px,0) scaleY(${((G.h - y) / G.h).toFixed(3)})`);
  const bx = Math.min(w - bw + 14, Math.max(-14, dx - bw / 2)), mid = bx + bw / 2;
  css1(E.bub, 'transform', `translate3d(${bx.toFixed(1)}px,${(y - (sml ? 44 : 54)).toFixed(1)}px,0)`);
  if (E.tip && !E.tip.hidden) { const tw = sml ? 236 : 270, x = Math.min(w - tw + 14, Math.max(-14, dx - 30)); E.tip.style.left = x + 'px'; E.tip.style.setProperty('--ax', Math.min(tw - 32, Math.max(16, dx - x - 8)) + 'px'); }
  E.labs.forEach(e => css1(e, 'opacity', Math.abs(+e.dataset.l / n1 * w - mid) < bw / 2 + 20 ? '0' : '1'));
  if (!hold) { const q = Math.round(tt); if (E.range._q !== q) { E.range._q = q; E.range.value = q; } }
}
const drops = Array.from({ length: 150 }, () => ({ x: Math.random(), y: Math.random(), z: .4 + Math.random() * .6 })); let rl = 0, was = false;
function rain(n) {
  const c = $('.wet'), on = (scene === 'rain' || scene === 'storm') && S.v === 0 && scroller.scrollTop < 520; if (!on && !was) return false;
  const W = root.clientWidth, H = scroller.clientHeight, R = Math.min(2, devicePixelRatio || 1), w = Math.round(W * R), h = Math.round(H * R); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext('2d'), dt = Math.min(50, n - (rl || n)) / 1000; rl = n; g.setTransform(R, 0, 0, R, 0, 0); g.clearRect(0, 0, W, H); was = on; if (!on) return false; g.lineCap = 'round';
  for (const [a, b] of [[.4, .6], [.6, .8], [.8, 1.01]]) { g.beginPath(); for (const d of drops) { if (d.z < a || d.z >= b) continue; d.y += dt * d.z * 1.5; if (d.y > 1.05) { d.y = -.05; d.x = Math.random(); } const x = d.x * W - d.y * 60, y = d.y * H; g.moveTo(x, y); g.lineTo(x - 5 * d.z, y + 26 * d.z); } g.strokeStyle = `rgba(214,232,255,${b * .4})`; g.lineWidth = b * 1.6; g.stroke(); }
  return !calm.matches;
}

(() => { const c = document.createElement('canvas'); c.width = c.height = 160; const g = c.getContext('2d'), d = g.createImageData(160, 160); for (let i = 0; i < d.data.length; i += 4) { d.data[i] = d.data[i + 1] = d.data[i + 2] = Math.random() * 255; d.data[i + 3] = 7; } g.putImageData(d, 0, 0); $('.grain').style.backgroundImage = `url(${c.toDataURL()})`; })();

/* ---------- input ---------- */
const places = {}; let turn = 0;
function to(v) {
  if (!D) return; if (v === S.v) { scroller.scrollTo({ top: 0, behavior: calm.matches ? 'auto' : 'smooth' }); return; } // tapping the open tab goes to the top, as on iPhone
  places[S.v] = scroller.scrollTop; const dir = v > S.v ? 1 : -1, id = ++turn; S.v = v; S.on = false; S.tip = -1; root.style.setProperty('--dir', dir); slide(v);
  $$('.nav button').forEach((b, i) => i === v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'));
  const show = () => { if (id !== turn) return; draw(); scroller.scrollTop = v ? 0 : places[0] || 0; view.classList.remove('out'); };
  if (calm.matches) return show(); view.classList.add('out'); setTimeout(show, 110);
}
/* The menu highlight stretches a little towards where it is going, then settles. */
let pillAt = 0;
function slide(v) {
  const p = $('.pill'), sml = small(), from = pillAt; pillAt = v; root.style.setProperty('--i', v); if (from === v || calm.matches) return;
  const s = 1 + Math.min(.22, Math.abs(v - from) * .08); p.animate([{ scale: '1 1' }, { scale: sml ? `${s} .94` : `.96 ${s}`, offset: .28 }, { scale: '1 1' }], { duration: 420, easing: 'ease-out' });
}
const endTips = () => { S.tip = -1; store.set('aw-tips', 'seen'); if (!store.get('aw-bot')) { bot.classList.add('hello'); setTimeout(() => bot.classList.remove('hello'), 7000); } };
root.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
  if (d.go) to(+d.go);
  else if (d.m) { S.m = +d.m; if (S.tip === 2) endTips(); sync(); }
  else if (d.set) { S[d.set] = d.set === 'rep' ? +d.val : d.val; if (d.set === 'l') { store.set('aw-lang', S.l); botLang(); } draw(false); if (d.set === 'rep') scroller.scrollTo({ top: 0, behavior: calm.matches ? 'auto' : 'smooth' }); else $(`[data-set="${d.set}"][data-val="${d.val}"]`)?.focus({ preventScroll: true }); }
  else if (d.act === 'play') { if (!S.on && tt > N() - 1.1) { tt = D.nowI; T1.set(.55); } else T1.set(.3); if (S.on) tt = Math.min(N() - 1, Math.round(tt + .2)); S.on = !S.on; if (S.tip >= 0) endTips(); sync(); }
  else if (d.act === 'help') { S.tip = 0; sync(); } else if (d.act === 'next') { S.tip++; sync(); } else if (d.act === 'skip') { endTips(); sync(); }
  else if (d.act === 'details') send('streamlit:setComponentValue', { value: { page: 'details', at: Date.now() }, dataType: 'json' });
});
// Keyboard and screen readers use the hidden slider; fingers and the mouse use the drag below.
root.addEventListener('input', e => { if (e.target.matches('.tl input')) { tt = +e.target.value; T1.set(.3); if (S.on) { S.on = false; sync(); } go(); } });
/* Dragging the dot: it follows the finger exactly, resists at the ends, and when let go carries on with the speed it had to the nearest hour. */
let drag = null;
const rubber = (d, size) => Math.sign(d) * (1 - 1 / (Math.abs(d) * .55 / size + 1)) * size;
function pull(x) {
  const n1 = N() - 1, r = drag.r, u = (x - r.left + drag.off) / r.width * n1, c = Math.min(n1, Math.max(0, u)), hour = Math.round(c); tt = c; OVER.to = rubber((u - c) / n1 * r.width, 60); OVER.set(.08); if (hour !== drag.hour) { drag.hour = hour; buzz(); }
  const now = performance.now(); drag.log.push([now, c]); while (drag.log.length > 2 && now - drag.log[0][0] > 90) drag.log.shift(); go();
}
function grab(e) {
  hold = true; drag.on = true; E.tl.classList.add('hold'); if (S.on) { S.on = false; sync(); } const at0 = drag.r.left + T1.x / (N() - 1) * drag.r.width, near = Math.abs(e.clientX - at0) < 34; drag.off = near ? at0 - drag.x0 : 0; T1.set(near ? .045 : .14); try { E.tl.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ } pull(e.clientX);
}
root.addEventListener('pointerdown', e => {
  const tl = e.target.closest('.tl'); if (!tl || e.button || e.target.closest('.tip') || !E?.tl) return;
  drag = { id: e.pointerId, x0: e.clientX, y0: e.clientY, r: tl.getBoundingClientRect(), log: [], hour: Math.round(tt), on: false, off: 0 }; if (e.pointerType === 'mouse') { e.preventDefault(); grab(e); }
});
root.addEventListener('pointermove', e => {
  if (!drag || e.pointerId !== drag.id) return; if (!drag.on) { if (Math.abs(e.clientX - drag.x0) < 5) return; grab(e); } else { if (T1.w < 100 && Math.abs(T1.x - tt) < .15) T1.set(.045); pull(e.clientX); }
});
function drop(e) {
  if (!drag || e.pointerId !== drag.id) return; const g = drag; drag = null; if (!g.on) { if (e.type === 'pointerup') { tt = Math.round(Math.min(N() - 1, Math.max(0, (e.clientX - g.r.left) / g.r.width * (N() - 1)))); T1.set(.38, .86); buzz(); if (S.on) S.on = false; sync(); } return; }
  hold = false; E.tl?.classList.remove('hold'); const [a, b] = [g.log[0], g.log.at(-1)], v = a && b && b[0] > a[0] && performance.now() - b[0] < 60 ? (b[1] - a[1]) / (b[0] - a[0]) * 1000 : 0; // hours per second
  tt = Math.round(Math.min(N() - 1, Math.max(0, tt + v * .12))); T1.v = v; T1.set(.38, .86); OVER.to = 0; OVER.set(.35, .8); if (S.tip === 0) { S.tip = 1; sync(); } go();
}
root.addEventListener('pointerup', drop); root.addEventListener('pointercancel', drop);
root.addEventListener('change', e => { if (e.target.dataset.sel === 'shap') { S.shap = +e.target.value; draw(false); $('#shap')?.focus({ preventScroll: true }); } });
root.addEventListener('pointermove', e => { if (e.pointerType !== 'mouse') return; const c = e.target.closest?.('.cards button'); if (c) { const b = c.getBoundingClientRect(); c.style.setProperty('--mx', e.clientX - b.left + 'px'); c.style.setProperty('--my', e.clientY - b.top + 'px'); } qx = e.clientX / innerWidth - .5; qy = e.clientY / innerHeight - .5; go(); });
new ResizeObserver(() => { if (small() !== wasSmall) { wasSmall = small(); const a = $('.al'); if (a) a.open = !wasSmall; if (D && !D.empty) sync(); } G = null; force = 1; go(); }).observe(root);
addEventListener('resize', () => { $$('.thumb').forEach(x => x.remove()); thumbs(false); });
scroller.addEventListener('scroll', () => { root.classList.toggle('deep', scroller.scrollTop > 6); if (was || scene === 'rain' || scene === 'storm') go(); }, { passive: true });

/* ---------- robot assistant ---------- */
// Questions go to Python (dashboard/app.py), which answers from the same payload.
const bot = document.getElementById('bot'), chat = bot.querySelector('.chat'), log = bot.querySelector('.log'), T = {
  en: { hi: c => `Hi! I answer questions about ${c}’s weather and air, using only the forecast on this page.`, ph: 'Type a question', send: 'Send', ai: 'AI, checked against the forecast numbers', rules: 'From the forecast, by fixed rules', slow: 'That took too long. Please try again in a minute.', none: 'There is no forecast yet, so I cannot answer. Please come back after the first run.', sub: 'Weather assistant' },
  ur: { hi: () => 'السلام علیکم! میں اسی صفحے کی پیش گوئی سے موسم اور ہوا کے بارے میں سوالوں کے جواب دیتا ہوں۔', ph: 'اپنا سوال لکھیں', send: 'بھیجیں', ai: 'مصنوعی ذہانت، پیش گوئی کے اعداد سے جانچا گیا', rules: 'پیش گوئی سے خودکار جواب', slow: 'جواب میں بہت دیر ہو گئی۔ براہِ کرم ایک منٹ بعد دوبارہ کوشش کریں۔', none: 'ابھی پیش گوئی موجود نہیں، اس لیے جواب نہیں دے سکتا۔', sub: 'موسم کا معاون' } };
let askId = '', askTimer = 0;
const isUr = x => /[\u0600-\u06ff]/.test(x);
function say(text, who, note = '') {
  const m = document.createElement('div'); m.className = 'msg ' + who; const p = document.createElement('p'); p.textContent = text; if (isUr(text)) { m.classList.add('ur'); m.dir = 'rtl'; m.lang = 'ur'; } m.append(p);
  if (note) { const n = document.createElement('small'); n.textContent = note; m.append(n); } log.append(m); log.scrollTo({ top: log.scrollHeight, behavior: calm.matches || log.childElementCount < 2 ? 'auto' : 'smooth' }); return m;
}
function botLang() {
  const t = T[S.l], ur = S.l === 'ur'; bot.querySelector('.sub').textContent = t.sub; bot.querySelector('.sub').classList.toggle('ur', ur);
  bot.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === S.l));
  const q = bot.querySelector('input'); q.placeholder = t.ph; q.dir = ur ? 'rtl' : 'auto'; q.classList.toggle('ur', ur); bot.querySelector('form').hidden = !X.canType;
  const c = bot.querySelector('.chips'); c.dir = ur ? 'rtl' : 'ltr'; c.classList.toggle('ur', ur); c.replaceChildren(...Object.entries(X.presets[S.l] || {}).map(([k, v]) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = v; b.onclick = () => ask(k, v); return b; }));
  if (!log.querySelector('.me')) { log.replaceChildren(); say(t.hi(D?.city || 'Islamabad'), 'it'); }
}
function ask(value, shown) {
  if (S.wait || !D) return; say(shown, 'me'); if (D.empty || !D.hours.length) return say(T[S.l].none, 'it');
  askId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`; S.wait = true; bot.classList.add('busy'); const w = document.createElement('div'); w.className = 'msg it wait'; w.innerHTML = '<span class="dots" aria-label="Thinking"><i></i><i></i><i></i></span>'; log.append(w); log.scrollTo({ top: log.scrollHeight, behavior: calm.matches ? 'auto' : 'smooth' });
  send('streamlit:setComponentValue', { value: { ask: value, id: askId, lang: S.l }, dataType: 'json' });
  clearTimeout(askTimer); askTimer = setTimeout(() => { if (S.wait) botReply({ text: T[S.l].slow, by: '' }); }, 60000);
}
function botReply(a) { S.wait = false; bot.classList.remove('busy'); log.querySelector('.wait')?.remove(); const t = T[a.lang === 'ur' ? 'ur' : 'en']; const m = say(a.text, 'it', a.by === 'AI' ? t.ai : a.by === 'rules' ? t.rules : ''); log.scrollTo({ top: Math.max(0, m.offsetTop - 60), behavior: calm.matches ? 'auto' : 'smooth' }); }
function openBot(on) { bot.classList.toggle('open', on); chat.inert = !on; chat.style.transform = ''; chat.classList.remove('drag'); const b = bot.querySelector('.robot'); b.setAttribute('aria-expanded', on); b.setAttribute('aria-label', on ? 'Close the assistant' : 'Ask the weather assistant'); bot.classList.remove('hello'); store.set('aw-bot', 'seen'); if (on && matchMedia('(hover:hover)').matches && X.canType) bot.querySelector('input').focus({ preventScroll: true }); }
function botReady() { bot.hidden = false; botLang(); if (!store.get('aw-bot') && S.tip < 0) setTimeout(() => { if (!bot.classList.contains('open')) bot.classList.add('hello'); setTimeout(() => bot.classList.remove('hello'), 7000); }, 1500); }
bot.querySelector('.robot').onclick = () => openBot(!bot.classList.contains('open'));
bot.querySelector('.shut').onclick = () => { openBot(false); bot.querySelector('.robot').focus(); };
bot.querySelectorAll('[data-lang]').forEach(b => { b.onclick = () => { S.l = b.dataset.lang; store.set('aw-lang', S.l); botLang(); if (S.v === 1) draw(false); }; });
bot.querySelector('form').onsubmit = e => { e.preventDefault(); const q = bot.querySelector('input'), v = q.value.trim(); if (v && !S.wait) { ask(v, v); q.value = ''; } };
bot.querySelector('.scrim').onclick = () => openBot(false);
/* On a phone the chat is a sheet: pull its top bar down to close it. A short pull springs back, a flick closes. */
(() => {
  const head = chat.querySelector('header'); let g = null;
  head.addEventListener('pointerdown', e => { if (e.pointerType === 'mouse' || e.target.closest('button')) return; g = { y: e.clientY, d: 0, log: [[performance.now(), 0]] }; head.setPointerCapture(e.pointerId); chat.classList.add('drag'); });
  head.addEventListener('pointermove', e => { if (!g) return; const d = e.clientY - g.y; g.d = d > 0 ? d : rubber(d, 60); g.log.push([performance.now(), d]); while (g.log.length > 2 && performance.now() - g.log[0][0] > 90) g.log.shift(); chat.style.transform = `translateY(${g.d}px)`; });
  const end = () => { if (!g) return; const a = g.log[0], b = g.log.at(-1), v = b[0] > a[0] ? (b[1] - a[1]) / (b[0] - a[0]) : 0, shut = g.d + v * 140 > 130; g = null; chat.classList.remove('drag'); if (shut) openBot(false); else chat.style.transform = ''; };
  head.addEventListener('pointerup', end); head.addEventListener('pointercancel', end);
})();
bot.addEventListener('keydown', e => { if (e.key === 'Escape') bot.querySelector('.shut').click(); });

/* ---------- Streamlit ---------- */
let seen = '';
addEventListener('message', e => {
  if (e.source !== window.parent || e.data?.type !== 'streamlit:render') return;
  const A = e.data.args || {}, p = A.payload; if (!p) return; const had = X.canType; X = { presets: A.presets || { en: {}, ur: {} }, canType: !!A.canType };
  if (A.answer && A.answer.id === askId && S.wait) { clearTimeout(askTimer); botReply(A.answer); }
  if (had !== X.canType && D) botLang(); const s = JSON.stringify(p); if (s === seen) return;
  const first = !D; seen = s; D = p;
  if (!D.empty) { D.all = [...(D.past || []), ...D.hours]; D.nowI = D.hours.length ? (D.past || []).length : 0; series = CARDS.map(c => fill(D.all.map(h => h[c.key]))); if (first) { tt = Math.min(D.nowI + (D.cur || 0), D.all.length - 1); T1.jump(tt); } tt = Math.min(tt, Math.max(0, N() - 1)); line = []; if (first && N() && !store.get('aw-tips')) S.tip = 0; }
  draw(first); if (first) { root.classList.add('ready'); botReady(); }
});
send('streamlit:componentReady', { apiVersion: 1 });
send('streamlit:setFrameHeight', { height: innerHeight || 800 });
// Ask for fresh data every 10 minutes while the page is open (the app caches reads for 5).
setInterval(() => { if (!document.hidden) send('streamlit:setComponentValue', { value: { refresh: Date.now() }, dataType: 'json' }); }, 600000);
