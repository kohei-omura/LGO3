// アプリ本体の自動テスト（Playwright）。リポジトリの直下で: npx http-server -p 8123 -c-1 . を動かしてから
//   node tools/tests/app.mjs [page|sr|view|full]   （引数なし = 全部）
import { createRequire } from 'module';
const { chromium } = createRequire(import.meta.url.startsWith('file:') ? '/' : import.meta.url)('playwright');
const URL_ = process.env.APP_URL || 'http://127.0.0.1:8123/index.html', OUT = process.env.OUT || '/tmp';
const only = process.argv[2]; let bad = 0;
const ok = (n, c, x = '') => { console.log(`${c ? '✅' : '❌'} ${n}${x ? '  ' + x : ''}`); if (!c) bad++; };
const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'] });
async function open(opt = {}) {
  const c = await b.newContext({ viewport: { width: 393, height: 852 }, ...opt });
  await c.route('**://*/**', r => r.request().url().startsWith('http://127.0.0.1') ? r.continue() : r.abort());   // 外部には一切つながない
  const p = await c.newPage(); p.errs = []; p.on('pageerror', e => p.errs.push(e.message));
  await p.goto(URL_); await p.waitForFunction(() => typeof currentDiv !== 'undefined' && currentDiv);
  await p.evaluate(() => { localStorage.setItem('lg_aisr', '1'); localStorage.setItem('lg_imgquality', 'hq'); });
  return p;
}
// 受信した画像として本番と同じ処理（表示 → AI仕上げ → 差し替え → 履歴）に流す
const feed = (p, o) => p.evaluate(async o => {
  let src = o.src;
  if (!src) { const c = document.createElement('canvas'); c.width = o.w; c.height = o.h; const x = c.getContext('2d'); const g = x.createLinearGradient(0, 0, o.w, o.h); g.addColorStop(0, '#204080'); g.addColorStop(1, '#f0a060'); x.fillStyle = g; x.fillRect(0, 0, o.w, o.h); x.fillStyle = '#fff'; x.beginPath(); x.arc(o.w / 2, o.h / 3, o.w / 5, 0, 7); x.fill(); src = c.toDataURL('image/png'); }
  const blob = await (await fetch(src)).blob(), pd = Object.assign(buildPrompt(currentDiv), { quality: o.q || 'hq', style: o.style || 'real' });
  isGenerating = true; finishWithImage(URL.createObjectURL(blob), 'テスト', pd, ++GEN_TOKEN);
}, o);
const srDone = (p, t) => p.waitForFunction(() => _lastImgInfo && (_lastImgInfo.srState === 'done' || _lastImgInfo.srState === 'failed'), null, { timeout: t, polling: 200 });

const T = {
  async page() {
    const p = await open();
    const plan = await p.evaluate(() => Object.fromEntries([['flux', 'real', 1024, 1536, 'hq'], ['fluxA', 'anime', 1024, 1536, 'hq'], ['bal', 'real', 1024, 1536, 'balanced'], ['local', 'real', 448, 640, 'hq'], ['big', 'real', 1365, 2048, 'hq'], ['fast', 'real', 768, 1152, 'fast'], ['done', 'real', 2048, 3072, 'hq']].map(([k, ...a]) => { const r = planAiSR(...a); return [k, r && [r.passes, +r.inScale.toFixed(2), r.target]]; })));
    ok('AI仕上げの計画（大きい画像は縮めずに1回・端末内生成は2回・高速と十分な大きさは無し）', JSON.stringify(plan) === '{"flux":[1,1,3072],"fluxA":[1,1,3072],"bal":[1,1,2304],"local":[2,1,3072],"big":[1,1,3072],"fast":null,"done":null}', JSON.stringify(plan));
    for (const w of [320, 375, 1280]) { await p.setViewportSize({ width: w, height: 800 }); ok(`幅${w}で横にはみ出さない`, await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)); }
    const s0 = await p.evaluate(() => document.querySelector('.header-title').style.getPropertyValue('--shine')); await p.waitForTimeout(500);
    ok('見出しの光が流れる', s0 !== await p.evaluate(() => document.querySelector('.header-title').style.getPropertyValue('--shine')));
    ok('テーマの着せ替え', await p.evaluate(() => { setTheme('jade'); const v = getComputedStyle(document.documentElement).getPropertyValue('--gold').trim(); setTheme('starry'); return v === '#b9f3a2'; }));
    ok('ページエラーなし', !p.errs.length, p.errs.join(' | '));
  },
  async sr() {
    const p = await open(); const reqs = []; p.on('request', r => reqs.push(r.url()));
    await feed(p, { w: 80, h: 120 });
    await p.waitForFunction(() => document.body.classList.contains('sr-busy'), null, { timeout: 15000 });
    await srDone(p, 150000); await p.waitForTimeout(800);
    const r = await p.evaluate(async () => { const i = _lastImgInfo, m = document.getElementById('mainImg'); await m.decode(); const h = (await loadHistory())[0]; const bm = h && h.full ? await createImageBitmap(h.full) : null;
      return { st: i.srState, w: m.naturalWidth, h: m.naturalHeight, hist: bm && [bm.width, bm.height], busy: document.body.classList.contains('sr-busy'), mark: localStorage.getItem(SR_RUN_KEY), tens: tf.memory().numTensors, before: !!_srBefore && _srBefore.url === m.src, badge: document.getElementById('qualityBadge').textContent }; });
    ok('AI仕上げ → 表示・履歴とも 2048×3072 に差し替え', r.st === 'done' && r.w === 2048 && r.h === 3072 && r.hist && r.hist[1] === 3072, JSON.stringify(r));
    ok('終わったら後片付け（印・GPUメモリ・背景の停止）', !r.busy && !r.mark && r.tens === 0);
    ok('仕上げ前の画像を見比べ用に持つ', r.before);
    ok('旧モデルを読みに行かない', !reqs.some(u => /realesrgan|realcugan|upscaler\.min/.test(u)) && reqs.some(u => /compact2x\/photo\.bin/.test(u)));
    // モデルが読めない時は、通常の拡大で必ず仕上がる
    await p.route('**/compact2x/**', r => r.abort()); await feed(p, { w: 80, h: 120 }); await p.waitForFunction(() => _lastImgInfo.srState === 'failed', null, { timeout: 60000 }); await p.waitForTimeout(500);
    ok('AIが使えない時は通常の拡大で仕上げる', await p.evaluate(async () => { const m = document.getElementById('mainImg'); await m.decode(); return m.naturalHeight === 2304; }));
    ok('ページエラーなし', !p.errs.length, p.errs.join(' | '));
  },
  async view() {
    const p = await open({ hasTouch: true, isMobile: true, deviceScaleFactor: 3 }), cdp = await p.context().newCDPSession(p);
    await p.evaluate(() => localStorage.setItem('lg_aisr', '0'));
    await feed(p, { w: 800, h: 1200 }); await p.waitForFunction(() => document.getElementById('mainImg').classList.contains('loaded')); await p.waitForTimeout(900);
    const z = () => p.evaluate(() => { const r = document.getElementById('zoomImg').getBoundingClientRect(); return { open: document.getElementById('zoomView').classList.contains('open'), s: _zoom.s, fit: _zoom.fit, x: r.left, y: r.top, w: r.width, h: r.height, W: innerWidth, H: innerHeight, info: document.getElementById('zoomInfo').textContent }; });
    await p.locator('.zoom-hint').tap(); await p.waitForTimeout(400); let a = await z();
    ok('虫眼鏡で全画面・全体が収まる', a.open && a.w <= a.W + 1 && a.h <= a.H + 1 && Math.abs(a.x * 2 + a.w - a.W) < 1, a.info);
    await p.touchscreen.tap(120, 300); await p.waitForTimeout(80); await p.touchscreen.tap(120, 300); await p.waitForTimeout(100); let d = await z();
    ok('ダブルタップで拡大', d.s > a.s * 1.5, d.info);
    const t = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
    const under = (o, x, y) => [(x - o.x) / o.w, (y - o.y) / o.h];
    await t('touchStart', [[150, 400], [250, 400]]); for (let i = 1; i <= 8; i++) await t('touchMove', [[150 - i * 4, 400], [250 + i * 4, 400]]); let e = await z(); await t('touchEnd', []);
    const u0 = under(d, 200, 400), u1 = under(e, 200, 400);
    ok('ピンチで拡大し、指の間の場所がずれない', e.s > d.s * 1.4 && Math.hypot(u0[0] - u1[0], u0[1] - u1[1]) < .02, e.info);
    for (let k = 0; k < 8; k++) { await t('touchStart', [[60, 200]]); for (let i = 1; i <= 8; i++) await t('touchMove', [[60 + i * 38, 200 + i * 70]]); await t('touchEnd', []); } let f = await z();
    ok('ドラッグで動かしても画面の外に逃げない', Math.abs(f.x) < 1 && Math.abs(f.y) < 1);
    await p.evaluate(() => zoomFit()); await p.screenshot({ path: OUT + '/zoom_fit.png' });
    await p.locator('.zoom-close').tap(); await p.waitForTimeout(500); ok('速くなぞった直後でも✕で閉じる（後ろのボタンは押されない）', !(await z()).open && !await p.evaluate(() => document.getElementById('settingsPanel').classList.contains('open')) && !await p.evaluate(() => document.body.classList.contains('zoom-open')));
    // AI仕上げ前との見比べ・見ている間の差し替え
    const cmp = await p.evaluate(async () => { const m = document.getElementById('mainImg'), mk = async (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; c.getContext('2d').fillRect(0, 0, w, h); return new Promise(r => c.toBlob(r)); };
      openZoom(m.src, true); await new Promise(r => setTimeout(r, 300)); const no = document.getElementById('zoomCompare').style.display; zoomAt(_zoom.fit * 2, 200, 400); const c0 = (200 - _zoom.x) / (_zoom.w * _zoom.s);
      const u = URL.createObjectURL(await mk(1600, 2400)); setSrBefore(u, await mk(400, 600)); zoomSwap(u); await new Promise(r => setTimeout(r, 400));
      return { no, yes: document.getElementById('zoomCompare').style.display, w: _zoom.w, rel: _zoom.s / _zoom.fit, dx: Math.abs((200 - _zoom.x) / (_zoom.w * _zoom.s) - c0) }; });
    ok('見ている間にAIの仕上げが終わったら、同じ位置のまま差し替え・見比べボタンが出る', cmp.no === 'none' && cmp.yes === '' && cmp.w === 1600 && Math.abs(cmp.rel - 2) < .01 && cmp.dx < .01, JSON.stringify(cmp));
    const bx = await p.locator('#zoomCompare').boundingBox(); await p.mouse.move(bx.x + 20, bx.y + 20); await p.mouse.down(); const on = await p.locator('#zoomBefore').isVisible(); await p.mouse.up();
    ok('押している間だけ仕上げ前が出る', on && !await p.locator('#zoomBefore').isVisible());
    await p.keyboard.press('Escape'); ok('Escで閉じる', !(await z()).open);
    await p.evaluate(async () => { renderHistory(); }); await p.waitForTimeout(600); await p.evaluate(() => { document.querySelector('.hist-item').click(); }); await p.waitForTimeout(500);
    await p.locator('#modalImg').tap(); await p.waitForTimeout(400); const h = await z(); await p.keyboard.press('Escape');
    ok('履歴の画像も全画面に・Escは手前だけ閉じる', h.open && !(await z()).open && await p.evaluate(() => document.getElementById('histModal').classList.contains('open')));
    ok('ページエラーなし', !p.errs.length, p.errs.join(' | '));
  },
  // 本番と同じ大きさ（1024×1536 → 2048×3072）を、ブラウザの切り分け・合成・仕上げ・符号化まで通す。
  //   PC の CPU 描画では AI の計算が終わらないので、計算だけ「最近傍で2倍」に置き換える（AI の計算は元モデルとの一致を別に確認）
  async full() {
    const p = await open();
    await p.evaluate(() => { const ls = document.createElement('script'); ls.src = 'assets/ai/compact-upscaler.js'; return new Promise(r => { ls.onload = r; document.head.appendChild(ls); }); });
    const r = await p.evaluate(async () => {
      CompactUpscaler.prototype._net = x => tf.depthToSpace(tf.tile(x, [1, 1, 1, 4]), 2); SR_SHARPEN.real = 1e-9;
      const c = document.createElement('canvas'); c.width = 1024; c.height = 1536; const x = c.getContext('2d'), im = x.createImageData(1024, 1536);
      for (let y = 0, i = 0; y < 1536; y++) for (let q = 0; q < 1024; q++, i += 4) { im.data[i] = q >> 2; im.data[i + 1] = y / 6; im.data[i + 2] = (q * 7 + y * 13) & 255; im.data[i + 3] = 255; }
      x.putImageData(im, 0, 0); const pr = []; const o = await aiUpscaleCanvas(c, planAiSR('real', 1024, 1536, 'hq'), { onProgress: v => pr.push(v) });
      const d = o.getContext('2d').getImageData(0, 0, o.width, o.height).data; let bad = 0;
      for (let y = 0; y < 3072; y++) for (let q = 0; q < 2048; q++) { const a = (y * 2048 + q) * 4, b = ((y >> 1) * 1024 + (q >> 1)) * 4; if (Math.abs(d[a] - im.data[b]) > 1 || Math.abs(d[a + 1] - im.data[b + 1]) > 1 || Math.abs(d[a + 2] - im.data[b + 2]) > 1) bad++; }
      const bl = await new Promise(r => o.toBlob(r, 'image/jpeg', .95)); AI_SR.release();
      return { w: o.width, h: o.height, bad, mono: pr.every((v, i) => !i || v >= pr[i - 1]) && pr.at(-1) === 100, kb: bl.size >> 10 };
    });
    ok('本番の大きさで、全画素が正しい場所に並ぶ・進み具合が逆戻りしない', r.w === 2048 && r.h === 3072 && !r.bad && r.mono && r.kb > 100 && !p.errs.length, JSON.stringify(r));
  },
};
for (const k of only ? [only] : ['page', 'sr', 'view', 'full']) { try { await T[k](); } catch (e) { ok(k + ' が途中で止まった', false, String(e.message || e).slice(0, 400)); } }
await b.close(); process.exit(bad ? 1 : 0);
