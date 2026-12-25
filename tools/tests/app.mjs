// アプリ本体の自動テスト（Playwright）。リポジトリの直下で: npx http-server -p 8123 -c-1 . を動かしてから
//   node tools/tests/app.mjs [page|fortune|prompt|sr|resume|move|view|full]   （引数なし = 全部）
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
  // 占いと運気カレンダー
  async fortune() {
    const p = await open({ timezoneId: 'Asia/Tokyo' });
    const r = await p.evaluate(() => { const D = (y, m, d, h = 12) => new Date(y, m - 1, d, h); return {
      m: [[2024, 2, 10], [2025, 2, 10], [2026, 2, 10], [2027, 2, 10]].map(a => getMonthBoard(D(...a))), leap: [D(2031, 12, 19), D(2031, 12, 20), D(2032, 1, 19)].map(d => getDayKyusei(d).name),
      birth: [BIRTH_KYUSEI, BIRTH_MONTH_KYUSEI, BIRTH_ELEM.stem, BIRTH_TENCHUSATSU, BIRTH_ASC.name].join(), moon: getMoonSign(new Date(Date.UTC(2026, 11, 24, 1, 28))).lon,
      lucky: new Set(Array.from({ length: 30 }, (_, i) => getLuckyColor(D(2027, 1, i + 1)).colors[0].hex)).size, why: Array.from({ length: 10 }, (_, i) => getLuckyColor(D(2027, 1, i + 1)).why).every(w => w && !/undefined/.test(w)) }; });
    ok('月盤: 2024年2月=五黄・2025年2月=二黒・2026年2月=八白・2027年2月=五黄', r.m.join() === '五黄土星,二黒土星,八白土星,五黄土星', r.m.join());
    ok('日盤の閏: 甲午から陽遁七赤 → 30日後の甲子で一白', r.leap[1] === '七赤金星' && r.leap[2] === '一白水星', r.leap.join());
    ok('生まれの星は変わっていない', r.birth === '七赤金星,六白金星,乙,戌・亥,牡牛座', r.birth);
    ok('月の位置: 2026-12-24 10:28 の満月で太陽の正反対（92.2°前後）', Math.abs(r.moon - 92.2) < .25, r.moon + '°');
    ok('ラッキーカラーは日によって変わる・理由が付く', r.lucky >= 4 && r.why, `30日で${r.lucky}色`);
    ok('タロット22枚すべてに日本語のひとことがある', await p.evaluate(() => TAROT.length === 22 && TAROT.every(t => TAROT_JA[t.n]) && !/girl/.test(document.getElementById('divGrid').textContent)));
    await p.locator('#calCard').scrollIntoViewIfNeeded(); await p.waitForSelector('.cal-day');
    const c = await p.evaluate(() => { const n = currentDiv.now, y = n.getFullYear(), m = n.getMonth(), t0 = performance.now(); _calMemo.clear(); const f = monthFortune(y, m), ms = performance.now() - t0;
      const all = f.days.map(x => { const d = new Date(y, m, x.d, 12); return calcScore(getRokuyo(d), getMoonPhase(ASTRO.moonAge(d)), getDayPillar(d), d); });
      return { ms: Math.round(ms), same: f.days.every((x, i) => x.score === all[i]), topOk: f.top[0].score === Math.max(...all) && f.top.every((t, i) => !i || t.score <= f.top[i - 1].score), cells: document.querySelectorAll('.cal-day').length === f.days.length, now: document.querySelector('.cal-day.now b').textContent == n.getDate(), txt: [hoursText([6, 8, 14]), hoursText(CAL_HOURS), hoursText([22])].join('/') }; });
    ok('点数は今日の運気と同じ計算・上位5日が点数順', c.same && c.topOk && c.cells && c.now, `1か月分 ${c.ms}ms`);
    ok('時間のまとめ方', c.txt === '5〜9時・13〜15時/一日を通して同じ/21〜23時', c.txt);
    for (let i = 0; i < 3; i++) await p.locator('.cal-nav button').last().click();
    await p.locator('.cal-row').first().click(); const mv = await p.evaluate(() => ({ t: document.getElementById('calTitle').textContent, on: document.querySelectorAll('.cal-day.on').length, det: document.querySelector('.cal-detail').textContent }));
    ok('月を送る・順位を押すとその日の詳しい内容', mv.on === 1 && /今月1位/.test(mv.det) && !/undefined|NaN/.test(mv.det), mv.t);
    for (const w of [320, 375]) { await p.setViewportSize({ width: w, height: 800 }); ok(`カレンダーが幅${w}に収まる`, await p.evaluate(() => { const c = document.getElementById('calCard').getBoundingClientRect(); return document.documentElement.scrollWidth <= innerWidth && [...document.querySelectorAll('#calCard *')].every(e => e.getBoundingClientRect().right <= c.right + 1); })); }
    ok('ページエラーなし', !p.errs.length, p.errs.join(' | '));
  },
  // 占い → 指示文
  async prompt() {
    const p = await open({ timezoneId: 'Asia/Tokyo' });
    const r = await p.evaluate(() => { const RD = Date, o = [], st0 = currentStyle;
      for (let i = 0; i < 400; i++) { const t = new RD(2027, 0, 1 + i, 12).getTime(); window.Date = class extends RD { constructor(...a) { if (a.length) super(...a); else super(t); } static now() { return t; } };
        const d = computeToday(); for (const st of ['real', 'anime']) { currentStyle = st; const q = buildPrompt(d); o.push({ p: q.prompt, l: q.localPrompt, why: q.why, moon: d.moon.name, lucky: d.luckyColors[0].name, url: decodeURIComponent(buildPollinUrl(q, 1, 'free')).includes(q.prompt), flux: buildFluxPrompt(q) === q.prompt }); } }
      window.Date = RD; currentStyle = st0; return o; });
    const T = s => [/morning|sunrise|dawn/, /afternoon|midday/, /golden hour|sunset|evening|dusk/, /at night|starry|moonless/].filter(x => x.test(s.toLowerCase())).length;
    ok('400日×2画風: 時間帯は1枚に1つだけ', r.every(x => T(x.p) === 1));
    ok('目は開いている・20代後半の大人・服を着ている', r.every(x => /eyes open/.test(x.p) && !/closed/.test(x.p) && /late twenties/.test(x.p) && /fully clothed/i.test(x.p) && /stand on the ground with .+ around her feet/.test(x.p)));
    ok('欠けや undefined がない・900字に収まり末尾まで届く', r.every(x => !/undefined|null|\{|  |\.\.|, ,/.test(x.p + x.l) && x.p.length <= 900 && x.url && x.flux), `最長 ${Math.max(...r.map(x => x.p.length))}字`);
    ok('10の占いすべてに「絵のどこに出るか」がある', r.every(x => x.why.length === 10 && x.why.every(w => w.every(Boolean))));
    const c = await p.evaluate(() => { const go = t => { document.getElementById('customInput').value = t; const q = buildPrompt(currentDiv); return q.prompt; }; const o = { a: go('赤いドレス、海辺、夕日'), b: go('紫陽花'), c: go('猫と一緒、金髪'), d: go('blue kimono, night city'), e: go('流しそうめん') }; go(''); return o; });
    ok('追加リクエストが占いより優先される（服・場所・時間がぶつからない）', /red dress/.test(c.a) && /seaside/.test(c.a) && /sunset/.test(c.a) && T(c.a) === 1 && !/She wears/.test(c.a), c.a.slice(0, 230));
    ok('「紫陽花」の紫を色と間違えない・髪色も反映', /hydrangeas/.test(c.b) && !/purple/.test(c.b) && /cat/.test(c.c) && /blonde/.test(c.c) && !/dark hair|black hair/.test(c.c));
    ok('英語はそのまま・訳せない語も捨てない', /blue kimono, night city/.test(c.d) && !/She wears/.test(c.d) && /流しそうめん/.test(c.e));
    const sh = await p.evaluate(() => { const o = {}, st = currentStyle; for (const s of ['real', 'anime']) { currentStyle = s; for (const t of ['', '赤いドレス、海辺', '着物', '黒いブーツ', 'red dress, white sneakers']) { document.getElementById('customInput').value = t; o[s + t] = buildPrompt(currentDiv).prompt; } } document.getElementById('customInput').value = ''; currentStyle = st; return o; });
    ok('服をリクエストしても靴の指定が残る（足元が切れにくい）・靴のリクエストとぶつからない', ['real', 'anime'].every(s => /boots|heels|zori/.test(sh[s]) && /elegant heels/.test(sh[s + '赤いドレス、海辺']) && /zori/.test(sh[s + '着物']) && /black boots/.test(sh[s + '黒いブーツ']) && !/leather boots|heels|zori/.test(sh[s + '黒いブーツ']) && !/leather boots|heels|zori/.test(sh[s + 'red dress, white sneakers'])) && Object.values(sh).every(x => !/ ,|, and|wears and|\{/.test(x)));
    const u = await p.evaluate(() => ({ n: document.querySelectorAll('#whyList div').length, t: document.getElementById('promptText').textContent === currentPromptData.prompt, tag: tagPromptOf(currentPromptData) === currentPromptData.localPrompt }));
    ok('画面に「込めた運気」10行と指示文が出る', u.n === 10 && u.t && u.tag);
    for (const w of [320, 375]) { await p.setViewportSize({ width: w, height: 800 }); ok(`幅${w}に収まる`, await p.evaluate(() => { document.querySelector('.prompt-more').open = true; return document.documentElement.scrollWidth <= innerWidth; })); }
    // 開き直しても、その画像の指示文と「込めた運気」が出る
    const saved = await p.evaluate(async () => { const c = document.createElement('canvas'); c.width = 64; c.height = 96; c.getContext('2d').fillRect(0, 0, 64, 96); const q = buildPrompt(currentDiv); saveToHistory(q, c.toDataURL(), null, null); await new Promise(r => setTimeout(r, 500)); return [q.prompt, JSON.stringify(q.why), q.localFacePrompt]; });
    await p.reload(); await p.waitForFunction(() => _lastPromptData);
    ok('開き直しても同じ内容で作れる', await p.evaluate(s => document.getElementById('promptText').textContent === s[0] && JSON.stringify(_lastPromptData.why) === s[1] && _lastPromptData.localFacePrompt === s[2], saved));
    ok('ページエラーなし', !p.errs.length, p.errs.join(' | '));
  },
  // 入れ直し（引き継ぎ）: 別々の保存場所＝古いアプリと、空の新しいアプリ
  async move() {
    const perm = { permissions: ['clipboard-read', 'clipboard-write'] }, fs = await import('fs');
    const a = await open(perm); const FULL = 300000;
    await a.evaluate(async n => { await loadHistory(); for (const [k, v] of Object.entries({ lg_hftoken: 'hf_TESTtesttesttesttest12', lg_pollinkey: 'sk_TEST🔑', lg_theme: 'jade', lg_glass: 'clear', lg_pending: '{"x":1}', lg_local_run: '{"phase":"face"}', lg_local: 'always', other_app: 'x' })) localStorage.setItem(k, v);
      for (let i = 0; i < 3; i++) { const u = new Uint8Array(n).fill(i + 1); saveToHistory(Object.assign(buildPrompt(currentDiv), { theme: 'テスト' + i }), 'data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA=', null, i ? new Blob([u], { type: 'image/jpeg' }) : null); await new Promise(r => setTimeout(r, 30)); }
      saveToHistory(buildPrompt(currentDiv), 'https://example.com/i?a=1&key=sk_SECRET', null, null); await new Promise(r => setTimeout(r, 600)); _histCache[1].fav = true; }, FULL);
    ok('使っているアプリには案内を出さない', !(await a.locator('#movebar').innerText()).trim());
    await a.evaluate(() => { Object.defineProperty(navigator, 'canShare', { value: () => false, configurable: true }); document.getElementById('settingsPanel').classList.add('open'); });
    const [dl] = await Promise.all([a.waitForEvent('download'), a.locator('#moveSection .move-btn').nth(0).click()]);
    const path = `${OUT}/move_test.lgo`; await dl.saveAs(path); const raw = fs.readFileSync(path);
    ok('履歴ファイルに APIキーが入らない', !/sk_|hf_TEST/.test(raw.toString('latin1')), `${dl.suggestedFilename()} ${raw.length}バイト`);
    await a.locator('#moveSection .move-btn').nth(1).click(); await a.waitForTimeout(400); const code = await a.evaluate(() => navigator.clipboard.readText());
    ok('コードの頭が付く', code.startsWith('LGO3-MOVE1:'));
    const n = await open(perm); await n.evaluate(() => localStorage.clear()); await n.reload(); await n.waitForSelector('.move-card');
    ok('空の新しいアプリには案内が出る', /前のアプリから引き継ぎますか/.test(await n.locator('#movebar').innerText())); await n.screenshot({ path: `${OUT}/move_new.png` });
    await n.evaluate(() => navigator.clipboard.writeText('ただの文章')); await n.locator('.move-btn.main').first().click(); await n.waitForTimeout(300);
    ok('違う文字を貼っても壊れず、貼り付け欄が出る', await n.locator('#movebar_ta').isVisible() && await n.evaluate(() => !localStorage.getItem('lg_hftoken')));
    await n.evaluate(t => navigator.clipboard.writeText(t), code); await Promise.all([n.waitForNavigation(), n.locator('.move-btn.main').first().click()]); await n.waitForSelector('.move-card');
    const st = await n.evaluate(async () => ({ t: localStorage.getItem('lg_hftoken'), p: localStorage.getItem('lg_pollinkey'), th: localStorage.getItem('lg_theme'), bad: ['lg_pending', 'lg_local_run', 'lg_local', 'other_app'].filter(k => localStorage.getItem(k)), clip: await navigator.clipboard.readText() }));
    ok('キーと設定が戻る', st.t === 'hf_TESTtesttesttesttest12' && st.p === 'sk_TEST🔑' && st.th === 'jade');
    ok('途中の作業・強制終了の記録・別アプリの値は運ばない', !st.bad.length, st.bad.join()); ok('引き継いだらクリップボードを空にする', st.clip === '');
    ok('続けて履歴の案内が出る', /履歴も戻しますか/.test(await n.locator('#movebar').innerText()));
    const load = async f => { const [fc] = await Promise.all([n.waitForEvent('filechooser'), n.evaluate(() => pickHistoryFile())]); await fc.setFiles(f); await n.waitForTimeout(900); };
    fs.writeFileSync(`${OUT}/move_bad.lgo`, 'こわれたファイルです'); await load(`${OUT}/move_bad.lgo`); fs.writeFileSync(`${OUT}/move_cut.lgo`, raw.subarray(0, raw.length - 1000)); await load(`${OUT}/move_cut.lgo`);
    ok('違うファイル・途中で切れたファイルは入れない', await n.evaluate(() => _histCache.length) === 0);
    await load(path); await n.reload(); await n.waitForFunction(() => _histCache && _histCache.length);
    const h = await n.evaluate(async () => { const o = []; for (const r of _histCache) o.push([r.theme, r.fav ? 1 : 0, r.full ? r.full.size : 0, r.full ? new Uint8Array(await r.full.slice(-1).arrayBuffer())[0] : 0, Array.isArray(r.why) ? r.why.length : 0]); return o; });
    ok('履歴・★・高画質の画像・込めた運気が元どおり（並び順も）', JSON.stringify(h.slice(1)) === JSON.stringify([['テスト2', 1, FULL, 3, 10], ['テスト1', 0, FULL, 2, 10], ['テスト0', 0, 0, 0, 10]]), JSON.stringify(h.slice(1)));
    await load(path); ok('同じファイルを2回読んでも増えない・案内は消える', await n.evaluate(() => _histCache.length) === 4 && !(await n.locator('#movebar').innerText()).trim());
    await n.evaluate(() => document.getElementById('settingsPanel').classList.add('open')); for (const w of [320, 375]) { await n.setViewportSize({ width: w, height: 800 }); ok(`引き継ぎの設定が幅${w}に収まる`, await n.evaluate(() => document.documentElement.scrollWidth <= innerWidth)); }
    await n.locator('#moveSection').screenshot({ path: `${OUT}/move_set.png` });
    ok('ページエラーなし', !a.errs.length && !n.errs.length, [...a.errs, ...n.errs].join(' | '));
  },
  // AI仕上げの途中で終わった時
  //   再読み込みでは「画面を離れた」と記録されてしまうので、印は次のページが動き出す前に書き込む（本物の強制終了は何も記録できない）
  async resume() {
    const p = await open(); await p.addInitScript(() => { const v = localStorage.getItem('t_mark'); if (v) { localStorage.removeItem('t_mark'); localStorage.setItem('lg_sr_run', v); } });
    const seed = m => p.evaluate(async m => { localStorage.setItem('lg_sr_engine', '2x'); localStorage.setItem('lg_aisr', '1'); await loadHistory();
      const c = document.createElement('canvas'); c.width = 64; c.height = 96; const x = c.getContext('2d'); x.fillStyle = '#c86'; x.fillRect(0, 0, 64, 96); const b = await new Promise(r => c.toBlob(r, 'image/jpeg', .9));
      const id = saveToHistory(Object.assign(buildPrompt(currentDiv), { style: 'real', prompt: '' }), c.toDataURL(), null, b); await new Promise(r => setTimeout(r, 500)); localStorage.setItem('t_mark', JSON.stringify({ id, ...m })); return id; }, m);
    const state = () => p.evaluate(() => ({ on: getAiSrEnabled(), mark: localStorage.getItem(SR_RUN_KEY) }));
    const boot = async () => { await p.reload(); await p.waitForFunction(() => currentDiv); };
    const id = await seed({ n: 0, hidden: true }); await boot();
    ok('離れている間に終わっただけなら、AI超解像はONのまま', (await state()).on);
    await p.waitForFunction(id => { const h = histFind(id); return h && h.full && h.full.size > 20000 && !_srAbort; }, id, { timeout: 150000 }); await p.waitForTimeout(800);
    const r = await p.evaluate(async id => { const h = histFind(id), b = await createImageBitmap(h.full), m = document.getElementById('mainImg'); await m.decode(); return [b.height, m.naturalHeight]; }, id);
    ok('開き直すと続きから仕上がり、履歴も表示も 3072 に', r[0] === 3072 && r[1] === 3072 && !(await state()).mark, r.join());
    await p.route('**/compact2x/**', r => r.abort());
    await seed({ n: 0, hidden: false }); await boot(); ok('強制終了1回目はONのまま続きをやり直す', (await state()).on && await p.evaluate(() => !!_srResume && _srResume.n === 1));
    await p.waitForTimeout(3000); await seed({ n: 1, hidden: false }); await boot(); ok('続けて2回目はOFFにする', !(await state()).on);
    await p.evaluate(() => { localStorage.removeItem('lg_sr_engine'); }); await boot(); ok('仕組みを新しくした時、OFFになっていたらONに戻す（一度だけ）', (await state()).on);
    await p.evaluate(() => setAiSrEnabled(false)); await boot(); ok('そのあと自分でOFFにしたら、OFFのまま', !(await state()).on);
    // 端末内生成: 離れている間に終わったら数えない
    await p.evaluate(() => { lsSet('lg_local_appver', LOCAL_GEN.version); localStorage.setItem('lg_local_run', JSON.stringify({ t: Date.now(), phase: 'face', hidden: true })); }); await boot();
    ok('端末内生成も、離れている間の中断では設定を変えない', await p.evaluate(() => getLocalFace() && !localCrashCount() && !lsGet(LOCAL_RETRY_KEY)));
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
for (const k of only ? [only] : ['page', 'fortune', 'prompt', 'sr', 'resume', 'move', 'view', 'full']) { try { await T[k](); } catch (e) { ok(k + ' が途中で止まった', false, String(e.message || e).slice(0, 400)); } }
await b.close(); process.exit(bad ? 1 : 0);
