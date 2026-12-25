// 運気の女神 Lucky Girl Oracle ── Service Worker
// アプリシェル(HTML/アイコン)をキャッシュしてオフライン起動＆高速再表示。
// 画像生成API(Pollinations/Horde)など外部オリジンはSWを介さずネットワークへ通す。
const CACHE = 'lg-oracle-v39';
const FONT_CACHE = 'lg-fonts-v1';   // Google Fonts（更新頻度が低いので別枠で長期保持）

// アプリシェル: 起動に必須のものだけ。スプラッシュ(assets/splash)は
// iOS が起動時に直接読むためSWキャッシュ不要 → 初回インストールを軽くする。
const ASSETS = [
  './', './index.html', './local-run.html', './manifest.json',
  './assets/icons/icon-192.png?v=2',
  './assets/icons/icon-512.png?v=2',
  './assets/icons/icon-512-maskable.png?v=2',
  './assets/icons/apple-touch-icon.png?v=2',
  // 端末内生成の部品（オフライン時にも必要）。?v= は assets/ai/local-gen.js の AV とそろえる
  './assets/ai/local-gen.js?v=2026-11-21c',
  './assets/ai/local-gen-worker.js?v=2026-11-21c',
  './assets/ai/local-gen-run-worker.js?v=2026-11-21c',
  './assets/ai/local-gen-core.js?v=2026-11-21c',
  './assets/ai/models/yunet/face_detection_yunet_2023mar.onnx',   // 顔の検出（顔の描き直し用・232KB）
];

self.addEventListener('install', e => {
  self.skipWaiting();
  // 1件でも失敗すると addAll 全体が落ちるため個別に投入する
  e.waitUntil(
    caches.open(CACHE).then(c => Promise.all(
      ASSETS.map(u => c.add(u).catch(() => {}))
    ))
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== CACHE && k !== FONT_CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;

  let url;
  try { url = new URL(req.url); } catch (_) { return; }
  // Google Fonts: CSSは stale-while-revalidate、フォント本体(woff2)はURLが不変なのでキャッシュ優先。
  // 2回目以降の起動でフォント待ちが消え、オフラインでも明朝体・装飾体で表示できる。
  if (url.hostname === 'fonts.googleapis.com' || url.hostname === 'fonts.gstatic.com') {
    e.respondWith(caches.open(FONT_CACHE).then(async c => {
      const hit = await c.match(req);
      const refresh = () => fetch(req).then(res => {
        if (res && (res.ok || res.type === 'opaque')) c.put(req, res.clone()).catch(() => {});
        return res;
      });
      if (hit) {
        if (url.hostname === 'fonts.googleapis.com') refresh().catch(() => {});  // CSSだけ裏で更新
        return hit;
      }
      return refresh();
    }));
    return;
  }
  if (url.origin !== location.origin) return;   // その他の外部(生成API等)はブラウザ任せ

  // HTML/ナビゲーション: ネットワーク優先（更新を即反映）、失敗時にキャッシュ
  if (req.mode === 'navigate' || url.pathname.endsWith('.html')) {
    e.respondWith(
      fetch(req)
        .then(res => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match(req).then(r => r || caches.match('./index.html')))
    );
    return;
  }

  // AI超解像のモデル重みは本体側が IndexedDB に保存するので、SWでは二重に持たない
  //   （顔の検出モデル yunet は小さく、オフラインの端末内生成でも使うので SW で持つ）
  if (url.pathname.includes('/assets/ai/models/') && !url.pathname.includes('/yunet/') && !url.pathname.includes('/compact2x/')) return;

  // 端末内生成の実行部品（約29MB）は中身が変わらないのでキャッシュ優先。
  // 裏での再取得もしない（stale-while-revalidate だと毎回29MBを取り直してしまう）
  //   AI超解像のモデル（compact2x・1.2MB）も同じ扱い（中身を変える時はファイル名を変える）
  if (url.pathname.includes('/assets/ai/ort/') || url.pathname.includes('/compact2x/')) {
    e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(res => {
      if (res && res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {}); }
      return res;
    })));
    return;
  }

  // その他の同一オリジン資産: stale-while-revalidate
  //   → キャッシュがあれば即返して体感を最速に、裏で静かに最新へ更新する
  e.respondWith(
    caches.match(req).then(cached => {
      const network = fetch(req).then(res => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
        }
        return res;
      }).catch(() => cached);
      return cached || network;
    })
  );
});
