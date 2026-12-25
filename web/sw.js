// Cho phép dùng trang khi mất mạng: luôn lấy bản mới trước, mất mạng mới dùng bản đã lưu.
const CACHE = 'pcb-v5';

// WebAssembly chỉ chạy đa luồng khi trang có hai header dưới. GitHub Pages không cho đặt header,
// nên từ lần mở thứ hai service worker tự thêm vào.
const isolate = r => {
  if (r.status !== 200 || r.headers.has('Cross-Origin-Embedder-Policy')) return r;
  const headers = new Headers(r.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(r.body, { status: 200, headers });
};

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(fetch(e.request).then(r => {
    if (r.status === 200) { const copy = r.clone(); e.waitUntil(caches.open(CACHE).then(c => c.put(e.request, copy))); }
    return isolate(r);
  }).catch(async () => isolate((await caches.match(e.request, { ignoreSearch: true })) || Response.error())));
});
