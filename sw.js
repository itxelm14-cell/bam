/* BAM offline support: newest version when online, last saved version when not. */
const CACHE = 'bam-app-v1';
const FILES = ['./', 'manifest.webmanifest', 'archivo.woff2'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  // only clear BAM's own old caches: other apps share this github.io address
  e.waitUntil(caches.keys()
    .then(ks => Promise.all(ks.filter(k => k.startsWith('bam-app-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(r => {
    if (r.ok) { const copy = r.clone(); e.waitUntil(caches.open(CACHE).then(c => c.put(e.request, copy))); }
    return r;
  }).catch(() => caches.open(CACHE).then(async c =>
    (await c.match(e.request, { ignoreSearch: true })) ||
    (e.request.mode === 'navigate' ? c.match('./') : null) || Response.error())));
});
