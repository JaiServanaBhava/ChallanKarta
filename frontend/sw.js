/* ChallanKarta PWA Service Worker */
const CACHE_NAME = 'challankarta-v1';
const APP_SHELL = [
  '/dashboard',
  '/capture',
  '/vehicle',
  '/sos',
  '/petrofill',
  '/radar',
  '/citizen',
  '/login',
  '/assets/styles.css',
  '/assets/common.js',
  '/assets/govbar.js',
  '/assets/i18n.js',
  '/assets/bg3d.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL).catch(() => {})).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (url.pathname.startsWith('/api/') || url.pathname.startsWith('/ws/') || event.request.method !== 'GET') {
    return;
  }
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
