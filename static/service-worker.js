const CACHE_NAME = 'agrismart-shell-v2';
const APP_SHELL = [
    '/static/css/style.css',
    '/static/js/main.js?v=4',
    '/static/icon-192.png',
    '/static/icon-512.png',
    '/static/offline.html'
];

self.addEventListener('install', function (event) {
    event.waitUntil(
        caches.open(CACHE_NAME).then(function (cache) {
            return cache.addAll(APP_SHELL);
        }).then(function () {
            return self.skipWaiting();
        })
    );
});

self.addEventListener('activate', function (event) {
    event.waitUntil(
        caches.keys().then(function (keys) {
            return Promise.all(
                keys.filter(function (key) { return key !== CACHE_NAME; })
                    .map(function (key) { return caches.delete(key); })
            );
        }).then(function () {
            return self.clients.claim();
        })
    );
});

self.addEventListener('fetch', function (event) {
    const request = event.request;
    if (request.method !== 'GET') {
        return; // never intercept POSTs (form submits, API writes) -- let them hit the network directly
    }

    const url = new URL(request.url);

    // Page navigations: network-first, falling back to the offline page when there's no connection.
    // We deliberately do NOT cache dynamic pages themselves -- predictions, history, and dashboard
    // data change per-request, and serving a stale cached copy of an authenticated page could show
    // wrong data. The offline page is just an honest "you're offline" notice, not a fake dashboard.
    if (request.mode === 'navigate') {
        event.respondWith(
            fetch(request).catch(function () {
                return caches.match('/static/offline.html');
            })
        );
        return;
    }

    // Static assets (CSS/JS/icons): cache-first for speed, refreshing the cache in the background.
    if (url.pathname.startsWith('/static/')) {
        event.respondWith(
            caches.match(request).then(function (cached) {
                const networkFetch = fetch(request).then(function (response) {
                    if (response && response.ok) {
                        caches.open(CACHE_NAME).then(function (cache) {
                            cache.put(request, response.clone());
                        });
                    }
                    return response;
                }).catch(function () {
                    return cached;
                });
                return cached || networkFetch;
            })
        );
    }
    // Everything else (API calls, etc.) passes straight through to the network untouched.
});
