// Keeps the app itself in the browser, so that an installed Studio opens
// while the server that hosts it is away. Nothing an API answers is kept:
// only the page and its built files are looked at here.

const CACHE = "frink-studio-1";
const PAGE = "/index.html";

/** "page", "file", or null for what is not ours to answer. */
function kindOf(request) {
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) return null;
  if (request.mode === "navigate")
    return url.pathname === "/" || /^\/ui(\/|$)/.test(url.pathname) ? "page" : null;
  return url.pathname.startsWith("/assets/") ? "file" : null;
}

/** The newest page there is. A new one makes the old one's files useless. */
async function page(request) {
  const cache = await caches.open(CACHE);
  let fresh;
  try {
    fresh = await fetch(request);
  } catch (cause) {
    const kept = await cache.match(PAGE);
    if (kept) return kept;
    throw cause;
  }
  if (!fresh.ok) return fresh;
  const text = await fresh.clone().text();
  const kept = await cache.match(PAGE);
  if (!kept || (await kept.text()) !== text) {
    for (const key of await cache.keys()) await cache.delete(key);
    await cache.put(PAGE, fresh.clone());
  }
  return fresh;
}

/** A built file's name changes with what is in it, so a kept one is right.
 * A host that answers a missing file with the page must not be believed. */
async function file(request) {
  const cache = await caches.open(CACHE);
  const kept = await cache.match(request);
  if (kept) return kept;
  const fresh = await fetch(request);
  const isPage = (fresh.headers.get("content-type") ?? "").includes("text/html");
  if (fresh.ok && !isPage) await cache.put(request, fresh.clone());
  return fresh;
}

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (event) => {
  const kind = kindOf(event.request);
  if (kind) event.respondWith((kind === "page" ? page : file)(event.request));
});
