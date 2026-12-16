// Single source of truth for the backend (API) base URL used by every request
// the editor makes: prediction, optimization (JSON + SSE stream), calibration
// and PDF site reports. Pure functions only, so they can be unit-tested in Node.
//
// Resolution order:
//   1. A value the user typed in the "API server" field (saved in localStorage),
//      unless it is a stale loopback address (127.0.0.1 / localhost) while the
//      page itself is served from a public host such as Render.
//   2. Otherwise the default for where the page is served from:
//      - page served by the Python backend itself (Render, Docker, or
//        http://127.0.0.1:8000/web/)           -> window.location.origin
//      - page on a local static server on another port (run_editor.bat uses
//        http://127.0.0.1:8080/web/)           -> http://127.0.0.1:8000
//      - page opened from disk (file://)        -> http://127.0.0.1:8000
//      - page on GitHub Pages (no backend)      -> the Render deployment

export const API_BASE_STORAGE_KEY = 'wifi_twin_api_base';
export const LOCAL_DEV_API_BASE = 'http://127.0.0.1:8000';
export const LOCAL_DEV_API_PORT = '8000';
export const STATIC_HOST_API_BASE = 'https://ai-based-wifi-coverage-optimizer-9uc2.onrender.com';

const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '0.0.0.0', '::1', '[::1]']);

export function isLoopbackHost(hostname) {
  const host = String(hostname || '').toLowerCase();
  return LOOPBACK_HOSTS.has(host) || host.endsWith('.localhost') || /^127\.\d+\.\d+\.\d+$/.test(host);
}

/** Return "scheme://host[:port][/path]" without a trailing slash, or '' if invalid. */
export function normalizeApiBase(value) {
  const text = String(value ?? '').trim();
  if (!text) return '';
  let url;
  try { url = new URL(text); } catch { return ''; }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return '';
  return `${url.origin}${url.pathname}`.replace(/\/+$/, '');
}

/** Default API base for a page served from `loc` (a window.location-like object). */
export function defaultApiBase(loc) {
  const protocol = String(loc?.protocol || '');
  const hostname = String(loc?.hostname || '');
  if (protocol !== 'http:' && protocol !== 'https:') return LOCAL_DEV_API_BASE;
  if (/\.github\.io$/i.test(hostname)) return STATIC_HOST_API_BASE;
  if (isLoopbackHost(hostname)) {
    const port = String(loc?.port || (protocol === 'https:' ? '443' : '80'));
    // Served by the backend on its usual port: same origin. Any other local
    // port is the separate static editor server, so talk to the local API.
    return port === LOCAL_DEV_API_PORT ? normalizeApiBase(loc.origin) : LOCAL_DEV_API_BASE;
  }
  return normalizeApiBase(loc.origin);
}

/** True when a saved loopback API address would break a publicly hosted page. */
export function isStaleSavedApiBase(saved, loc) {
  const base = normalizeApiBase(saved);
  if (!base) return true;
  const savedHost = new URL(base).hostname;
  return isLoopbackHost(savedHost) && !isLoopbackHost(loc?.hostname);
}

/** Resolve the API base from a saved value and the page location. */
export function resolveApiBase(saved, loc) {
  if (saved && !isStaleSavedApiBase(saved, loc)) return normalizeApiBase(saved);
  return defaultApiBase(loc);
}
