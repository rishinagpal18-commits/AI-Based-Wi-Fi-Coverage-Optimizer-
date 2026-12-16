// Run with: node --test tests/js/api_config.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LOCAL_DEV_API_BASE, STATIC_HOST_API_BASE, defaultApiBase, isStaleSavedApiBase, normalizeApiBase, resolveApiBase,
} from '../../web/js/api-config.js';

const loc = (href) => {
  const u = new URL(href);
  return { href, origin: u.origin, protocol: u.protocol, hostname: u.hostname, port: u.port };
};
const RENDER = loc('https://ai-based-wifi-coverage-optimizer-9uc2.onrender.com/web/');

test('production (Render) defaults to the page origin', () => {
  assert.equal(defaultApiBase(RENDER), 'https://ai-based-wifi-coverage-optimizer-9uc2.onrender.com');
  assert.equal(resolveApiBase(null, RENDER), RENDER.origin);
});

test('old localhost address in localStorage does not override Render', () => {
  for (const stale of ['http://127.0.0.1:8000', 'http://localhost:8000/', 'http://127.0.0.1:8000/', 'http://0.0.0.0:8000']) {
    assert.equal(isStaleSavedApiBase(stale, RENDER), true, stale);
    assert.equal(resolveApiBase(stale, RENDER), RENDER.origin, stale);
  }
});

test('a deliberately configured remote API is kept', () => {
  assert.equal(resolveApiBase('https://api.example.com/', RENDER), 'https://api.example.com');
  assert.equal(resolveApiBase('http://192.168.1.20:8000', RENDER), 'http://192.168.1.20:8000');
});

test('invalid saved values fall back to the default', () => {
  for (const bad of ['', 'not a url', 'javascript:alert(1)', 'ftp://x']) {
    assert.equal(resolveApiBase(bad, RENDER), RENDER.origin, bad);
  }
});

test('local development keeps working', () => {
  // Backend serves the editor itself.
  assert.equal(resolveApiBase(null, loc('http://127.0.0.1:8000/web/')), 'http://127.0.0.1:8000');
  // Documented setup: editor on python -m http.server 8080, API on 8000.
  assert.equal(resolveApiBase(null, loc('http://127.0.0.1:8080/web/')), LOCAL_DEV_API_BASE);
  assert.equal(resolveApiBase(null, loc('http://localhost:8080/web/')), LOCAL_DEV_API_BASE);
  // A saved localhost value is fine when the page is local too.
  assert.equal(resolveApiBase('http://localhost:9000', loc('http://127.0.0.1:8080/web/')), 'http://localhost:9000');
  // Opened straight from disk.
  assert.equal(defaultApiBase({ protocol: 'file:', hostname: '', origin: 'null', port: '' }), LOCAL_DEV_API_BASE);
});

test('GitHub Pages copy talks to the Render backend', () => {
  assert.equal(defaultApiBase(loc('https://parthjakhodia.github.io/AI-based-Wifi-Coverage-Optimizer/web/')), STATIC_HOST_API_BASE);
});

test('normalizeApiBase trims slashes and keeps a path prefix', () => {
  assert.equal(normalizeApiBase(' https://x.onrender.com/// '), 'https://x.onrender.com');
  assert.equal(normalizeApiBase('https://host/proxy/'), 'https://host/proxy');
});
