// Sign in with Apple and with Google in the browser, for web_auth.rs, which runs this once and
// calls `start(provider)`. A click in the game opens the provider's own popup; when the browser
// blocks it (or the provider's script was still loading), the provider's button goes over the
// game instead, whose click is a real one. Each attempt's answer is one object handed to `done`:
// {attempt, provider, ok, credential, error}. Only the latest attempt counts: the game stays
// usable under a popup, so a player can start another, and the first one's late "cancelled"
// mustn't end it.
//
// Arguments: apple (Services ID or ""), google (client id or ""), done(json).
const APPLE = 'https://appleid.cdn-apple.com/appleauth/static/jsapi/appleid/1/en_US/appleid.auth.js';
const GOOGLE = 'https://accounts.google.com/gsi/client';
// Apple's redirect: the page's address without any index.html, one of the Services ID's return URLs.
const redirect = location.origin + location.pathname.replace(/index\.html$/, '');
let attempt = 0;
let current = '';

const scripts = {};
function load(src) {
  scripts[src] ??= new Promise((ready, failed) => {
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.onload = ready;
    s.onerror = () => { delete scripts[src]; s.remove(); failed(new Error('unreachable')); };
    document.head.appendChild(s);
  });
  return scripts[src];
}
// Loaded ahead, so a click can open the popup at once: a browser allows one only soon after it.
if (apple) load(APPLE).then(initApple, () => {});
if (google) load(GOOGLE).catch(() => {});

function initApple() {
  AppleID.auth.init({ clientId: apple, scope: 'email', redirectURI: redirect, usePopup: true });
}

function answer(n, ok, credential, error) {
  if (n !== attempt || !current) return;
  const provider = current;
  current = '';
  closeOverlay();
  done(JSON.stringify({ provider, ok, credential, error }));
}

function closeOverlay() {
  document.getElementById('velay-sign-in')?.remove();
}

function overlay(n, fill) {
  if (n !== attempt) return;
  closeOverlay();
  const o = document.createElement('div');
  o.id = 'velay-sign-in';
  o.setAttribute('role', 'dialog');
  o.setAttribute('aria-modal', 'true');
  o.setAttribute('aria-label', 'Sign in');
  o.style.cssText = 'position:fixed;inset:0;background:rgba(16,16,18,.72);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;z-index:9999';
  const cancel = document.createElement('button');
  cancel.textContent = 'Cancel';
  cancel.style.cssText = 'font:16px system-ui,sans-serif;min-height:44px;padding:8px 20px;background:#fff;color:#111;border:0;border-radius:6px;cursor:pointer';
  cancel.onclick = () => answer(n, false, null, 'cancelled');
  o.addEventListener('keydown', (e) => { if (e.key === 'Escape') cancel.onclick(); e.stopPropagation(); });
  fill(o);
  o.appendChild(cancel);
  document.body.appendChild(o);
  (o.querySelector('button') ?? cancel).focus();
}

function signInApple(n) {
  const finished = (r) => {
    const a = r?.authorization ?? {};
    if (a.id_token) answer(n, true, { token: a.id_token, code: a.code ?? '', web: true, redirect }, '');
    else answer(n, false, null, 'Apple gave no identity token');
  };
  const button = () => overlay(n, (o) => {
    const b = document.createElement('button');
    b.textContent = 'Sign in with Apple';
    b.style.cssText = 'width:260px;height:48px;border:0;border-radius:6px;background:#000;color:#fff;font:600 18px -apple-system,Helvetica,sans-serif;cursor:pointer';
    b.onclick = () => AppleID.auth.signIn().then(finished, () => answer(n, false, null, 'cancelled'));
    o.appendChild(b);
  });
  if (window.AppleID?.auth) {
    AppleID.auth.signIn().then(finished, (e) => {
      if (e?.error === 'popup_blocked_by_browser') button();
      else answer(n, false, null, 'cancelled');
    });
  } else {
    load(APPLE).then(() => { initApple(); button(); }, () => answer(n, false, null, "Sign in with Apple couldn't load"));
  }
}

function signInGoogle(n) {
  const button = () => overlay(n, (o) => {
    const b = document.createElement('div');
    o.appendChild(b);
    google_().id.initialize({
      client_id: google,
      callback: (r) => r?.credential ? answer(n, true, { token: r.credential }, '') : answer(n, false, null, 'cancelled'),
    });
    google_().id.renderButton(b, { theme: 'outline', size: 'large', text: 'signin_with' });
  });
  if (google_()?.oauth2) {
    google_().oauth2.initCodeClient({
      client_id: google,
      scope: 'openid email profile',
      ux_mode: 'popup',
      callback: (r) => r?.code ? answer(n, true, { code: r.code }, '') : answer(n, false, null, 'cancelled'),
      error_callback: (e) => e?.type === 'popup_failed_to_open' ? button() : answer(n, false, null, 'cancelled'),
    }).requestCode();
  } else {
    load(GOOGLE).then(button, () => answer(n, false, null, "Google sign-in couldn't load"));
  }
}

function google_() {
  return window.google?.accounts;
}

return (provider) => {
  // One started over another ends it as cancelled.
  answer(attempt, false, null, 'cancelled');
  attempt += 1;
  current = provider;
  try {
    (provider === 'apple' ? signInApple : signInGoogle)(attempt);
  } catch (e) {
    answer(attempt, false, null, String(e));
  }
};
