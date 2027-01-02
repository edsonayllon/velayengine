// The page's side of typing on a touch screen (`web_keys.rs`). The game draws its text fields on a
// canvas, and a phone's browser opens its keyboard only for a field of the page's own, tapped by
// the player: so each of the game's has a see-through one laid exactly over it. `done(json)` takes
// what happened in one; the function returned takes the fields on show after each frame.
const touch = (navigator.maxTouchPoints || 0) > 0 || 'ontouchstart' in window || /[?&]touchtext/.test(location.search);
if (!touch) return null;
const fields = new Map();
const make = (f) => {
  const e = document.createElement('input');
  e.type = 'text';
  e.setAttribute('autocomplete', 'off');
  e.setAttribute('autocorrect', 'off');
  e.setAttribute('spellcheck', 'false');
  e.setAttribute('autocapitalize', f.caps);
  e.setAttribute('enterkeyhint', f.enter);
  e.setAttribute('aria-label', f.hint);
  if (f.max > 0) e.maxLength = f.max;
  e.value = f.value;
  // Under 16 pixels, iOS zooms the page in on the field.
  e.style.cssText = 'position:fixed;margin:0;padding:0;border:0;outline:none;background:transparent;' +
    'color:transparent;caret-color:transparent;font-size:16px;opacity:0;z-index:10;';
  const at = { e, submitted: false };
  const say = (step) => { done(JSON.stringify({ id: f.id, step, value: e.value })); };
  e.addEventListener('focus', () => { at.submitted = false; say('focus'); });
  e.addEventListener('input', () => say('typed'));
  e.addEventListener('keydown', (k) => {
    k.stopPropagation();
    if (k.key === 'Enter') { k.preventDefault(); at.submitted = true; say('submit'); e.blur(); }
    if (k.key === 'Escape') e.blur();
  });
  e.addEventListener('blur', () => { if (!at.submitted) say('leave'); });
  document.body.appendChild(e);
  fields.set(f.id, at);
  return at;
};
return (json) => {
  const on = JSON.parse(json), seen = new Set();
  const canvas = document.querySelector('canvas');
  if (!canvas) return;
  const box = canvas.getBoundingClientRect(), k = box.width / canvas.width;
  for (const [f, [x, y, w, h]] of on) {
    seen.add(f.id);
    const at = fields.get(f.id) || make(f);
    // The game's own rules may keep something else than was typed.
    if (f.value !== at.e.value) {
      const caret = at.e.selectionEnd;
      at.e.value = f.value;
      if (document.activeElement === at.e) at.e.setSelectionRange(caret, caret);
    }
    Object.assign(at.e.style, { left: box.left + x * k + 'px', top: box.top + y * k + 'px', width: w * k + 'px', height: h * k + 'px' });
  }
  for (const [id, at] of fields) {
    if (!seen.has(id)) { at.e.remove(); fields.delete(id); }
  }
};
