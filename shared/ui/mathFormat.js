/**
 * Safe DOM math typography formatter (zero innerHTML).
 * Converts ASCII exponent/subscript notation such as `t^(−5/3)`, `g_μν`,
 * `r_g`, `M_BH`, `T_inner`, `M_*` into semantic <sup> and <sub> nodes.
 */

const MATH_TOKEN_RE =
  /\^\(([^)]+)\)|(?<=[A-Za-zΑ-Ωα-ωΔΦθρτλμνσβγΩη])_([A-Za-z0-9μν☉*+−-]+)/g;

/**
 * Populates `el` with formatted text, <sub>, and <sup> nodes.
 * @param {HTMLElement | null} el
 * @param {string} raw
 */
export function renderMathText(el, raw) {
  if (!el) return;
  const text = String(raw ?? '');
  if (!text.includes('_') && !text.includes('^(')) {
    el.textContent = text;
    return;
  }

  const frag = document.createDocumentFragment();
  let lastIdx = 0;
  MATH_TOKEN_RE.lastIndex = 0;

  let match;
  while ((match = MATH_TOKEN_RE.exec(text)) !== null) {
    if (match.index > lastIdx) {
      frag.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
    }
    if (match[1] !== undefined) {
      const sup = document.createElement('sup');
      sup.textContent = match[1];
      frag.appendChild(sup);
    } else if (match[2] !== undefined) {
      const sub = document.createElement('sub');
      sub.textContent = match[2];
      frag.appendChild(sub);
    }
    lastIdx = MATH_TOKEN_RE.lastIndex;
  }

  if (lastIdx < text.length) {
    frag.appendChild(document.createTextNode(text.slice(lastIdx)));
  }

  el.replaceChildren(frag);
}
