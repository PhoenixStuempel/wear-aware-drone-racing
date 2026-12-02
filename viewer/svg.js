// one SVG element, for the gauges and the charts
const NS = 'http://www.w3.org/2000/svg';

export function svg(tag, attrs, text) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}
