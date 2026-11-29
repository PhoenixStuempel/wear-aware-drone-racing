// Motor gauges: one dial per motor, laid out as seen from above (front pair on top), and the
// drone's spin in the footer.
// Outer arc + number: the policy's command, -1..1. Empty at -1, half (top) at 0 = hover, full at 1.
// Inner arc + %: the motor's strength, ie life left. 100% = no wear, 90% = 90% of its thrust.

// sim rotor order is 0 FR, 1 BR, 2 BL, 3 FL, so the grid reads FL FR / BL BR
const LAYOUT = [
  [3, 'FL'],
  [0, 'FR'],
  [2, 'BL'],
  [1, 'BR'],
];

// 270 deg arcs from bottom left, over the top, to bottom right (viewBox 100 x 100).
// pathLength 100 makes the dash length a percentage of the arc
const OUTER = 'M 21.72 78.28 A 40 40 0 1 1 78.28 78.28';
const INNER = 'M 28.08 71.92 A 31 31 0 1 1 71.92 71.92';
const SVG_NS = 'http://www.w3.org/2000/svg';

function svg(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text) el.textContent = text;
  return el;
}

function arc(path, cls) {
  return svg('path', { d: path, pathLength: 100, class: cls });
}

// fill an arc to share (0..1). Round caps would leave a dot at 0, so hide it there
function fillArc(el, share) {
  el.setAttribute('stroke-dasharray', `${share * 100} 100`);
  el.style.opacity = share < 0.005 ? 0 : 1;
}

function dial(label) {
  const root = svg('svg', { viewBox: '0 0 100 100', class: 'gauge', role: 'img' });
  const command = arc(OUTER, 'gauge-fill');
  const strength = arc(INNER, 'gauge-strength');
  const value = svg('text', { x: 50, y: 55, class: 'gauge-value' });
  const percent = svg('text', { x: 50, y: 69, class: 'gauge-small' });
  root.append(
    arc(OUTER, 'gauge-track'),
    arc(INNER, 'gauge-track thin'),
    svg('line', { x1: 50, y1: 5, x2: 50, y2: 11, class: 'gauge-tick' }), // 0 = hover
    command,
    strength,
    value,
    percent,
    svg('text', { x: 50, y: 93, class: 'gauge-small' }, label),
  );
  return { root, command, strength, value, percent, label };
}

export function createMotorGauges(parent) {
  const panel = document.createElement('div');
  panel.className = 'card gauges';
  const grid = document.createElement('div');
  grid.className = 'dials';
  const dials = LAYOUT.map(([motor, label]) => {
    const d = dial(label);
    grid.append(d.root);
    return { motor, ...d };
  });
  // footer
  const foot = document.createElement('div');
  foot.className = 'gauges-foot';
  const name = document.createElement('span');
  name.className = 'eyebrow';
  name.textContent = 'Motors';
  const spin = document.createElement('span');
  foot.append(name, spin);
  panel.append(grid, foot);
  parent.append(panel);

  return {
    // actions -1..1, life 0..1 per motor; spin in rad/s (body yaw rate) or null if unknown
    update(actions, life, spinRate) {
      for (const d of dials) {
        const a = Math.max(-1, Math.min(1, actions[d.motor]));
        const l = Math.max(0, Math.min(1, life[d.motor]));
        fillArc(d.command, (a + 1) / 2);
        fillArc(d.strength, l);
        d.value.textContent = (a < 0 ? '−' : '') + Math.abs(a).toFixed(2);
        d.percent.textContent = `${Math.round(l * 100)}%`;
        d.root.setAttribute('aria-label', `${d.label}: command ${a.toFixed(2)}, strength ${Math.round(l * 100)}%`);
      }
      spin.textContent = spinRate == null ? 'spin —' : `spin ${(Math.abs(spinRate) / (2 * Math.PI)).toFixed(1)} rev/s`;
    },
  };
}
