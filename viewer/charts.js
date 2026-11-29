// Small line chart for the training card: one series against training hours, a dashed marker at
// the checkpoint that's flying, and a hover readout. Plain SVG, no library.

const NS = 'http://www.w3.org/2000/svg';
const W = 312;
const H = 112;
const PAD = { l: 30, r: 8, t: 14, b: 20 };

function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}

// x: hours, y: values, updates: the update each point is from.
// max: top of the y axis, unit: after the axis numbers, format: hover text for a value,
// marker: { update, label } for the loaded checkpoint
export function drawLineChart(box, { x, y, updates, max, unit = '', format, marker, title }) {
  box.replaceChildren();
  const xMax = Math.max(1, Math.ceil(Math.max(...x)));
  const sx = (v) => PAD.l + (v / xMax) * (W - PAD.l - PAD.r);
  const sy = (v) => H - PAD.b - (v / max) * (H - PAD.t - PAD.b);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title });

  // grid, axis numbers
  for (let i = 0; i <= 2; i++) {
    const v = (max * i) / 2;
    svg.append(el('line', { x1: PAD.l, x2: W - PAD.r, y1: sy(v), y2: sy(v), class: 'chart-grid' }));
    svg.append(el('text', { x: PAD.l - 6, y: sy(v) + 3.5, 'text-anchor': 'end', class: 'chart-axis' }, `${v}${unit}`));
  }
  for (let h = 0; h <= xMax; h++) {
    svg.append(el('text', { x: sx(h), y: H - 5, 'text-anchor': h === 0 ? 'start' : 'middle', class: 'chart-axis' }, `${h} h`));
  }

  // the line
  const d = x.map((v, i) => `${i ? 'L' : 'M'}${sx(v).toFixed(1)},${sy(y[i]).toFixed(1)}`).join('');
  svg.append(el('path', { d, class: 'chart-line' }));

  // checkpoint: the test nearest to it (tests are every 50 updates, checkpoints every 100)
  if (marker) {
    let k = 0;
    updates.forEach((u, i) => {
      if (Math.abs(u - marker.update) < Math.abs(updates[k] - marker.update)) k = i;
    });
    const cx = sx(x[k]);
    svg.append(el('line', { x1: cx, x2: cx, y1: PAD.t - 4, y2: H - PAD.b, class: 'chart-marker' }));
    svg.append(el('circle', { cx, cy: sy(y[k]), r: 4, class: 'chart-marker-dot' }));
    svg.append(el('text', { x: cx - 5, y: PAD.t - 6, 'text-anchor': 'end', class: 'chart-marker-text' }, marker.label));
  }

  // hover: crosshair, dot and a readout
  const cross = el('line', { y1: PAD.t, y2: H - PAD.b, class: 'chart-cross', visibility: 'hidden' });
  const dot = el('circle', { r: 3.5, class: 'chart-cross-dot', visibility: 'hidden' });
  const hit = el('rect', { x: PAD.l, y: 0, width: W - PAD.l - PAD.r, height: H, fill: 'transparent' });
  svg.append(cross, dot, hit);
  const tip = document.createElement('div');
  tip.className = 'chart-tip';
  tip.hidden = true;
  box.append(svg, tip);

  hit.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect();
    const hours = ((((e.clientX - r.left) / r.width) * W - PAD.l) / (W - PAD.l - PAD.r)) * xMax;
    let i = 0;
    x.forEach((v, j) => {
      if (Math.abs(v - hours) < Math.abs(x[i] - hours)) i = j;
    });
    const px = sx(x[i]);
    const py = sy(y[i]);
    for (const [k, v] of [['x1', px], ['x2', px], ['visibility', 'visible']]) cross.setAttribute(k, v);
    for (const [k, v] of [['cx', px], ['cy', py], ['visibility', 'visible']]) dot.setAttribute(k, v);
    tip.textContent = `${format(y[i])} · update ${updates[i]}, ${x[i].toFixed(1)} h`;
    tip.style.left = `${Math.min(Math.max((px / W) * r.width, 95), r.width - 95)}px`;
    tip.style.top = `${(py / H) * r.height - 30}px`;
    tip.hidden = false;
  });
  hit.addEventListener('pointerleave', () => {
    cross.setAttribute('visibility', 'hidden');
    dot.setAttribute('visibility', 'hidden');
    tip.hidden = true;
  });
}
