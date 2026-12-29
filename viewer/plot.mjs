// Calibrated monochrome phosphor plotting & cortical sheet renderer (`#0a0a0a` ground, 10x8 division graticule).

export const FONT = '10.5px ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace';
export const INK = {
  bg: '#0a0a0a',
  hi: '#fafafa',
  mid: '#b8b8c0',
  low: '#7c7c85',
  grid: '#1d1d21',
  axis: '#36363d',
  box: '#26262b',
};

export function fitCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2.5, globalThis.devicePixelRatio || 1);
  const w = Math.max(16, rect.width);
  const h = Math.max(16, rect.height);
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = INK.bg;
  ctx.fillRect(0, 0, w, h);
  ctx.font = FONT;
  ctx.lineJoin = 'round';
  return { ctx, w, h, dpr };
}

/**
 * Draw calibrated 10 x 8 division oscilloscope graticule with subtle center tick subdivisions.
 */
export function drawGraticule10x8(ctx, box, xLabels = null, yLabels = null, titleLeft = '', titleRight = '') {
  const { x, y, w, h } = box;
  ctx.save();
  ctx.lineWidth = 1;
  ctx.setLineDash([]);

  for (let i = 0; i <= 10; i++) {
    const px = Math.round(x + (i * w) / 10) + 0.5;
    ctx.strokeStyle = i % 5 === 0 ? INK.axis : INK.grid;
    ctx.beginPath();
    ctx.moveTo(px, y);
    ctx.lineTo(px, y + h);
    ctx.stroke();
  }
  for (let j = 0; j <= 8; j++) {
    const py = Math.round(y + (j * h) / 8) + 0.5;
    ctx.strokeStyle = j % 4 === 0 ? INK.axis : INK.grid;
    ctx.beginPath();
    ctx.moveTo(x, py);
    ctx.lineTo(x + w, py);
    ctx.stroke();
  }

  // Center crosshair minor ticks
  const cx = Math.round(x + w * 0.5) + 0.5;
  const cy = Math.round(y + h * 0.5) + 0.5;
  ctx.strokeStyle = '#4a4a52';
  for (let i = 0; i <= 50; i++) {
    const px = x + (i * w) / 50;
    ctx.beginPath();
    ctx.moveTo(px, cy - 2.5);
    ctx.lineTo(px, cy + 2.5);
    ctx.stroke();
  }
  for (let j = 0; j <= 40; j++) {
    const py = y + (j * h) / 40;
    ctx.beginPath();
    ctx.moveTo(cx - 2.5, py);
    ctx.lineTo(cx + 2.5, py);
    ctx.stroke();
  }

  if (xLabels) {
    ctx.fillStyle = INK.low;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const [frac, text] of xLabels) {
      ctx.fillText(text, x + frac * w, y + h + 4);
    }
  }
  if (yLabels) {
    ctx.fillStyle = INK.low;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const [frac, text] of yLabels) {
      ctx.fillText(text, x - 6, y + h - frac * h);
    }
  }
  if (titleLeft) {
    ctx.fillStyle = INK.mid;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(titleLeft, x, y - 4);
  }
  if (titleRight) {
    ctx.fillStyle = INK.low;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(titleRight, x + w, y - 4);
  }
  ctx.restore();
}

export function drawPhosphorTrace(ctx, box, ys, yMin, yMax, { color = '#ffffff', width = 1.6, dash = [], glow = false } = {}) {
  if (!ys || ys.length < 2) return;
  const { x, y, w, h } = box;
  const span = Math.max(1e-9, yMax - yMin);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();

  if (glow) {
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = width + 2.6;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < ys.length; i++) {
      const px = x + (i / (ys.length - 1)) * w;
      const py = y + h - ((ys[i] - yMin) / span) * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  for (let i = 0; i < ys.length; i++) {
    const px = x + (i / (ys.length - 1)) * w;
    const py = y + h - ((ys[i] - yMin) / span) * h;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();
}
