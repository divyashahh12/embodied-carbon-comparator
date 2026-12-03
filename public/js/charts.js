/**
 * Pure SVG Data Visualization Renderers (ES 114 Data Visualization):
 *  1. Grouped Assembly Embodied Carbon Chart
 *  2. Monte Carlo Probability Histogram (1,000-trial uncertainty)
 *  3. Carbon vs. Cost Pareto Frontier Scatter Plot
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}, textContent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (textContent !== null) el.textContent = textContent;
  return el;
}

/**
 * 1. Grouped Assembly Breakdown Bar Chart (Baseline vs. Green in tonnes CO2e).
 */
export function renderBreakdownChart(svg, comparison) {
  svg.innerHTML = '';
  const W = 560;
  const H = 260;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const pad = { top: 24, right: 20, bottom: 44, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const categories = [
    { key: 'concrete', label: 'Concrete' },
    { key: 'masonry', label: 'Masonry' },
    { key: 'steel', label: 'Steel' },
    { key: 'transport', label: 'Transport A4' },
  ];

  const b = comparison.baseline.carbonKg;
  const g = comparison.green.carbonKg;
  const maxTonnes = Math.max(
    0.5,
    ...categories.map((c) => Math.max(b[c.key] / 1000, g[c.key] / 1000)),
  ) * 1.15;

  // Grid lines
  for (let i = 0; i <= 4; i++) {
    const val = (maxTonnes * i) / 4;
    const y = pad.top + plotH - (i / 4) * plotH;
    svg.appendChild(
      svgEl('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: 'rgba(148,163,184,0.14)',
        'stroke-dasharray': i === 0 ? '' : '3,3',
      }),
    );
    svg.appendChild(
      svgEl(
        'text',
        { x: pad.left - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': '11' },
        val.toFixed(1),
      ),
    );
  }

  svg.appendChild(
    svgEl(
      'text',
      { x: 14, y: pad.top + plotH / 2, fill: '#94a3b8', 'font-size': '11', transform: `rotate(-90 14 ${pad.top + plotH / 2})`, 'text-anchor': 'middle' },
      't CO₂e',
    ),
  );

  const groupW = plotW / categories.length;
  const barW = Math.min(34, groupW * 0.28);

  categories.forEach((cat, idx) => {
    const cx = pad.left + idx * groupW + groupW / 2;
    const bVal = b[cat.key] / 1000;
    const gVal = g[cat.key] / 1000;

    const bH = (bVal / maxTonnes) * plotH;
    const gH = (gVal / maxTonnes) * plotH;

    // Baseline bar
    svg.appendChild(
      svgEl('rect', {
        x: cx - barW - 3,
        y: pad.top + plotH - bH,
        width: barW,
        height: Math.max(1, bH),
        rx: 4,
        fill: '#f97316',
        opacity: 0.88,
      }),
    );
    svg.appendChild(
      svgEl(
        'text',
        { x: cx - barW / 2 - 3, y: pad.top + plotH - bH - 5, 'text-anchor': 'middle', fill: '#fdba74', 'font-size': '10' },
        bVal.toFixed(2),
      ),
    );

    // Green bar
    svg.appendChild(
      svgEl('rect', {
        x: cx + 3,
        y: pad.top + plotH - gH,
        width: barW,
        height: Math.max(1, gH),
        rx: 4,
        fill: '#10b981',
        opacity: 0.92,
      }),
    );
    svg.appendChild(
      svgEl(
        'text',
        { x: cx + barW / 2 + 3, y: pad.top + plotH - gH - 5, 'text-anchor': 'middle', fill: '#6ee7b7', 'font-size': '10' },
        gVal.toFixed(2),
      ),
    );

    svg.appendChild(
      svgEl(
        'text',
        { x: cx, y: H - 14, 'text-anchor': 'middle', fill: '#cbd5e1', 'font-size': '11', 'font-weight': '600' },
        cat.label,
      ),
    );
  });
}

/**
 * 2. Monte Carlo Uncertainty Histogram (Baseline vs. Green distributions).
 */
export function renderMonteCarloChart(svg, mc) {
  svg.innerHTML = '';
  const W = 560;
  const H = 260;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const pad = { top: 26, right: 20, bottom: 44, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const { minTonnes, maxTonnes, binWidth, baseBins, greenBins } = mc.histogram;
  const maxFreq = Math.max(1, ...baseBins, ...greenBins) * 1.15;
  const numBins = baseBins.length;
  const binPxW = plotW / numBins;

  // Grid
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + plotH - (i / 4) * plotH;
    const pct = Math.round(((i / 4) * maxFreq / mc.trials) * 100);
    svg.appendChild(
      svgEl('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: 'rgba(148,163,184,0.14)',
        'stroke-dasharray': i === 0 ? '' : '3,3',
      }),
    );
    svg.appendChild(
      svgEl('text', { x: pad.left - 6, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': '10' }, `${pct}%`),
    );
  }

  for (let i = 0; i < numBins; i++) {
    const x = pad.left + i * binPxW;
    const bh = (baseBins[i] / maxFreq) * plotH;
    const gh = (greenBins[i] / maxFreq) * plotH;

    if (bh > 0) {
      svg.appendChild(
        svgEl('rect', {
          x: x + 1,
          y: pad.top + plotH - bh,
          width: Math.max(2, binPxW - 2),
          height: bh,
          fill: '#f97316',
          opacity: 0.48,
          rx: 2,
        }),
      );
    }
    if (gh > 0) {
      svg.appendChild(
        svgEl('rect', {
          x: x + 1,
          y: pad.top + plotH - gh,
          width: Math.max(2, binPxW - 2),
          height: gh,
          fill: '#10b981',
          opacity: 0.62,
          rx: 2,
        }),
      );
    }
  }

  // Median markers
  const toX = (val) => pad.left + ((val - minTonnes) / Math.max(0.1, maxTonnes - minTonnes)) * plotW;
  [
    { val: mc.baseline.p50, color: '#fdba74', label: `Base P50: ${mc.baseline.p50}t` },
    { val: mc.green.p50, color: '#6ee7b7', label: `Green P50: ${mc.green.p50}t` },
  ].forEach((m, idx) => {
    const mx = toX(m.val);
    svg.appendChild(
      svgEl('line', {
        x1: mx,
        y1: pad.top,
        x2: mx,
        y2: pad.top + plotH,
        stroke: m.color,
        'stroke-width': 1.8,
        'stroke-dasharray': '4,3',
      }),
    );
    svg.appendChild(
      svgEl(
        'text',
        { x: mx, y: pad.top - 7 + idx * 0, 'text-anchor': 'middle', fill: m.color, 'font-size': '10', 'font-weight': '700' },
        m.label,
      ),
    );
  });

  // X-axis ticks
  for (let i = 0; i <= 4; i++) {
    const val = minTonnes + ((maxTonnes - minTonnes) * i) / 4;
    const x = pad.left + (i / 4) * plotW;
    svg.appendChild(
      svgEl('text', { x, y: H - 14, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': '10' }, `${val.toFixed(1)} t`),
    );
  }
}

/**
 * 3. Carbon vs. Cost Pareto Frontier Scatter Plot across all 75 material combinations.
 */
export function renderParetoChart(svg, allCombos, baselineKey, greenKey, onSelectCombo) {
  svg.innerHTML = '';
  const W = 560;
  const H = 280;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const pad = { top: 22, right: 24, bottom: 44, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const minC = Math.min(...allCombos.map((d) => d.carbonTonnes)) * 0.92;
  const maxC = Math.max(...allCombos.map((d) => d.carbonTonnes)) * 1.05;
  const minCost = Math.min(...allCombos.map((d) => d.costInr)) * 0.96;
  const maxCost = Math.max(...allCombos.map((d) => d.costInr)) * 1.04;

  const toX = (cost) => pad.left + ((cost - minCost) / Math.max(1, maxCost - minCost)) * plotW;
  const toY = (carb) => pad.top + plotH - ((carb - minC) / Math.max(0.1, maxC - minC)) * plotH;

  // Grid
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + plotH - (i / 4) * plotH;
    const carbVal = minC + ((maxC - minC) * i) / 4;
    svg.appendChild(
      svgEl('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: 'rgba(148,163,184,0.13)',
        'stroke-dasharray': i === 0 ? '' : '3,3',
      }),
    );
    svg.appendChild(
      svgEl('text', { x: pad.left - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': '10' }, `${carbVal.toFixed(1)}t`),
    );

    const x = pad.left + (i / 4) * plotW;
    const costLakhs = (minCost + ((maxCost - minCost) * i) / 4) / 100000;
    svg.appendChild(
      svgEl('text', { x, y: H - 14, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': '10' }, `₹${costLakhs.toFixed(2)}L`),
    );
  }

  // Pareto frontier polyline
  const paretoPts = allCombos.filter((d) => d.isPareto).sort((a, b) => a.costInr - b.costInr);
  if (paretoPts.length > 1) {
    const ptsAttr = paretoPts.map((p) => `${toX(p.costInr).toFixed(1)},${toY(p.carbonTonnes).toFixed(1)}`).join(' ');
    svg.appendChild(
      svgEl('polyline', {
        points: ptsAttr,
        fill: 'none',
        stroke: '#38bdf8',
        'stroke-width': 1.8,
        'stroke-dasharray': '5,3',
        opacity: 0.75,
      }),
    );
  }

  // Scatter points
  allCombos.forEach((pt) => {
    const key = `${pt.concreteId}|${pt.masonryId}|${pt.steelId}`;
    const isBase = key === baselineKey;
    const isGreen = key === greenKey;
    const cx = toX(pt.costInr);
    const cy = toY(pt.carbonTonnes);

    const circle = svgEl('circle', {
      cx,
      cy,
      r: isBase || isGreen ? 6.5 : pt.isPareto ? 4.2 : 3.1,
      fill: isGreen ? '#10b981' : isBase ? '#f97316' : pt.isPareto ? '#38bdf8' : '#64748b',
      stroke: isBase || isGreen ? '#f8fafc' : 'none',
      'stroke-width': isBase || isGreen ? 1.8 : 0,
      opacity: isBase || isGreen || pt.isPareto ? 0.95 : 0.45,
      style: 'cursor: pointer;',
    });

    const title = svgEl('title', {}, `${pt.label}\n${pt.carbonTonnes} t CO₂e | ₹${pt.costInr.toLocaleString('en-IN')} | U=${pt.uValue} W/m²K\n(Click to apply to Green Scenario)`);
    circle.appendChild(title);
    circle.addEventListener('click', () => onSelectCombo?.(pt));
    svg.appendChild(circle);
  });
}
