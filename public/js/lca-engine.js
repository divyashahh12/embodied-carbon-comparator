/**
 * Civil Sustainability LCA Engine:
 *  - Cradle-to-Gate (A1-A3) + Transport (A4) Embodied Carbon & Energy
 *  - ISO 6946 Wall Thermal Transmittance (U-value)
 *  - IGBC / GRIHA Green Material Credit Readiness Estimator
 *  - 1,000-Trial Monte Carlo Uncertainty Analysis (ES 114 Probability & Statistics)
 *  - All-Combinations Pareto Frontier Explorer
 */

import {
  CONCRETE_MIXES,
  MASONRY_SYSTEMS,
  STEEL_OPTIONS,
  TRANSPORT_FACTOR_KG_PER_TKM,
  TRANSPORT_SIGMA_FRAC,
} from './lca-data.js';

export function getMaterialById(list, id) {
  return list.find((item) => item.id === id) || list[0];
}

/**
 * Compute wall thermal U-value (W/m²·K) including interior/exterior surface films and 15mm plaster.
 */
export function computeWallUValue(masonry) {
  const rsi = 0.13;
  const rso = 0.04;
  const rPlaster = (2 * 0.015) / 0.72;
  const rWall = masonry.thicknessM / masonry.thermalK;
  const totalR = rsi + rWall + rPlaster + rso;
  return Number((1 / totalR).toFixed(2));
}

/**
 * Compute deterministic LCA breakdown for one design scenario.
 */
export function evaluateScenario(project, selection) {
  const concrete = getMaterialById(CONCRETE_MIXES, selection.concreteId);
  const masonry = getMaterialById(MASONRY_SYSTEMS, selection.masonryId);
  const steel = getMaterialById(STEEL_OPTIONS, selection.steelId);

  const floorAreaM2 = Math.max(1, Number(project.floorAreaM2) || 120);
  const grossWallM2 = Math.max(0, Number(project.wallAreaM2) || 0);
  const windowFrac = Math.max(0, Math.min(0.75, (Number(project.windowRatioPct) || 0) / 100));
  const netWallAreaM2 = grossWallM2 * (1 - windowFrac);

  const concreteVolM3 = Math.max(0, Number(project.concreteVolM3) || 0);
  const steelKg = Math.max(0, Number(project.steelKg) || 0);
  const transportKm = Math.max(0, Number(project.transportKm) || 0);

  const concreteCarbonKg = concreteVolM3 * concrete.carbonKgPerM3;
  const masonryCarbonKg = netWallAreaM2 * masonry.carbonKgPerM2;
  const steelCarbonKg = steelKg * steel.carbonKgPerKg;

  const totalMassTonnes =
    (concreteVolM3 * concrete.densityKgPerM3 + netWallAreaM2 * masonry.massKgPerM2 + steelKg) / 1000;
  const transportCarbonKg = totalMassTonnes * transportKm * TRANSPORT_FACTOR_KG_PER_TKM;

  const totalCarbonKg = concreteCarbonKg + masonryCarbonKg + steelCarbonKg + transportCarbonKg;
  const totalEnergyMj =
    concreteVolM3 * concrete.energyMjPerM3 +
    netWallAreaM2 * masonry.energyMjPerM2 +
    steelKg * steel.energyMjPerKg;

  const concreteCostInr = concreteVolM3 * concrete.costInrPerM3;
  const masonryCostInr = netWallAreaM2 * masonry.costInrPerM2;
  const steelCostInr = steelKg * steel.costInrPerKg;
  const totalCostInr = concreteCostInr + masonryCostInr + steelCostInr;

  const uValue = computeWallUValue(masonry);

  // Weighted recycled content by cost/mass approximation
  const recycledMassKg =
    concreteVolM3 * concrete.densityKgPerM3 * (concrete.recycledContentPct / 100) +
    netWallAreaM2 * masonry.massKgPerM2 * (masonry.recycledContentPct / 100) +
    steelKg * (steel.recycledContentPct / 100);
  const recycledSharePct = totalMassTonnes > 0 ? (recycledMassKg / (totalMassTonnes * 1000)) * 100 : 0;

  return {
    materials: { concrete, masonry, steel },
    quantities: {
      floorAreaM2,
      netWallAreaM2: Number(netWallAreaM2.toFixed(1)),
      concreteVolM3,
      steelKg,
      transportKm,
      totalMassTonnes: Number(totalMassTonnes.toFixed(1)),
    },
    carbonKg: {
      concrete: Number(concreteCarbonKg.toFixed(1)),
      masonry: Number(masonryCarbonKg.toFixed(1)),
      steel: Number(steelCarbonKg.toFixed(1)),
      transport: Number(transportCarbonKg.toFixed(1)),
      total: Number(totalCarbonKg.toFixed(1)),
      perM2: Number((totalCarbonKg / floorAreaM2).toFixed(1)),
    },
    energyMj: {
      total: Math.round(totalEnergyMj),
      perM2: Math.round(totalEnergyMj / floorAreaM2),
    },
    costInr: {
      concrete: Math.round(concreteCostInr),
      masonry: Math.round(masonryCostInr),
      steel: Math.round(steelCostInr),
      total: Math.round(totalCostInr),
      perM2: Math.round(totalCostInr / floorAreaM2),
    },
    uValue,
    recycledSharePct: Number(recycledSharePct.toFixed(1)),
  };
}

/**
 * Deterministic PRNG + Box-Muller normal variate for reproducible Monte Carlo trials.
 */
function makeNormalRng(seed = 2026) {
  let s = seed >>> 0;
  const uniform = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return Math.max(1e-7, s / 4294967296);
  };
  return () => {
    const u1 = uniform();
    const u2 = uniform();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };
}

function sampleFactor(baseVal, sigmaFrac, z) {
  return Math.max(baseVal * 0.25, baseVal * (1 + sigmaFrac * z));
}

function percentile(sortedArr, p) {
  if (sortedArr.length === 0) return 0;
  const idx = Math.min(sortedArr.length - 1, Math.max(0, Math.floor(p * (sortedArr.length - 1))));
  return sortedArr[idx];
}

/**
 * Run Monte Carlo embodied carbon uncertainty comparison (Baseline vs. Green).
 */
export function runMonteCarloComparison(project, baselineSel, greenSel, trials = 1000) {
  const baseEval = evaluateScenario(project, baselineSel);
  const greenEval = evaluateScenario(project, greenSel);
  const randn = makeNormalRng(25110108);

  const baseSamples = new Float64Array(trials);
  const greenSamples = new Float64Array(trials);
  const reductionPctSamples = new Float64Array(trials);

  let exceed20Count = 0;
  let exceed30Count = 0;

  const bMat = baseEval.materials;
  const gMat = greenEval.materials;
  const q = baseEval.quantities;
  const bMassT = baseEval.quantities.totalMassTonnes;
  const gMassT = greenEval.quantities.totalMassTonnes;

  for (let i = 0; i < trials; i++) {
    // Shared transport factor shock + independent material factor uncertainties
    const zTrans = randn();
    const tFactor = sampleFactor(TRANSPORT_FACTOR_KG_PER_TKM, TRANSPORT_SIGMA_FRAC, zTrans);

    const bTotalKg =
      q.concreteVolM3 * sampleFactor(bMat.concrete.carbonKgPerM3, bMat.concrete.sigmaFrac, randn()) +
      q.netWallAreaM2 * sampleFactor(bMat.masonry.carbonKgPerM2, bMat.masonry.sigmaFrac, randn()) +
      q.steelKg * sampleFactor(bMat.steel.carbonKgPerKg, bMat.steel.sigmaFrac, randn()) +
      bMassT * q.transportKm * tFactor;

    const gTotalKg =
      q.concreteVolM3 * sampleFactor(gMat.concrete.carbonKgPerM3, gMat.concrete.sigmaFrac, randn()) +
      q.netWallAreaM2 * sampleFactor(gMat.masonry.carbonKgPerM2, gMat.masonry.sigmaFrac, randn()) +
      q.steelKg * sampleFactor(gMat.steel.carbonKgPerKg, gMat.steel.sigmaFrac, randn()) +
      gMassT * q.transportKm * tFactor;

    const bTonnes = bTotalKg / 1000;
    const gTonnes = gTotalKg / 1000;
    const redPct = bTonnes > 0 ? ((bTonnes - gTonnes) / bTonnes) * 100 : 0;

    baseSamples[i] = bTonnes;
    greenSamples[i] = gTonnes;
    reductionPctSamples[i] = redPct;

    if (redPct >= 20) exceed20Count++;
    if (redPct >= 30) exceed30Count++;
  }

  const baseSorted = Array.from(baseSamples).sort((a, b) => a - b);
  const greenSorted = Array.from(greenSamples).sort((a, b) => a - b);
  const redSorted = Array.from(reductionPctSamples).sort((a, b) => a - b);

  // Build shared histogram bins across both distributions
  const minVal = Math.min(baseSorted[0], greenSorted[0]);
  const maxVal = Math.max(baseSorted[trials - 1], greenSorted[trials - 1]);
  const numBins = 22;
  const span = Math.max(0.1, maxVal - minVal);
  const binWidth = span / numBins;

  const baseBins = new Array(numBins).fill(0);
  const greenBins = new Array(numBins).fill(0);
  for (let i = 0; i < trials; i++) {
    const bIdx = Math.min(numBins - 1, Math.floor((baseSamples[i] - minVal) / binWidth));
    const gIdx = Math.min(numBins - 1, Math.floor((greenSamples[i] - minVal) / binWidth));
    baseBins[bIdx]++;
    greenBins[gIdx]++;
  }

  return {
    trials,
    baseline: {
      p10: Number(percentile(baseSorted, 0.1).toFixed(2)),
      p50: Number(percentile(baseSorted, 0.5).toFixed(2)),
      p90: Number(percentile(baseSorted, 0.9).toFixed(2)),
    },
    green: {
      p10: Number(percentile(greenSorted, 0.1).toFixed(2)),
      p50: Number(percentile(greenSorted, 0.5).toFixed(2)),
      p90: Number(percentile(greenSorted, 0.9).toFixed(2)),
    },
    reductionPct: {
      p10: Number(percentile(redSorted, 0.1).toFixed(1)),
      p50: Number(percentile(redSorted, 0.5).toFixed(1)),
      p90: Number(percentile(redSorted, 0.9).toFixed(1)),
      probExceeds20Pct: Number(((exceed20Count / trials) * 100).toFixed(1)),
      probExceeds30Pct: Number(((exceed30Count / trials) * 100).toFixed(1)),
    },
    histogram: {
      minTonnes: Number(minVal.toFixed(2)),
      maxTonnes: Number(maxVal.toFixed(2)),
      binWidth: Number(binWidth.toFixed(3)),
      baseBins,
      greenBins,
    },
  };
}

/**
 * Evaluate all material combinations (5 × 5 × 3 = 75 assemblies) for Pareto analysis & Auto-Optimize.
 */
export function evaluateAllCombinations(project) {
  const results = [];
  for (const c of CONCRETE_MIXES) {
    for (const m of MASONRY_SYSTEMS) {
      for (const s of STEEL_OPTIONS) {
        const res = evaluateScenario(project, {
          concreteId: c.id,
          masonryId: m.id,
          steelId: s.id,
        });
        results.push({
          concreteId: c.id,
          masonryId: m.id,
          steelId: s.id,
          label: `${c.shortName} + ${m.shortName} + ${s.shortName}`,
          carbonTonnes: Number((res.carbonKg.total / 1000).toFixed(2)),
          costInr: res.costInr.total,
          uValue: res.uValue,
          recycledSharePct: res.recycledSharePct,
        });
      }
    }
  }

  // Mark Pareto-optimal points (non-dominated in lower carbon AND lower cost)
  for (const pt of results) {
    pt.isPareto = !results.some(
      (other) =>
        other !== pt &&
        other.carbonTonnes <= pt.carbonTonnes &&
        other.costInr <= pt.costInr &&
        (other.carbonTonnes < pt.carbonTonnes || other.costInr < pt.costInr),
    );
  }

  return results;
}

/**
 * Compare Baseline vs. Green scenario for carbon, cost, thermal U-value, and green rating credits.
 */
export function compareScenarios(project, baselineSel, greenSel) {
  const baseline = evaluateScenario(project, baselineSel);
  const green = evaluateScenario(project, greenSel);

  const carbonSavedKg = baseline.carbonKg.total - green.carbonKg.total;
  const carbonReductionPct =
    baseline.carbonKg.total > 0 ? (carbonSavedKg / baseline.carbonKg.total) * 100 : 0;
  const costDeltaInr = green.costInr.total - baseline.costInr.total;
  const costDeltaPct = baseline.costInr.total > 0 ? (costDeltaInr / baseline.costInr.total) * 100 : 0;

  // Indicative IGBC / GRIHA material & envelope credits estimate
  const credits = [];
  if (green.recycledSharePct >= 20) {
    credits.push('IGBC / GRIHA Recycled Content Material Credit (≥20% by mass)');
  }
  if (green.uValue <= 0.85) {
    credits.push('ECBC / IGBC High-Insulation Envelope Wall Credit (U ≤ 0.85 W/m²·K)');
  }
  if (carbonReductionPct >= 30) {
    credits.push('Whole-Building Embodied Carbon Reduction Benchmark (≥30% vs. OPC Baseline)');
  }

  return {
    baseline,
    green,
    delta: {
      carbonSavedKg: Number(carbonSavedKg.toFixed(1)),
      carbonSavedTonnes: Number((carbonSavedKg / 1000).toFixed(2)),
      carbonReductionPct: Number(carbonReductionPct.toFixed(1)),
      costDeltaInr: Math.round(costDeltaInr),
      costDeltaPct: Number(costDeltaPct.toFixed(1)),
      // Mature urban tree absorbs ~22 kg CO2/year; typical petrol car ~0.18 kg CO2/km
      treeYearsOffset: Math.max(0, Math.round(carbonSavedKg / 22)),
      carKmOffset: Math.max(0, Math.round(carbonSavedKg / 0.18)),
    },
    credits,
  };
}
