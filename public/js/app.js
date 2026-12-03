import {
  BUILDING_PRESETS,
  CONCRETE_MIXES,
  MASONRY_SYSTEMS,
  STEEL_OPTIONS,
} from '/js/lca-data.js';
import {
  compareScenarios,
  runMonteCarloComparison,
  evaluateAllCombinations,
} from '/js/lca-engine.js';
import {
  renderBreakdownChart,
  renderMonteCarloChart,
  renderParetoChart,
} from '/js/charts.js';
import {
  TIER_CLASSES,
  parseCsvRecords,
  parseAndNormalizeConcreteCsv,
  trainAndEvaluateConcreteModels,
  runKFoldCrossValidation,
  computeBenchmarkPercentile,
} from '/js/ml-predictor.js';

const els = {
  tabButtons: document.querySelectorAll('[data-tab]'),
  comparatorTab: document.getElementById('comparatorTab'),
  predictorTab: document.getElementById('predictorTab'),
  datasetsTab: document.getElementById('datasetsTab'),
  modelAccBadge: document.getElementById('modelAccBadge'),
  datasetRowsBadge: document.getElementById('datasetRowsBadge'),
  presetButtons: document.querySelectorAll('[data-preset]'),
  floorAreaInput: document.getElementById('floorAreaInput'),
  wallAreaInput: document.getElementById('wallAreaInput'),
  wwrInput: document.getElementById('wwrInput'),
  wwrVal: document.getElementById('wwrVal'),
  concreteVolInput: document.getElementById('concreteVolInput'),
  steelKgInput: document.getElementById('steelKgInput'),
  transportInput: document.getElementById('transportInput'),
  transportVal: document.getElementById('transportVal'),
  baseConcreteSelect: document.getElementById('baseConcreteSelect'),
  baseMasonrySelect: document.getElementById('baseMasonrySelect'),
  baseSteelSelect: document.getElementById('baseSteelSelect'),
  greenConcreteSelect: document.getElementById('greenConcreteSelect'),
  greenMasonrySelect: document.getElementById('greenMasonrySelect'),
  greenSteelSelect: document.getElementById('greenSteelSelect'),
  baseSummaryChip: document.getElementById('baseSummaryChip'),
  greenSummaryChip: document.getElementById('greenSummaryChip'),
  greenNotesText: document.getElementById('greenNotesText'),
  creditsList: document.getElementById('creditsList'),
  treeOffsetVal: document.getElementById('treeOffsetVal'),
  carOffsetVal: document.getElementById('carOffsetVal'),
  mcTrialsSelect: document.getElementById('mcTrialsSelect'),
  benchmarkRankText: document.getElementById('benchmarkRankText'),
  benchmarkRankBadge: document.getElementById('benchmarkRankBadge'),
  kpiCarbonSaved: document.getElementById('kpiCarbonSaved'),
  kpiReductionPct: document.getElementById('kpiReductionPct'),
  kpiIntensity: document.getElementById('kpiIntensity'),
  kpiCostDelta: document.getElementById('kpiCostDelta'),
  kpiCostPct: document.getElementById('kpiCostPct'),
  kpiUValue: document.getElementById('kpiUValue'),
  kpiRecycledShare: document.getElementById('kpiRecycledShare'),
  breakdownChart: document.getElementById('breakdownChart'),
  monteCarloChart: document.getElementById('monteCarloChart'),
  paretoChart: document.getElementById('paretoChart'),
  mcConfidenceBadge: document.getElementById('mcConfidenceBadge'),
  mcStatsStrip: document.getElementById('mcStatsStrip'),
  boqTableBody: document.getElementById('boqTableBody'),
  autoOptimizeBtn: document.getElementById('autoOptimizeBtn'),
  exportCsvBtn: document.getElementById('exportCsvBtn'),
  printReportBtn: document.getElementById('printReportBtn'),
  // AI Predictor elements
  targetGradeSelect: document.getElementById('targetGradeSelect'),
  mlBinderInput: document.getElementById('mlBinderInput'),
  mlBinderVal: document.getElementById('mlBinderVal'),
  mlFlyAshInput: document.getElementById('mlFlyAshInput'),
  mlFlyAshVal: document.getElementById('mlFlyAshVal'),
  mlGgbsInput: document.getElementById('mlGgbsInput'),
  mlGgbsVal: document.getElementById('mlGgbsVal'),
  mlWbInput: document.getElementById('mlWbInput'),
  mlWbVal: document.getElementById('mlWbVal'),
  mlRcaInput: document.getElementById('mlRcaInput'),
  mlRcaVal: document.getElementById('mlRcaVal'),
  mlSpInput: document.getElementById('mlSpInput'),
  mlSpVal: document.getElementById('mlSpVal'),
  mlPredStrength: document.getElementById('mlPredStrength'),
  mlGradeCheck: document.getElementById('mlGradeCheck'),
  mlPredCarbon: document.getElementById('mlPredCarbon'),
  mlPredCost: document.getElementById('mlPredCost'),
  mlPredTier: document.getElementById('mlPredTier'),
  mlTierConf: document.getElementById('mlTierConf'),
  mlProbEcoBar: document.getElementById('mlProbEcoBar'),
  mlProbEcoVal: document.getElementById('mlProbEcoVal'),
  mlProbBalBar: document.getElementById('mlProbBalBar'),
  mlProbBalVal: document.getElementById('mlProbBalVal'),
  mlProbHighBar: document.getElementById('mlProbHighBar'),
  mlProbHighVal: document.getElementById('mlProbHighVal'),
  mlTrainRatioSelect: document.getElementById('mlTrainRatioSelect'),
  mlModelTypeSelect: document.getElementById('mlModelTypeSelect'),
  activeDatasetLabel: document.getElementById('activeDatasetLabel'),
  cvModelTag: document.getElementById('cvModelTag'),
  cvSummaryStrip: document.getElementById('cvSummaryStrip'),
  evalClassAcc: document.getElementById('evalClassAcc'),
  evalSplitCounts: document.getElementById('evalSplitCounts'),
  evalStrengthR2: document.getElementById('evalStrengthR2'),
  evalStrengthErr: document.getElementById('evalStrengthErr'),
  evalCarbonR2: document.getElementById('evalCarbonR2'),
  evalCarbonErr: document.getElementById('evalCarbonErr'),
  evalCostR2: document.getElementById('evalCostR2'),
  evalCostErr: document.getElementById('evalCostErr'),
  confusionMatrixBody: document.getElementById('confusionMatrixBody'),
  perClassMetricsBody: document.getElementById('perClassMetricsBody'),
  // Datasets explorer elements
  datasetViewButtons: document.querySelectorAll('[data-dataset-view]'),
  datasetTierFilter: document.getElementById('datasetTierFilter'),
  datasetPreviewHead: document.getElementById('datasetPreviewHead'),
  datasetPreviewBody: document.getElementById('datasetPreviewBody'),
  customCsvInput: document.getElementById('customCsvInput'),
  toastBanner: document.getElementById('toastBanner'),
};

const state = {
  lastSnapshot: null,
  concreteRecords: [],
  buildingRecords: [],
  mlModel: null,
  activeDatasetView: 'concrete',
};

let toastTimer = null;

function showToast(msg) {
  els.toastBanner.textContent = msg;
  els.toastBanner.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toastBanner.classList.add('hidden'), 2400);
}

function populateSelect(selectEl, items, defaultId) {
  selectEl.innerHTML = '';
  items.forEach((item) => {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = item.name;
    opt.selected = item.id === defaultId;
    selectEl.appendChild(opt);
  });
}

function getProjectConfig() {
  return {
    floorAreaM2: Number(els.floorAreaInput.value) || 120,
    wallAreaM2: Number(els.wallAreaInput.value) || 0,
    windowRatioPct: Number(els.wwrInput.value) || 0,
    concreteVolM3: Number(els.concreteVolInput.value) || 0,
    steelKg: Number(els.steelKgInput.value) || 0,
    transportKm: Number(els.transportInput.value) || 0,
  };
}

function getSelections() {
  return {
    baseline: {
      concreteId: els.baseConcreteSelect.value,
      masonryId: els.baseMasonrySelect.value,
      steelId: els.baseSteelSelect.value,
    },
    green: {
      concreteId: els.greenConcreteSelect.value,
      masonryId: els.greenMasonrySelect.value,
      steelId: els.greenSteelSelect.value,
    },
  };
}

function applyPreset(presetKey) {
  const preset = BUILDING_PRESETS[presetKey];
  if (!preset) return;
  els.floorAreaInput.value = String(preset.floorAreaM2);
  els.wallAreaInput.value = String(preset.wallAreaM2);
  els.wwrInput.value = String(preset.windowRatioPct);
  els.wwrVal.textContent = String(preset.windowRatioPct);
  els.concreteVolInput.value = String(preset.concreteVolM3);
  els.steelKgInput.value = String(preset.steelKg);
  els.transportInput.value = String(preset.transportKm);
  els.transportVal.textContent = String(preset.transportKm);

  els.presetButtons.forEach((b) => b.classList.toggle('active', b.dataset.preset === presetKey));
  updateAnalysis();
}

function updateAnalysis() {
  const project = getProjectConfig();
  const sel = getSelections();
  const trials = Number(els.mcTrialsSelect.value) || 1000;

  const comparison = compareScenarios(project, sel.baseline, sel.green);
  const mc = runMonteCarloComparison(project, sel.baseline, sel.green, trials);
  const allCombos = evaluateAllCombinations(project);

  state.lastSnapshot = { project, sel, comparison, mc };

  const { baseline, green, delta, credits } = comparison;
  els.baseSummaryChip.textContent = `${(baseline.carbonKg.total / 1000).toFixed(2)} t CO₂e • ₹${(baseline.costInr.total / 100000).toFixed(2)}L`;
  els.greenSummaryChip.textContent = `${(green.carbonKg.total / 1000).toFixed(2)} t CO₂e • ₹${(green.costInr.total / 100000).toFixed(2)}L`;
  els.greenNotesText.textContent =
    `${green.materials.concrete.notes} ${green.materials.masonry.notes}`;

  const percentile = computeBenchmarkPercentile(green.carbonKg.perM2, state.buildingRecords);
  if (percentile !== null) {
    els.benchmarkRankBadge.textContent = `Top ${Math.max(1, 100 - percentile)}%`;
    els.benchmarkRankText.textContent =
      `Green Scenario (${green.carbonKg.perM2} kg CO₂e/m²) beats ${percentile}% of ${state.buildingRecords.length} benchmark buildings.`;
  }

  els.kpiCarbonSaved.textContent = `${delta.carbonSavedTonnes >= 0 ? '−' : '+'}${Math.abs(delta.carbonSavedTonnes).toFixed(2)} t CO₂e`;
  els.kpiReductionPct.textContent = `${delta.carbonReductionPct.toFixed(1)}% vs. baseline`;
  els.kpiIntensity.textContent = `${green.carbonKg.perM2} vs. ${baseline.carbonKg.perM2}`;

  const costSign = delta.costDeltaInr <= 0 ? '−' : '+';
  els.kpiCostDelta.textContent = `${costSign}₹${Math.abs(delta.costDeltaInr).toLocaleString('en-IN')}`;
  els.kpiCostPct.textContent = `${delta.costDeltaPct >= 0 ? '+' : ''}${delta.costDeltaPct.toFixed(1)}% material cost`;

  els.kpiUValue.textContent = `${green.uValue} vs. ${baseline.uValue} W/m²K`;
  els.kpiRecycledShare.textContent = `Recycled mass share: ${green.recycledSharePct}%`;

  els.treeOffsetVal.textContent = `${delta.treeYearsOffset.toLocaleString('en-IN')} tree-yrs`;
  els.carOffsetVal.textContent = `${delta.carKmOffset.toLocaleString('en-IN')} km`;

  els.creditsList.innerHTML = '';
  if (credits.length === 0) {
    const li = document.createElement('li');
    li.className = 'muted';
    li.textContent = 'Switch to PPC/GGBS concrete, AAC/Fly-ash blocks, or EAF steel to unlock green credits.';
    els.creditsList.appendChild(li);
  } else {
    credits.forEach((c) => {
      const li = document.createElement('li');
      li.textContent = c;
      els.creditsList.appendChild(li);
    });
  }

  els.mcConfidenceBadge.textContent = `P(≥30% cut): ${mc.reductionPct.probExceeds30Pct}%`;
  els.mcStatsStrip.innerHTML = `
    <span>Base P10–P90: <strong class="mono">${mc.baseline.p10}–${mc.baseline.p90} t</strong></span>
    <span>Green P10–P90: <strong class="mono">${mc.green.p10}–${mc.green.p90} t</strong></span>
    <span>Cut 80% CI: <strong class="mono">${mc.reductionPct.p10}% to ${mc.reductionPct.p90}%</strong></span>
  `;

  renderBreakdownChart(els.breakdownChart, comparison);
  renderMonteCarloChart(els.monteCarloChart, mc);

  const baseKey = `${sel.baseline.concreteId}|${sel.baseline.masonryId}|${sel.baseline.steelId}`;
  const greenKey = `${sel.green.concreteId}|${sel.green.masonryId}|${sel.green.steelId}`;
  renderParetoChart(els.paretoChart, allCombos, baseKey, greenKey, (pt) => {
    els.greenConcreteSelect.value = pt.concreteId;
    els.greenMasonrySelect.value = pt.masonryId;
    els.greenSteelSelect.value = pt.steelId;
    showToast(`Applied Pareto point: ${pt.label}`);
    updateAnalysis();
  });

  const rows = [
    ['Concrete (A1–A3)', (baseline.carbonKg.concrete / 1000).toFixed(2), (green.carbonKg.concrete / 1000).toFixed(2), baseline.costInr.concrete, green.costInr.concrete],
    ['Masonry Walls', (baseline.carbonKg.masonry / 1000).toFixed(2), (green.carbonKg.masonry / 1000).toFixed(2), baseline.costInr.masonry, green.costInr.masonry],
    ['Reinforcement Steel', (baseline.carbonKg.steel / 1000).toFixed(2), (green.carbonKg.steel / 1000).toFixed(2), baseline.costInr.steel, green.costInr.steel],
    ['Transport (A4)', (baseline.carbonKg.transport / 1000).toFixed(2), (green.carbonKg.transport / 1000).toFixed(2), 0, 0],
  ];

  els.boqTableBody.innerHTML = '';
  rows.forEach(([label, bc, gc, bCost, gCost]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${label}</td>
      <td class="mono">${bc}</td>
      <td class="mono">${gc}</td>
      <td class="mono">${bCost ? '₹' + bCost.toLocaleString('en-IN') : '—'}</td>
      <td class="mono">${gCost ? '₹' + gCost.toLocaleString('en-IN') : '—'}</td>
    `;
    els.boqTableBody.appendChild(tr);
  });

  const totTr = document.createElement('tr');
  totTr.className = 'total-row';
  totTr.innerHTML = `
    <td>Total (A1–A4)</td>
    <td class="mono">${(baseline.carbonKg.total / 1000).toFixed(2)}</td>
    <td class="mono">${(green.carbonKg.total / 1000).toFixed(2)}</td>
    <td class="mono">₹${baseline.costInr.total.toLocaleString('en-IN')}</td>
    <td class="mono">₹${green.costInr.total.toLocaleString('en-IN')}</td>
  `;
  els.boqTableBody.appendChild(totTr);
}

function trainMlAndRenderEvaluation() {
  if (state.concreteRecords.length < 20) return;
  const trainRatio = Number(els.mlTrainRatioSelect.value) || 0.8;
  const modelType = els.mlModelTypeSelect.value || 'mlp';
  const trained = trainAndEvaluateConcreteModels(state.concreteRecords, { trainRatio, seed: 2026, modelType });
  const cv = runKFoldCrossValidation(state.concreteRecords, { k: 5, seed: 2026, modelType });
  state.mlModel = trained;

  const ev = trained.evaluation;
  els.modelAccBadge.textContent = `${ev.classificationAccuracyPct}% Acc`;
  els.evalClassAcc.textContent = `${ev.classificationAccuracyPct}%`;
  els.evalSplitCounts.textContent = `${ev.trainCount} train / ${ev.testCount} held-out test mixes`;

  els.cvModelTag.textContent = `${modelType === 'mlp' ? '2-Layer MLP' : 'Ridge'} • 5-Fold CV`;
  els.cvSummaryStrip.innerHTML = `
    <span>Strength R²: <strong class="mono">${cv.strengthR2.mean} ± ${cv.strengthR2.std}</strong> (MAE ${cv.strengthMae.mean} MPa)</span>
    <span>Carbon R²: <strong class="mono">${cv.carbonR2.mean} ± ${cv.carbonR2.std}</strong> (MAE ${cv.carbonMae.mean} kg/m³)</span>
    <span>Tier Acc: <strong class="mono">${cv.accuracyPct.mean}% ± ${cv.accuracyPct.std}%</strong></span>
  `;

  els.evalStrengthR2.textContent = `${ev.strengthMetrics.r2}`;
  els.evalStrengthErr.textContent = `MAE: ${ev.strengthMetrics.mae} MPa • RMSE: ${ev.strengthMetrics.rmse} MPa`;

  els.evalCarbonR2.textContent = `${ev.carbonMetrics.r2}`;
  els.evalCarbonErr.textContent = `MAE: ${ev.carbonMetrics.mae} • RMSE: ${ev.carbonMetrics.rmse} kg/m³`;

  els.evalCostR2.textContent = `${ev.costMetrics.r2}`;
  els.evalCostErr.textContent = `MAE: ₹${ev.costMetrics.mae} • RMSE: ₹${ev.costMetrics.rmse}`;

  // Confusion Matrix
  els.confusionMatrixBody.innerHTML = '';
  ev.confusionMatrix.forEach((row, rIdx) => {
    const tr = document.createElement('tr');
    const cells = row.map((val, cIdx) => `<td class="mono ${rIdx === cIdx ? 'cm-diag' : ''}">${val}</td>`).join('');
    tr.innerHTML = `<td><strong>${TIER_CLASSES[rIdx]}</strong></td>${cells}`;
    els.confusionMatrixBody.appendChild(tr);
  });

  // Per-Class Precision/Recall/F1
  els.perClassMetricsBody.innerHTML = '';
  ev.perClass.forEach((cls) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${cls.label}</strong></td>
      <td class="mono">${cls.support}</td>
      <td class="mono">${cls.precision}%</td>
      <td class="mono">${cls.recall}%</td>
      <td class="mono">${cls.f1}%</td>
    `;
    els.perClassMetricsBody.appendChild(tr);
  });

  updateMlPrediction();
}

function updateMlPrediction() {
  if (!state.mlModel) return;
  const mix = {
    total_binder_kg_m3: Number(els.mlBinderInput.value),
    fly_ash_pct: Number(els.mlFlyAshInput.value),
    ggbs_pct: Number(els.mlGgbsInput.value),
    water_binder_ratio: Number(els.mlWbInput.value),
    rca_pct: Number(els.mlRcaInput.value),
    superplasticizer_pct: Number(els.mlSpInput.value),
  };

  els.mlBinderVal.textContent = String(mix.total_binder_kg_m3);
  els.mlFlyAshVal.textContent = String(mix.fly_ash_pct);
  els.mlGgbsVal.textContent = String(mix.ggbs_pct);
  els.mlWbVal.textContent = mix.water_binder_ratio.toFixed(2);
  els.mlRcaVal.textContent = String(mix.rca_pct);
  els.mlSpVal.textContent = mix.superplasticizer_pct.toFixed(2);

  const pred = state.mlModel.predict(mix);
  const targetMpa = Number(els.targetGradeSelect.value) || 25;
  const passes = pred.predictedStrengthMpa >= targetMpa;

  els.mlPredStrength.textContent = `${pred.predictedStrengthMpa} MPa`;
  els.mlGradeCheck.textContent = passes
    ? `PASSES M${targetMpa} target (+${(pred.predictedStrengthMpa - targetMpa).toFixed(1)} MPa margin)`
    : `BELOW M${targetMpa} target (${(pred.predictedStrengthMpa - targetMpa).toFixed(1)} MPa)`;

  els.mlPredCarbon.textContent = `${pred.predictedCarbonKgM3} kg/m³`;
  els.mlPredCost.textContent = `₹${pred.predictedCostInrM3.toLocaleString('en-IN')}`;
  els.mlPredTier.textContent = pred.predictedTier;
  const bestProb = pred.tierProbabilities[pred.predictedTier] || 0;
  els.mlTierConf.textContent = `Confidence: ${Math.round(bestProb * 100)}%`;

  const setBar = (bar, lbl, val) => {
    const pct = Math.round((val || 0) * 100);
    bar.style.width = `${pct}%`;
    lbl.textContent = `${pct}%`;
  };
  setBar(els.mlProbEcoBar, els.mlProbEcoVal, pred.tierProbabilities['Eco-Optimal']);
  setBar(els.mlProbBalBar, els.mlProbBalVal, pred.tierProbabilities['Balanced']);
  setBar(els.mlProbHighBar, els.mlProbHighVal, pred.tierProbabilities['High-Carbon']);
}

function renderDatasetExplorer() {
  const isConcrete = state.activeDatasetView === 'concrete';
  const rows = isConcrete ? state.concreteRecords : state.buildingRecords;
  const filterKey = isConcrete ? 'sustainability_tier' : 'griha_band';

  const uniqueVals = Array.from(new Set(rows.map((r) => String(r[filterKey])))).sort();
  const prevFilter = els.datasetTierFilter.value;
  els.datasetTierFilter.innerHTML = '<option value="ALL">Filter: All Rows</option>';
  uniqueVals.forEach((v) => {
    const opt = document.createElement('option');
    opt.value = v;
    opt.textContent = v;
    opt.selected = v === prevFilter;
    els.datasetTierFilter.appendChild(opt);
  });

  const activeFilter = els.datasetTierFilter.value;
  const filtered = activeFilter === 'ALL' ? rows : rows.filter((r) => String(r[filterKey]) === activeFilter);

  if (rows.length === 0) {
    els.datasetPreviewHead.innerHTML = '';
    els.datasetPreviewBody.innerHTML = '<tr><td class="muted">Loading dataset...</td></tr>';
    return;
  }

  const cols = Object.keys(rows[0]);
  els.datasetPreviewHead.innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join('')}</tr>`;
  els.datasetPreviewBody.innerHTML = '';
  filtered.slice(0, 80).forEach((row) => {
    const tr = document.createElement('tr');
    tr.innerHTML = cols.map((c) => `<td class="mono">${row[c]}</td>`).join('');
    els.datasetPreviewBody.appendChild(tr);
  });
}

function autoOptimizeGreenMix() {
  const project = getProjectConfig();
  const sel = getSelections();
  const baseCost = compareScenarios(project, sel.baseline, sel.green).baseline.costInr.total;
  const allCombos = evaluateAllCombinations(project);

  const budgetCap = baseCost * 1.05;
  const feasible = allCombos.filter((c) => c.costInr <= budgetCap).sort((a, b) => a.carbonTonnes - b.carbonTonnes);
  const best = feasible[0] || allCombos.sort((a, b) => a.carbonTonnes - b.carbonTonnes)[0];

  els.greenConcreteSelect.value = best.concreteId;
  els.greenMasonrySelect.value = best.masonryId;
  els.greenSteelSelect.value = best.steelId;
  showToast(`Optimized within +5% budget: ${best.label}`);
  updateAnalysis();
}

function exportCsv() {
  if (!state.lastSnapshot) return;
  const { comparison, mc } = state.lastSnapshot;
  const { baseline, green, delta } = comparison;
  const lines = [
    'Metric,Baseline,Green,Delta',
    `Concrete_Mix,"${baseline.materials.concrete.name}","${green.materials.concrete.name}",`,
    `Masonry,"${baseline.materials.masonry.name}","${green.materials.masonry.name}",`,
    `Steel,"${baseline.materials.steel.name}","${green.materials.steel.name}",`,
    `Total_Carbon_kgCO2e,${baseline.carbonKg.total},${green.carbonKg.total},${-delta.carbonSavedKg}`,
    `Carbon_Intensity_kg_per_m2,${baseline.carbonKg.perM2},${green.carbonKg.perM2},${(green.carbonKg.perM2 - baseline.carbonKg.perM2).toFixed(1)}`,
    `Material_Cost_INR,${baseline.costInr.total},${green.costInr.total},${delta.costDeltaInr}`,
    `Wall_U_Value_W_m2K,${baseline.uValue},${green.uValue},${(green.uValue - baseline.uValue).toFixed(2)}`,
    `MonteCarlo_P50_tCO2e,${mc.baseline.p50},${mc.green.p50},${mc.reductionPct.p50}%`,
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `ecostruct-lca-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Exported LCA comparison CSV');
}

function bindEvents() {
  els.tabButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      els.tabButtons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const target = btn.dataset.tab;
      els.comparatorTab.classList.toggle('hidden', target !== 'comparator');
      els.predictorTab.classList.toggle('hidden', target !== 'predictor');
      els.datasetsTab.classList.toggle('hidden', target !== 'datasets');
    });
  });

  els.presetButtons.forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  [els.floorAreaInput, els.wallAreaInput, els.concreteVolInput, els.steelKgInput].forEach((input) => {
    input.addEventListener('input', updateAnalysis);
  });

  els.wwrInput.addEventListener('input', () => {
    els.wwrVal.textContent = els.wwrInput.value;
    updateAnalysis();
  });

  els.transportInput.addEventListener('input', () => {
    els.transportVal.textContent = els.transportInput.value;
    updateAnalysis();
  });

  [
    els.baseConcreteSelect,
    els.baseMasonrySelect,
    els.baseSteelSelect,
    els.greenConcreteSelect,
    els.greenMasonrySelect,
    els.greenSteelSelect,
    els.mcTrialsSelect,
  ].forEach((sel) => sel.addEventListener('change', updateAnalysis));

  // AI Predictor listeners
  [
    els.mlBinderInput,
    els.mlFlyAshInput,
    els.mlGgbsInput,
    els.mlWbInput,
    els.mlRcaInput,
    els.mlSpInput,
    els.targetGradeSelect,
  ].forEach((el) => el.addEventListener('input', updateMlPrediction));

  els.mlTrainRatioSelect.addEventListener('change', () => {
    trainMlAndRenderEvaluation();
    showToast(`Re-trained ML models (${Math.round(Number(els.mlTrainRatioSelect.value) * 100)}% split)`);
  });

  els.mlModelTypeSelect.addEventListener('change', () => {
    trainMlAndRenderEvaluation();
    showToast(`Switched regressor to ${els.mlModelTypeSelect.value === 'mlp' ? '2-Layer MLP' : 'Ridge Regression'}`);
  });

  els.customCsvInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseAndNormalizeConcreteCsv(text);
      if (parsed.records.length < 20) {
        showToast('Need at least 20 valid concrete mix rows to train');
        return;
      }
      state.concreteRecords = parsed.records;
      els.activeDatasetLabel.textContent = `${file.name} (${parsed.schema.toUpperCase()})`;
      els.datasetRowsBadge.textContent = String(state.concreteRecords.length + state.buildingRecords.length);
      trainMlAndRenderEvaluation();
      renderDatasetExplorer();
      showToast(`Loaded ${parsed.records.length} mixes (${parsed.schema.toUpperCase()} format) & re-trained`);
    } catch (err) {
      showToast(err.message);
    }
  });

  // Dataset Explorer listeners
  els.datasetViewButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      els.datasetViewButtons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeDatasetView = btn.dataset.datasetView;
      els.datasetTierFilter.value = 'ALL';
      renderDatasetExplorer();
    });
  });

  els.datasetTierFilter.addEventListener('change', renderDatasetExplorer);

  els.autoOptimizeBtn.addEventListener('click', autoOptimizeGreenMix);
  els.exportCsvBtn.addEventListener('click', exportCsv);
  els.printReportBtn.addEventListener('click', () => window.print());
}

async function loadDatasets() {
  try {
    const [concText, bldText] = await Promise.all([
      fetch('/data/concrete_mix_lca_dataset.csv').then((r) => r.text()),
      fetch('/data/building_benchmark_dataset.csv').then((r) => r.text()),
    ]);
    state.concreteRecords = parseCsvRecords(concText);
    state.buildingRecords = parseCsvRecords(bldText);
    els.datasetRowsBadge.textContent = String(state.concreteRecords.length + state.buildingRecords.length);

    trainMlAndRenderEvaluation();
    renderDatasetExplorer();
    updateAnalysis();
  } catch {
    showToast('Failed to load CSV datasets');
  }
}

function init() {
  populateSelect(els.baseConcreteSelect, CONCRETE_MIXES, 'opc_m25');
  populateSelect(els.baseMasonrySelect, MASONRY_SYSTEMS, 'burnt_clay');
  populateSelect(els.baseSteelSelect, STEEL_OPTIONS, 'virgin_bof');

  populateSelect(els.greenConcreteSelect, CONCRETE_MIXES, 'ppc_flyash_30');
  populateSelect(els.greenMasonrySelect, MASONRY_SYSTEMS, 'aac_block');
  populateSelect(els.greenSteelSelect, STEEL_OPTIONS, 'eaf_recycled');

  bindEvents();
  applyPreset('g1_house');
  loadDatasets();
}

init();
