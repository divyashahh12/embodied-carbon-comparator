import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BUILDING_PRESETS, MASONRY_SYSTEMS } from '../public/js/lca-data.js';
import {
  computeWallUValue,
  evaluateScenario,
  compareScenarios,
  runMonteCarloComparison,
  evaluateAllCombinations,
} from '../public/js/lca-engine.js';
import {
  parseCsvRecords,
  parseAndNormalizeConcreteCsv,
  trainAndEvaluateConcreteModels,
  runKFoldCrossValidation,
  computeBenchmarkPercentile,
} from '../public/js/ml-predictor.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATA_DIR = path.resolve(__dirname, '../data');

const BASE_SEL = { concreteId: 'opc_m25', masonryId: 'burnt_clay', steelId: 'virgin_bof' };
const GREEN_SEL = { concreteId: 'ppc_flyash_30', masonryId: 'aac_block', steelId: 'eaf_recycled' };

test('computes lower thermal U-value for AAC blocks compared to burnt clay bricks', () => {
  const clay = MASONRY_SYSTEMS.find((m) => m.id === 'burnt_clay');
  const aac = MASONRY_SYSTEMS.find((m) => m.id === 'aac_block');

  const uClay = computeWallUValue(clay);
  const uAac = computeWallUValue(aac);

  assert.ok(uAac < 0.8, `Expected AAC U-value < 0.8, got ${uAac}`);
  assert.ok(uClay > 1.5, `Expected clay brick U-value > 1.5, got ${uClay}`);
  assert.ok(uAac < uClay);
});

test('green assembly achieves significant A1-A4 carbon reduction and unlocks green credits', () => {
  const comp = compareScenarios(BUILDING_PRESETS.g1_house, BASE_SEL, GREEN_SEL);

  assert.ok(comp.delta.carbonSavedKg > 15000, `Expected > 15,000 kg CO2e saved, got ${comp.delta.carbonSavedKg}`);
  assert.ok(comp.delta.carbonReductionPct > 45, `Expected > 45% reduction, got ${comp.delta.carbonReductionPct}`);
  assert.ok(comp.credits.length >= 2, 'Expected at least 2 green building credits unlocked');
  assert.ok(comp.delta.treeYearsOffset > 500);
});

test('evaluateScenario scales net wall area accurately with window-to-wall ratio', () => {
  const noWin = evaluateScenario({ ...BUILDING_PRESETS.hostel_room, windowRatioPct: 0 }, BASE_SEL);
  const halfWin = evaluateScenario({ ...BUILDING_PRESETS.hostel_room, windowRatioPct: 50 }, BASE_SEL);

  assert.equal(noWin.quantities.netWallAreaM2, 36);
  assert.equal(halfWin.quantities.netWallAreaM2, 18);
  assert.ok(halfWin.carbonKg.masonry < noWin.carbonKg.masonry);
});

test('Monte Carlo simulation returns ordered P10 <= P50 <= P90 and consistent histogram', () => {
  const mc = runMonteCarloComparison(BUILDING_PRESETS.g1_house, BASE_SEL, GREEN_SEL, 1000);

  assert.equal(mc.trials, 1000);
  assert.ok(mc.baseline.p10 <= mc.baseline.p50 && mc.baseline.p50 <= mc.baseline.p90);
  assert.ok(mc.green.p10 <= mc.green.p50 && mc.green.p50 <= mc.green.p90);
  assert.ok(mc.reductionPct.probExceeds30Pct > 90, `Expected >90% prob of >=30% cut, got ${mc.reductionPct.probExceeds30Pct}`);

  const baseSum = mc.histogram.baseBins.reduce((s, v) => s + v, 0);
  const greenSum = mc.histogram.greenBins.reduce((s, v) => s + v, 0);
  assert.equal(baseSum, 1000);
  assert.equal(greenSum, 1000);
});

test('evaluateAllCombinations returns all 75 assemblies with valid Pareto frontier', () => {
  const combos = evaluateAllCombinations(BUILDING_PRESETS.g1_house);
  assert.equal(combos.length, 75);

  const pareto = combos.filter((c) => c.isPareto);
  assert.ok(pareto.length >= 2, 'Expected multiple Pareto-optimal assemblies');
  for (const p of pareto) {
    assert.ok(p.carbonTonnes > 0 && p.costInr > 0);
  }
});

test('trains and evaluates ML concrete mix models on 80/20 split of CSV dataset', () => {
  const csvText = fs.readFileSync(path.join(DATA_DIR, 'concrete_mix_lca_dataset.csv'), 'utf8');
  const records = parseCsvRecords(csvText);
  assert.equal(records.length, 180);

  const { evaluation, predict } = trainAndEvaluateConcreteModels(records, { trainRatio: 0.8, seed: 2026 });

  assert.equal(evaluation.trainCount, 144);
  assert.equal(evaluation.testCount, 36);
  assert.ok(evaluation.strengthMetrics.r2 > 0.85, `Strength R2 too low: ${evaluation.strengthMetrics.r2}`);
  assert.ok(evaluation.carbonMetrics.r2 > 0.95, `Carbon R2 too low: ${evaluation.carbonMetrics.r2}`);
  assert.ok(evaluation.classificationAccuracyPct >= 80, `Tier accuracy too low: ${evaluation.classificationAccuracyPct}%`);

  const samplePred = predict({
    total_binder_kg_m3: 340,
    fly_ash_pct: 25,
    ggbs_pct: 25,
    water_binder_ratio: 0.42,
    rca_pct: 15,
    superplasticizer_pct: 0.7,
  });
  assert.ok(samplePred.predictedStrengthMpa > 20 && samplePred.predictedStrengthMpa < 70);
  assert.ok(samplePred.predictedCarbonKgM3 > 100 && samplePred.predictedCarbonKgM3 < 260);
});

test('computes building benchmark percentile from building_benchmark_dataset.csv', () => {
  const bldCsv = fs.readFileSync(path.join(DATA_DIR, 'building_benchmark_dataset.csv'), 'utf8');
  const buildings = parseCsvRecords(bldCsv);
  assert.equal(buildings.length, 80);

  const lowCarbonPct = computeBenchmarkPercentile(150, buildings);
  const highCarbonPct = computeBenchmarkPercentile(420, buildings);
  assert.ok(lowCarbonPct > highCarbonPct, `Expected 150 kg/m2 (${lowCarbonPct}%) > 420 kg/m2 (${highCarbonPct}%)`);
});

test('2-layer MLP and 5-fold cross-validation achieve strong generalization', () => {
  const csvText = fs.readFileSync(path.join(DATA_DIR, 'concrete_mix_lca_dataset.csv'), 'utf8');
  const records = parseCsvRecords(csvText);

  const mlpEval = trainAndEvaluateConcreteModels(records, { trainRatio: 0.8, seed: 2026, modelType: 'mlp' });
  assert.equal(mlpEval.evaluation.modelType, 'mlp');
  assert.ok(mlpEval.evaluation.strengthMetrics.r2 > 0.88, `MLP Strength R2 too low: ${mlpEval.evaluation.strengthMetrics.r2}`);
  assert.ok(mlpEval.evaluation.carbonMetrics.r2 > 0.95, `MLP Carbon R2 too low: ${mlpEval.evaluation.carbonMetrics.r2}`);

  const cv = runKFoldCrossValidation(records, { k: 5, seed: 2026, modelType: 'mlp' });
  assert.equal(cv.k, 5);
  assert.ok(cv.strengthR2.mean > 0.88, `5-Fold Strength R2 mean too low: ${cv.strengthR2.mean}`);
  assert.ok(cv.carbonR2.mean > 0.95, `5-Fold Carbon R2 mean too low: ${cv.carbonR2.mean}`);
  assert.ok(cv.accuracyPct.mean >= 85, `5-Fold Classifier Acc mean too low: ${cv.accuracyPct.mean}`);
});

test('normalizes UCI Concrete Compressive Strength CSV columns into EcoStruct schema', () => {
  const uciSample = [
    '"Cement (component 1)(kg in a m^3 mixture)","Blast Furnace Slag (component 2)(kg in a m^3 mixture)","Fly Ash (component 3)(kg in a m^3 mixture)","Water  (component 4)(kg in a m^3 mixture)","Superplasticizer (component 5)(kg in a m^3 mixture)","Coarse Aggregate  (component 6)(kg in a m^3 mixture)","Fine Aggregate (component 7)(kg in a m^3 mixture)","Age (day)","Concrete compressive strength(MPa, megapascals) "',
    '540.0,0.0,0.0,162.0,2.5,1040.0,676.0,28,79.99',
    '213.8,98.1,24.5,181.7,6.7,1066.0,785.5,28,40.27',
  ].join('\n');

  const parsed = parseAndNormalizeConcreteCsv(uciSample);
  assert.equal(parsed.schema, 'uci');
  assert.equal(parsed.records.length, 2);
  assert.equal(parsed.records[0].total_binder_kg_m3, 540);
  assert.equal(parsed.records[0].sustainability_tier, 'High-Carbon');
  assert.ok(parsed.records[1].ggbs_pct > 25);
  assert.equal(parsed.records[1].sustainability_tier, 'Balanced');
});
