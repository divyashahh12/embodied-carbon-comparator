/**
 * Pure-JS Machine Learning Engine for Concrete Mix Sustainability & Building Benchmarking.
 * Supports both native `concrete_mix_lca_dataset.csv` and UCI Concrete Compressive Strength CSVs.
 * Models:
 *  - Ridge Regression (Closed-form L2 Normal Equations)
 *  - 2-Layer MLP Neural Network (16 tanh hidden units + Adam optimizer)
 *  - Multinomial Logistic Regression (Softmax Classifier) for Sustainability Tier
 * Validation:
 *  - Deterministic Train/Test Split & 5-Fold Cross-Validation (Mean ± Std)
 */

export const TIER_CLASSES = ['Eco-Optimal', 'Balanced', 'High-Carbon'];

/**
 * Parse a CSV string (supports quoted fields) into array of objects.
 */
export function parseCsvRecords(csvText) {
  const lines = String(csvText || '')
    .trim()
    .split(/\r?\n/)
    .filter(Boolean);
  if (lines.length < 2) return [];

  const splitLine = (line) => {
    const out = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        out.push(cur.trim());
        cur = '';
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  };

  const headers = splitLine(lines[0]);
  return lines.slice(1).map((line) => {
    const vals = splitLine(line);
    const obj = {};
    headers.forEach((h, i) => {
      const raw = vals[i] ?? '';
      const num = Number(raw);
      obj[h] = raw !== '' && !Number.isNaN(num) ? num : raw;
    });
    return obj;
  });
}

/**
 * Auto-detect native schema vs. UCI Concrete Compressive Strength CSV schema and normalize rows.
 */
export function parseAndNormalizeConcreteCsv(csvText) {
  const rawRows = parseCsvRecords(csvText);
  if (rawRows.length === 0) return { schema: 'empty', records: [] };

  const sampleKeys = Object.keys(rawRows[0]);
  if ('total_binder_kg_m3' in rawRows[0] && 'strength_28d_mpa' in rawRows[0]) {
    return { schema: 'native', records: rawRows };
  }

  // Fuzzy column finder for UCI / Kaggle / custom concrete lab CSVs
  const findCol = (patterns) =>
    sampleKeys.find((k) => patterns.some((rx) => rx.test(k.toLowerCase())));

  const colCement = findCol([/^cement/, /cement\s*\(/]);
  const colSlag = findCol([/slag/, /ggbs/]);
  const colFlyAsh = findCol([/fly[\s_]*ash/]);
  const colWater = findCol([/^water/, /water\s*\(/]);
  const colSp = findCol([/superplasticizer/, /^sp$/]);
  const colAge = findCol([/^age/, /age\s*\(/]);
  const colStrength = findCol([/strength/, /compressive/, /mpa/]);

  if (!colCement || !colWater || !colStrength) {
    throw new Error(
      'CSV must contain either native EcoStruct columns or UCI concrete columns (cement, water, strength).',
    );
  }

  const normalized = rawRows
    .map((r, idx) => {
      const cement = Number(r[colCement]) || 0;
      const slag = colSlag ? Number(r[colSlag]) || 0 : 0;
      const flyAsh = colFlyAsh ? Number(r[colFlyAsh]) || 0 : 0;
      const water = Number(r[colWater]) || 160;
      const spKg = colSp ? Number(r[colSp]) || 0 : 0;
      const ageDays = colAge ? Number(r[colAge]) || 28 : 28;
      const strength = Number(r[colStrength]);

      const totalBinder = Math.max(100, cement + slag + flyAsh);
      const flyAshPct = Number(((flyAsh / totalBinder) * 100).toFixed(1));
      const ggbsPct = Number(((slag / totalBinder) * 100).toFixed(1));
      const wb = Number((water / totalBinder).toFixed(2));
      const spPct = Number(((spKg / totalBinder) * 100).toFixed(2));

      const carbon = Number((cement * 0.86 + flyAsh * 0.025 + slag * 0.075 + spKg * 1.8 + 34).toFixed(1));
      const cost = Math.round(3400 + cement * 7.2 + flyAsh * 2.1 + slag * 3.8 + spKg * 115);

      let tier = 'High-Carbon';
      if (carbon <= 215 && strength >= 25) tier = 'Eco-Optimal';
      else if (carbon <= 285 && strength >= 25) tier = 'Balanced';

      return {
        mix_id: `EXT-${String(idx + 1).padStart(3, '0')}`,
        total_binder_kg_m3: Math.round(totalBinder),
        fly_ash_pct: flyAshPct,
        ggbs_pct: ggbsPct,
        water_binder_ratio: wb,
        rca_pct: 0,
        superplasticizer_pct: spPct,
        age_days: ageDays,
        strength_28d_mpa: Number(strength.toFixed(1)),
        embodied_carbon_kg_m3: carbon,
        cost_inr_m3: cost,
        sustainability_tier: tier,
      };
    })
    .filter((r) => Number.isFinite(r.strength_28d_mpa) && r.strength_28d_mpa > 0);

  return { schema: 'uci', records: normalized };
}

function makeRng(seed = 2026) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Feature engineering capturing Abrams' curved w/b relation, OPC content, and optional curing age.
 */
export function extractMixFeatures(row) {
  const binder = Number(row.total_binder_kg_m3) || 0;
  const fa = Number(row.fly_ash_pct) || 0;
  const ggbs = Number(row.ggbs_pct) || 0;
  const wb = Number(row.water_binder_ratio) || 0.45;
  const rca = Number(row.rca_pct) || 0;
  const sp = Number(row.superplasticizer_pct) || 0;
  const ageLog = Math.log(Math.max(1, Number(row.age_days) || 28));

  const scmFrac = Math.min(0.8, (fa + ggbs) / 100);
  const opcKg = binder * (1 - scmFrac);
  const expWb = Math.exp(-1.3 * wb);

  return [binder, fa, ggbs, wb, rca, sp, opcKg, expWb, fa * binder * 0.01, ggbs * binder * 0.01, ageLog];
}

function fitScaler(X) {
  const n = X.length;
  const d = X[0].length;
  const mean = new Array(d).fill(0);
  const std = new Array(d).fill(1);

  for (const row of X) {
    for (let j = 0; j < d; j++) mean[j] += row[j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const varSum = new Array(d).fill(0);
  for (const row of X) {
    for (let j = 0; j < d; j++) {
      const diff = row[j] - mean[j];
      varSum[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    std[j] = Math.sqrt(varSum[j] / n) || 1;
  }

  return { mean, std };
}

function transformWithScaler(X, scaler) {
  return X.map((row) => row.map((v, j) => (v - scaler.mean[j]) / scaler.std[j]));
}

function solveLinearSystem(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col] || 1e-10;
    for (let c = col; c <= n; c++) M[col][c] /= diag;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }
  return M.map((row) => row[n]);
}

function fitRidgeRegressor(XScaled, y, lambda = 0.5) {
  const n = XScaled.length;
  const d = XScaled[0].length;
  const dim = d + 1;
  const XtX = Array.from({ length: dim }, () => new Array(dim).fill(0));
  const Xty = new Array(dim).fill(0);

  for (let i = 0; i < n; i++) {
    const x = [1, ...XScaled[i]];
    const yi = y[i];
    for (let a = 0; a < dim; a++) {
      Xty[a] += x[a] * yi;
      for (let b = 0; b < dim; b++) {
        XtX[a][b] += x[a] * x[b];
      }
    }
  }

  for (let j = 1; j < dim; j++) {
    XtX[j][j] += lambda;
  }

  const weights = solveLinearSystem(XtX, Xty);
  return { kind: 'ridge', bias: weights[0], weights: weights.slice(1) };
}

function predictRidgeOne(model, xScaled) {
  let sum = model.bias;
  for (let j = 0; j < model.weights.length; j++) {
    sum += model.weights[j] * xScaled[j];
  }
  return sum;
}

/**
 * 2-Layer MLP Regressor: Input(d) -> Dense(16, tanh) -> Dense(1, linear) trained with Adam.
 */
function fitMlpRegressor(XScaled, y, { hiddenSize = 14, epochs = 380, lr = 0.04, l2 = 1e-4, seed = 77 } = {}) {
  const n = XScaled.length;
  const d = XScaled[0].length;
  const rand = makeRng(seed);

  // Target standardization for stable neural optimization
  const yMean = y.reduce((a, b) => a + b, 0) / n;
  const yStd = Math.sqrt(y.reduce((s, v) => s + (v - yMean) ** 2, 0) / n) || 1;
  const yNorm = y.map((v) => (v - yMean) / yStd);

  const w1Scale = Math.sqrt(1 / d);
  const W1 = Array.from({ length: hiddenSize }, () =>
    Array.from({ length: d }, () => (rand() * 2 - 1) * w1Scale),
  );
  const b1 = new Array(hiddenSize).fill(0);
  const w2Scale = Math.sqrt(1 / hiddenSize);
  const W2 = Array.from({ length: hiddenSize }, () => (rand() * 2 - 1) * w2Scale);
  let b2 = 0;

  // Adam state
  const mW1 = Array.from({ length: hiddenSize }, () => new Array(d).fill(0));
  const vW1 = Array.from({ length: hiddenSize }, () => new Array(d).fill(0));
  const mb1 = new Array(hiddenSize).fill(0);
  const vb1 = new Array(hiddenSize).fill(0);
  const mW2 = new Array(hiddenSize).fill(0);
  const vW2 = new Array(hiddenSize).fill(0);
  let mb2 = 0;
  let vb2 = 0;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  for (let ep = 1; ep <= epochs; ep++) {
    const gW1 = Array.from({ length: hiddenSize }, () => new Array(d).fill(0));
    const gb1 = new Array(hiddenSize).fill(0);
    const gW2 = new Array(hiddenSize).fill(0);
    let gb2 = 0;

    for (let i = 0; i < n; i++) {
      const x = XScaled[i];
      const h = new Array(hiddenSize);
      for (let k = 0; k < hiddenSize; k++) {
        let z = b1[k];
        for (let j = 0; j < d; j++) z += W1[k][j] * x[j];
        h[k] = Math.tanh(z);
      }

      let out = b2;
      for (let k = 0; k < hiddenSize; k++) out += W2[k] * h[k];

      const err = (2 * (out - yNorm[i])) / n;
      gb2 += err;
      for (let k = 0; k < hiddenSize; k++) {
        gW2[k] += err * h[k];
        const dh = err * W2[k] * (1 - h[k] * h[k]);
        gb1[k] += dh;
        for (let j = 0; j < d; j++) {
          gW1[k][j] += dh * x[j];
        }
      }
    }

    const bc1 = 1 - Math.pow(beta1, ep);
    const bc2 = 1 - Math.pow(beta2, ep);

    mb2 = beta1 * mb2 + (1 - beta1) * gb2;
    vb2 = beta2 * vb2 + (1 - beta2) * gb2 * gb2;
    b2 -= (lr * (mb2 / bc1)) / (Math.sqrt(vb2 / bc2) + eps);

    for (let k = 0; k < hiddenSize; k++) {
      const gw2 = gW2[k] + l2 * W2[k];
      mW2[k] = beta1 * mW2[k] + (1 - beta1) * gw2;
      vW2[k] = beta2 * vW2[k] + (1 - beta2) * gw2 * gw2;
      W2[k] -= (lr * (mW2[k] / bc1)) / (Math.sqrt(vW2[k] / bc2) + eps);

      mb1[k] = beta1 * mb1[k] + (1 - beta1) * gb1[k];
      vb1[k] = beta2 * vb1[k] + (1 - beta2) * gb1[k] * gb1[k];
      b1[k] -= (lr * (mb1[k] / bc1)) / (Math.sqrt(vb1[k] / bc2) + eps);

      for (let j = 0; j < d; j++) {
        const gw1 = gW1[k][j] + l2 * W1[k][j];
        mW1[k][j] = beta1 * mW1[k][j] + (1 - beta1) * gw1;
        vW1[k][j] = beta2 * vW1[k][j] + (1 - beta2) * gw1 * gw1;
        W1[k][j] -= (lr * (mW1[k][j] / bc1)) / (Math.sqrt(vW1[k][j] / bc2) + eps);
      }
    }
  }

  return { kind: 'mlp', W1, b1, W2, b2, yMean, yStd };
}

function predictMlpOne(model, xScaled) {
  let out = model.b2;
  for (let k = 0; k < model.W1.length; k++) {
    let z = model.b1[k];
    for (let j = 0; j < xScaled.length; j++) z += model.W1[k][j] * xScaled[j];
    out += model.W2[k] * Math.tanh(z);
  }
  return out * model.yStd + model.yMean;
}

function predictRegressorOne(model, xScaled) {
  return model.kind === 'mlp' ? predictMlpOne(model, xScaled) : predictRidgeOne(model, xScaled);
}

function softmax(logits) {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function fitSoftmaxClassifier(XScaled, labels, { epochs = 650, lr = 0.35, reg = 0.004 } = {}) {
  const n = XScaled.length;
  const d = XScaled[0].length;
  const k = TIER_CLASSES.length;
  const yIdx = labels.map((lbl) => Math.max(0, TIER_CLASSES.indexOf(lbl)));

  const W = Array.from({ length: k }, () => new Array(d).fill(0));
  const b = new Array(k).fill(0);

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = Array.from({ length: k }, () => new Array(d).fill(0));
    const gradB = new Array(k).fill(0);

    for (let i = 0; i < n; i++) {
      const x = XScaled[i];
      const logits = W.map((wc, c) => {
        let z = b[c];
        for (let j = 0; j < d; j++) z += wc[j] * x[j];
        return z;
      });
      const probs = softmax(logits);
      const target = yIdx[i];

      for (let c = 0; c < k; c++) {
        const err = probs[c] - (c === target ? 1 : 0);
        gradB[c] += err;
        for (let j = 0; j < d; j++) {
          gradW[c][j] += err * x[j];
        }
      }
    }

    for (let c = 0; c < k; c++) {
      b[c] -= (lr * gradB[c]) / n;
      for (let j = 0; j < d; j++) {
        W[c][j] -= lr * (gradW[c][j] / n + reg * W[c][j]);
      }
    }
  }

  return { W, b, classes: TIER_CLASSES };
}

function predictSoftmaxOne(clf, xScaled) {
  const logits = clf.W.map((wc, c) => {
    let z = clf.b[c];
    for (let j = 0; j < xScaled.length; j++) z += wc[j] * xScaled[j];
    return z;
  });
  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const probMap = {};
  clf.classes.forEach((cls, i) => {
    probMap[cls] = Number(probs[i].toFixed(4));
  });
  return { predictedClass: clf.classes[bestIdx], probabilities: probMap };
}

function regressionMetrics(yTrue, yPred) {
  const n = yTrue.length;
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let ssRes = 0;
  let ssTot = 0;
  let absSum = 0;

  for (let i = 0; i < n; i++) {
    const err = yPred[i] - yTrue[i];
    ssRes += err * err;
    ssTot += (yTrue[i] - meanY) * (yTrue[i] - meanY);
    absSum += Math.abs(err);
  }

  return {
    r2: Number((ssTot > 0 ? 1 - ssRes / ssTot : 1).toFixed(4)),
    mae: Number((absSum / n).toFixed(2)),
    rmse: Number(Math.sqrt(ssRes / n).toFixed(2)),
  };
}

function evaluateSplit(trainRows, testRows, modelType = 'mlp') {
  const XTrainRaw = trainRows.map(extractMixFeatures);
  const XTestRaw = testRows.map(extractMixFeatures);
  const scaler = fitScaler(XTrainRaw);
  const XTrain = transformWithScaler(XTrainRaw, scaler);
  const XTest = transformWithScaler(XTestRaw, scaler);

  const fitReg =
    modelType === 'mlp'
      ? (y, seed) => fitMlpRegressor(XTrain, y, { seed })
      : (y) => fitRidgeRegressor(XTrain, y, 0.35);

  const strengthModel = fitReg(trainRows.map((r) => r.strength_28d_mpa), 11);
  const carbonModel = fitReg(trainRows.map((r) => r.embodied_carbon_kg_m3), 22);
  const costModel = fitReg(trainRows.map((r) => r.cost_inr_m3), 33);
  const tierClassifier = fitSoftmaxClassifier(XTrain, trainRows.map((r) => r.sustainability_tier));

  const yStrengthTest = testRows.map((r) => r.strength_28d_mpa);
  const yCarbonTest = testRows.map((r) => r.embodied_carbon_kg_m3);
  const yCostTest = testRows.map((r) => r.cost_inr_m3);

  const predStrength = XTest.map((x) => predictRegressorOne(strengthModel, x));
  const predCarbon = XTest.map((x) => predictRegressorOne(carbonModel, x));
  const predCost = XTest.map((x) => predictRegressorOne(costModel, x));

  const matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
  let correct = 0;
  testRows.forEach((row, i) => {
    const actualIdx = Math.max(0, TIER_CLASSES.indexOf(row.sustainability_tier));
    const pred = predictSoftmaxOne(tierClassifier, XTest[i]);
    const predIdx = TIER_CLASSES.indexOf(pred.predictedClass);
    matrix[actualIdx][predIdx]++;
    if (actualIdx === predIdx) correct++;
  });

  const perClass = TIER_CLASSES.map((cls, c) => {
    const tp = matrix[c][c];
    const colSum = matrix[0][c] + matrix[1][c] + matrix[2][c];
    const rowSum = matrix[c][0] + matrix[c][1] + matrix[c][2];
    const precision = colSum > 0 ? tp / colSum : 0;
    const recall = rowSum > 0 ? tp / rowSum : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      label: cls,
      support: rowSum,
      precision: Number((precision * 100).toFixed(1)),
      recall: Number((recall * 100).toFixed(1)),
      f1: Number((f1 * 100).toFixed(1)),
    };
  });

  return {
    scaler,
    strengthModel,
    carbonModel,
    costModel,
    tierClassifier,
    metrics: {
      trainCount: trainRows.length,
      testCount: testRows.length,
      strengthMetrics: regressionMetrics(yStrengthTest, predStrength),
      carbonMetrics: regressionMetrics(yCarbonTest, predCarbon),
      costMetrics: regressionMetrics(yCostTest, predCost),
      classificationAccuracyPct: Number(((correct / testRows.length) * 100).toFixed(1)),
      confusionMatrix: matrix,
      perClass,
    },
  };
}

/**
 * Deterministic Train/Test Split + Evaluation.
 */
export function trainAndEvaluateConcreteModels(
  records,
  { trainRatio = 0.8, seed = 2026, modelType = 'mlp' } = {},
) {
  if (!records || records.length < 20) {
    throw new Error('At least 20 concrete mix records are required for train/test evaluation.');
  }

  const rand = makeRng(seed);
  const indices = records.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const splitAt = Math.max(10, Math.min(records.length - 5, Math.round(records.length * trainRatio)));
  const trainRows = indices.slice(0, splitAt).map((i) => records[i]);
  const testRows = indices.slice(splitAt).map((i) => records[i]);

  const trained = evaluateSplit(trainRows, testRows, modelType);

  const predict = (inputMix) => {
    const raw = extractMixFeatures(inputMix);
    const scaled = transformWithScaler([raw], trained.scaler)[0];
    const predictedStrengthMpa = Number(
      Math.max(10, predictRegressorOne(trained.strengthModel, scaled)).toFixed(1),
    );
    const predictedCarbonKgM3 = Number(
      Math.max(60, predictRegressorOne(trained.carbonModel, scaled)).toFixed(1),
    );
    const predictedCostInrM3 = Math.round(
      Math.max(2500, predictRegressorOne(trained.costModel, scaled)),
    );
    const tierPred = predictSoftmaxOne(trained.tierClassifier, scaled);

    return {
      predictedStrengthMpa,
      predictedCarbonKgM3,
      predictedCostInrM3,
      predictedTier: tierPred.predictedClass,
      tierProbabilities: tierPred.probabilities,
    };
  };

  return {
    evaluation: {
      modelType,
      totalRows: records.length,
      trainRatio,
      ...trained.metrics,
    },
    predict,
  };
}

/**
 * 5-Fold Cross-Validation reporting Mean ± Standard Deviation across held-out folds.
 */
export function runKFoldCrossValidation(records, { k = 5, seed = 2026, modelType = 'mlp' } = {}) {
  const rand = makeRng(seed);
  const indices = records.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const folds = Array.from({ length: k }, () => []);
  indices.forEach((idx, pos) => folds[pos % k].push(records[idx]));

  const strengthR2s = [];
  const strengthMaes = [];
  const carbonR2s = [];
  const carbonMaes = [];
  const accuracies = [];

  for (let f = 0; f < k; f++) {
    const testRows = folds[f];
    const trainRows = folds.filter((_, idx) => idx !== f).flat();
    const res = evaluateSplit(trainRows, testRows, modelType);
    strengthR2s.push(res.metrics.strengthMetrics.r2);
    strengthMaes.push(res.metrics.strengthMetrics.mae);
    carbonR2s.push(res.metrics.carbonMetrics.r2);
    carbonMaes.push(res.metrics.carbonMetrics.mae);
    accuracies.push(res.metrics.classificationAccuracyPct);
  }

  const stats = (arr, decimals = 3) => {
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const std = Math.sqrt(arr.reduce((s, v) => s + (v - mean) ** 2, 0) / arr.length);
    return { mean: Number(mean.toFixed(decimals)), std: Number(std.toFixed(decimals)) };
  };

  return {
    k,
    modelType,
    strengthR2: stats(strengthR2s, 4),
    strengthMae: stats(strengthMaes, 2),
    carbonR2: stats(carbonR2s, 4),
    carbonMae: stats(carbonMaes, 2),
    accuracyPct: stats(accuracies, 1),
  };
}

/**
 * Rank a building's carbon intensity (kg CO2e/m²) against the benchmark buildings CSV.
 */
export function computeBenchmarkPercentile(carbonIntensityKgM2, buildingRecords) {
  if (!buildingRecords || buildingRecords.length === 0) return null;
  const worseOrEqual = buildingRecords.filter(
    (b) => Number(b.carbon_intensity_kg_m2) >= carbonIntensityKgM2,
  ).length;
  return Math.round((worseOrEqual / buildingRecords.length) * 100);
}
