import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATA_DIR = path.resolve(__dirname, '../data');

function makeRng(seed) {
  let s = seed >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return Math.max(1e-7, s / 4294967296);
  };
  const randn = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
  return { rand, randn };
}

function generateConcreteDataset(count = 180) {
  const { rand, randn } = makeRng(42026);
  const rows = [
    'mix_id,total_binder_kg_m3,fly_ash_pct,ggbs_pct,water_binder_ratio,rca_pct,superplasticizer_pct,strength_28d_mpa,embodied_carbon_kg_m3,cost_inr_m3,sustainability_tier',
  ];

  for (let i = 1; i <= count; i++) {
    const totalBinder = Math.round(280 + rand() * 170); // 280..450 kg/m3
    const regime = i % 3;
    let flyAshPct = 0;
    let ggbsPct = 0;
    let rcaPct = 0;

    if (regime === 0) {
      // Conventional / low SCM
      flyAshPct = Math.round(rand() * 14);
      ggbsPct = Math.round(rand() * 10);
      rcaPct = Math.round(rand() * 10);
    } else if (regime === 1) {
      // Moderate blended (PPC / medium slag)
      flyAshPct = Math.round(15 + rand() * 20);
      ggbsPct = Math.round(rand() * 22);
      rcaPct = Math.round(rand() * 25);
    } else {
      // High-SCM / circular eco mix
      flyAshPct = Math.round(10 + rand() * 25);
      ggbsPct = Math.round(20 + rand() * 35);
      rcaPct = Math.round(10 + rand() * 35);
    }

    // Cap combined SCM replacement <= 65%
    if (flyAshPct + ggbsPct > 65) {
      const scale = 65 / (flyAshPct + ggbsPct);
      flyAshPct = Math.round(flyAshPct * scale);
      ggbsPct = Math.round(ggbsPct * scale);
    }

    const wb = Number((0.36 + rand() * 0.24).toFixed(2)); // 0.36..0.60
    const spPct = Number((0.2 + Math.max(0, (0.48 - wb) * 3.5) + rand() * 0.45).toFixed(2));

    // Abrams-style strength + SCM & RCA effects + realistic batch variance
    const scmRatio = (flyAshPct + ggbsPct) / 100;
    const scmFactor = 1 - 0.16 * Math.max(0, scmRatio - 0.18) - 0.08 * (flyAshPct / 100);
    const rcaPenalty = 1 - 0.11 * (rcaPct / 100);
    const binderBoost = 1 + (totalBinder - 340) / 1300;
    const rawStrength = (108 / Math.pow(3.65, wb)) * scmFactor * rcaPenalty * binderBoost + spPct * 1.4;
    const strength28d = Number(Math.max(15, rawStrength + randn() * 1.35).toFixed(1));

    // Cradle-to-gate embodied carbon (kg CO2e/m3)
    const opcKg = totalBinder * (1 - scmRatio);
    const faKg = totalBinder * (flyAshPct / 100);
    const ggbsKg = totalBinder * (ggbsPct / 100);
    const spKg = totalBinder * (spPct / 100);
    const baseAgg = 34 - 6 * (rcaPct / 100);
    const rawCarbon = opcKg * 0.86 + faKg * 0.025 + ggbsKg * 0.075 + spKg * 1.8 + baseAgg;
    const embodiedCarbon = Number((rawCarbon * (1 + randn() * 0.025)).toFixed(1));

    // Indicative India cost (INR/m3)
    const rawCost = 3400 + opcKg * 7.2 + faKg * 2.1 + ggbsKg * 3.8 - rcaPct * 7 + spKg * 115;
    const costInr = Math.round(rawCost + randn() * 90);

    let tier = 'High-Carbon';
    if (embodiedCarbon <= 215 && strength28d >= 25) {
      tier = 'Eco-Optimal';
    } else if (embodiedCarbon <= 285 && strength28d >= 25) {
      tier = 'Balanced';
    }

    rows.push(
      [
        `MIX-${String(i).padStart(3, '0')}`,
        totalBinder,
        flyAshPct,
        ggbsPct,
        wb,
        rcaPct,
        spPct,
        strength28d,
        embodiedCarbon,
        costInr,
        tier,
      ].join(','),
    );
  }

  return rows.join('\n');
}

function generateBuildingBenchmarkDataset(count = 80) {
  const { rand, randn } = makeRng(90526);
  const typologies = ['Residential G+1', 'Hostel Block', 'Academic Building', 'Commercial Office'];
  const concretes = ['OPC M25', 'PPC 30% Fly Ash', 'GGBS 50%', '30% RCA + PPC', 'Geopolymer'];
  const masonries = ['Clay Brick', 'Fly-Ash Brick', 'AAC Block', 'Hollow Block', 'CSEB'];
  const steels = ['Primary BOF', '50% Recycled', 'EAF Recycled'];

  const cFactor = { 'OPC M25': 312, 'PPC 30% Fly Ash': 224, 'GGBS 50%': 168, '30% RCA + PPC': 214, Geopolymer: 135 };
  const mFactor = { 'Clay Brick': 82, 'Fly-Ash Brick': 34, 'AAC Block': 28, 'Hollow Block': 44, CSEB: 19 };
  const uMap = { 'Clay Brick': 2.02, 'Fly-Ash Brick': 1.88, 'AAC Block': 0.68, 'Hollow Block': 1.87, CSEB: 1.59 };
  const sFactor = { 'Primary BOF': 2.15, '50% Recycled': 1.42, 'EAF Recycled': 0.68 };

  const rows = [
    'project_id,typology,floor_area_m2,concrete_mix,masonry_system,steel_route,wall_u_value_w_m2k,carbon_intensity_kg_m2,cost_inr_m2,griha_band',
  ];

  for (let i = 1; i <= count; i++) {
    const typology = typologies[i % typologies.length];
    const floorArea = Math.round(45 + rand() * 420);
    const concrete = concretes[Math.floor(rand() * concretes.length)];
    const masonry = masonries[Math.floor(rand() * masonries.length)];
    const steel = steels[Math.floor(rand() * steels.length)];

    const concIntensity = (0.35 + rand() * 0.08) * cFactor[concrete];
    const wallIntensity = (1.55 + rand() * 0.45) * mFactor[masonry];
    const steelIntensity = (38 + rand() * 14) * sFactor[steel];
    const transportIntensity = 10 + rand() * 8;
    const totalIntensity = Number((concIntensity + wallIntensity + steelIntensity + transportIntensity + randn() * 8).toFixed(1));
    const uVal = uMap[masonry];

    const costM2 = Math.round(4650 + rand() * 950 + (concrete === 'Geopolymer' ? 350 : 0) - (steel === 'EAF Recycled' ? 120 : 0));

    let band = 'Standard';
    if (totalIntensity <= 205 && uVal <= 0.85) band = '5-Star Eco';
    else if (totalIntensity <= 265) band = '4-Star Green';
    else if (totalIntensity <= 330) band = '3-Star';

    rows.push(
      [
        `BLD-${String(i).padStart(3, '0')}`,
        `"${typology}"`,
        floorArea,
        concrete,
        masonry,
        steel,
        uVal,
        totalIntensity,
        costM2,
        band,
      ].join(','),
    );
  }

  return rows.join('\n');
}

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.writeFileSync(path.join(DATA_DIR, 'concrete_mix_lca_dataset.csv'), generateConcreteDataset(180));
fs.writeFileSync(path.join(DATA_DIR, 'building_benchmark_dataset.csv'), generateBuildingBenchmarkDataset(80));
console.log('Generated data/concrete_mix_lca_dataset.csv (180 rows) and data/building_benchmark_dataset.csv (80 rows)');
