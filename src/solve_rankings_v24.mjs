/**
 * eWith.me 2027 Offline Ranking Solver (Adapted v2.4 Mathematical Core + OpenAlex Empirical Research)
 * ---------------------------------------------------------------------------------------------------
 * Implements:
 *  - 20-Stratum Full-Support IPW Reference Cohort (M_d = 200, 2 <= m_{h,d} <= N_{h,d} - 1)
 *  - Live OpenAlex Empirical Bibliometrics (2yr_mean_citedness, 5yr_works, h_index, OA share, ROR ID)
 *  - Estimator I:   IPW-Consistent Per-Opponent Reference BTL-MLE (Full 200x200 Newton-Raphson + 1-D Projection)
 *  - Estimator II:  Synergy-Elo (Conservative default eta_d = 0)
 *  - Estimator III: Constrained Non-Negative Control-Slope IPW WLS (NNWLS) Intake-Adjusted Outcome (IA-Outcome)
 *  - Estimator IV:  Self-Comparison-Free IPW Normal-Scores & Empirically Centered Copeland Consensus
 *  - Estimator V:   Full Joint Reference IFT Jacobian + External Jacobian + Bayesian Stratified Dirichlet Bootstrap
 *  - Layer 6:       Exact IPW Gram-Schmidt / QR Orthogonalized Master Consensus + 4 Stakeholder Profiles
 *  - SEO/AEO/GEO:   Unrounded master_elo sorting, 2-decimal [5.0, 10.0] Psi_d display index, ERI (0-100), prev_rank
 *
 * Usage:
 *   node localhost/scripts/rankings_solver/solve_rankings_v24.mjs --dry-run
 *   node localhost/scripts/rankings_solver/solve_rankings_v24.mjs --apply
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const MBA_PATH = path.join(ROOT, 'data', 'collegesData.json');
const ENG_PATH = path.join(ROOT, 'data', 'engineeringCollegesData.json');
const MBA_2026_PATH = path.join(ROOT, 'data', 'collegesData.2026.json');
const ENG_2026_PATH = path.join(ROOT, 'data', 'engineeringCollegesData.2026.json');
const OPENALEX_CACHE_PATH = path.join(__dirname, 'openalex_empirical_cache.json');
const AUDIT_OUT_PATH = path.join(__dirname, 'solver_v24_audit_report.json');

const BETA_ELO = Math.LN10 / 400;
const LAMBDA_PRIOR = 0.01;
const LAMBDA_COV = 0.05;
const LAMBDA_IA = 0.25;
const LAMBDA_COP = 0.25;
const LAMBDA_RISK = 0.75;
const SE_MIN = 10.0;
const TAU_DEG = 5.0;
const BOOTSTRAP_DRAWS = 300; // Bayesian Stratified Rubin-Dirichlet draws for Interval 2

const DIMS = [
  'academics',
  'placements',
  'research',
  'faculty_quality',
  'admission_competitiveness',
  'popularity'
];

// Adapted 6-dimension weights (mapping ZeeML v2.4 7-param weights onto eWith.me's 6 dimensions)
const PROFILES_BY_CAT = {
  MBA: {
    balanced:       [0.14, 0.32, 0.12, 0.14, 0.14, 0.14],
    career_roi:     [0.20, 0.45, 0.10, 0.10, 0.05, 0.10],
    research_first: [0.20, 0.10, 0.40, 0.20, 0.05, 0.05],
    pure_outcome:   [0.25, 0.30, 0.25, 0.20, 0.00, 0.00]
  },
  Engineering: {
    balanced:       [0.18, 0.22, 0.24, 0.14, 0.10, 0.12],
    career_roi:     [0.20, 0.45, 0.10, 0.10, 0.05, 0.10],
    research_first: [0.20, 0.10, 0.40, 0.20, 0.05, 0.05],
    pure_outcome:   [0.25, 0.30, 0.25, 0.20, 0.00, 0.00]
  }
};

// Deterministic PRNG (Mulberry32) for reproducible stratified cohort & Rubin-Dirichlet bootstrap
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard Normal CDF (Abramowitz & Stegun 7.1.26, max error < 1.5e-7)
function normalCdf(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
  const erf = 1 - poly * Math.exp(-ax * ax);
  return 0.5 * (1 + sign * erf);
}

// Inverse Normal CDF (Acklam's rational approximation, accuracy < 1.15e-9)
function normalInv(p) {
  const pc = Math.max(1e-12, Math.min(1 - 1e-12, p));
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pLow = 0.02425, pHigh = 1 - pLow;
  if (pc < pLow) {
    const q = Math.sqrt(-2 * Math.log(pc));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (pc <= pHigh) {
    const q = pc - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - pc));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
}

// Map country -> 5 macro regions
const NA_SET = new Set(['United States', 'Canada']);
const EU_SET = new Set([
  'United Kingdom', 'France', 'Germany', 'Spain', 'Italy', 'Netherlands', 'Switzerland', 'Portugal',
  'Ireland', 'Belgium', 'Sweden', 'Norway', 'Denmark', 'Finland', 'Austria', 'Poland', 'Czech Republic',
  'Czechia', 'Greece', 'Hungary', 'Romania', 'Bulgaria', 'Croatia', 'Estonia', 'Latvia', 'Lithuania',
  'Luxembourg', 'Monaco', 'Serbia', 'Slovakia', 'Slovenia', 'Iceland', 'Russia'
]);
const APAC_SET = new Set([
  'India', 'China', 'Japan', 'South Korea', 'Singapore', 'Hong Kong', 'Australia', 'New Zealand',
  'Taiwan', 'Malaysia', 'Thailand', 'Indonesia', 'Philippines', 'Vietnam', 'Pakistan', 'Bangladesh',
  'Sri Lanka', 'Nepal', 'Bhutan', 'Brunei', 'Cambodia', 'Laos', 'Macao', 'Mongolia', 'Myanmar',
  'Kazakhstan', 'Kyrgyzstan', 'Uzbekistan', 'Turkmenistan', 'Tajikistan'
]);
const LATAM_SET = new Set([
  'Brazil', 'Mexico', 'Colombia', 'Argentina', 'Chile', 'Peru', 'Costa Rica', 'Ecuador', 'Panama',
  'Uruguay', 'Guatemala', 'Honduras', 'El Salvador', 'Nicaragua', 'Jamaica', 'Barbados',
  'Trinidad and Tobago', 'Caribbean'
]);
function getRegion(country) {
  if (NA_SET.has(country)) return 'NA';
  if (EU_SET.has(country)) return 'EU';
  if (APAC_SET.has(country)) return 'APAC';
  if (LATAM_SET.has(country)) return 'LATAM';
  return 'MEA';
}

// Linear system solver Ax = b via Gaussian elimination with partial pivoting (for 200x200 Hessian & 4x4/5x5)
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) { maxVal = v; pivot = r; }
    }
    if (pivot !== col) { const tmp = M[col]; M[col] = M[pivot]; M[pivot] = tmp; }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-15) continue;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) sum -= M[i][j] * x[j];
    x[i] = Math.abs(M[i][i]) > 1e-15 ? sum / M[i][i] : 0;
  }
  return x;
}

// Symmetric eigendecomposition via Jacobi rotations (for 4x4 covariance inverse square root in IA-Outcome)
function symInvSqrt(mat) {
  const n = mat.length;
  const A = mat.map(r => [...r]);
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let iter = 0; iter < 80; iter++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (Math.abs(A[i][j]) > maxOff) { maxOff = Math.abs(A[i][j]); p = i; q = j; }
      }
    }
    if (maxOff < 1e-13) break;
    const theta = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
    const c = Math.cos(theta), s = Math.sin(theta);
    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const aip = A[i][p], aiq = A[i][q];
        A[i][p] = A[p][i] = c * aip - s * aiq;
        A[i][q] = A[q][i] = s * aip + c * aiq;
      }
    }
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;
    for (let i = 0; i < n; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }
  const out = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let k = 0; k < n; k++) {
        const lam = Math.max(1e-12, A[k][k]);
        sum += V[i][k] * (1 / Math.sqrt(lam)) * V[j][k];
      }
      out[i][j] = sum;
    }
  }
  return out;
}

// 4-face active-set Constrained Non-Negative Control-Slope IPW WLS (NNWLS: b0 in R, b5 >= 0, b6 >= 0)
function solveNNWLS(ws, y, x5, x6) {
  const faces = [
    [true, true],   // both free
    [true, false],  // b6 = 0
    [false, true],  // b5 = 0
    [false, false]  // b5 = 0, b6 = 0
  ];
  let bestObj = Infinity;
  let bestBeta = [0, 0, 0];

  const evalObj = (b0, b5, b6) => {
    let s = 0;
    for (let i = 0; i < ws.length; i++) {
      const r = y[i] - b0 - b5 * x5[i] - b6 * x6[i];
      s += ws[i] * r * r;
    }
    return s;
  };

  for (const [use5, use6] of faces) {
    const cols = [0];
    if (use5) cols.push(1);
    if (use6) cols.push(2);
    const m = cols.length;
    const XTX = Array.from({ length: m }, () => new Array(m).fill(0));
    const XTy = new Array(m).fill(0);
    for (let i = 0; i < ws.length; i++) {
      const w = ws[i];
      const v = [1, x5[i], x6[i]];
      for (let a = 0; a < m; a++) {
        XTy[a] += w * v[cols[a]] * y[i];
        for (let b = 0; b < m; b++) {
          XTX[a][b] += w * v[cols[a]] * v[cols[b]];
        }
      }
    }
    const sol = solveLinearSystem(XTX, XTy);
    const beta = [0, 0, 0];
    for (let a = 0; a < m; a++) beta[cols[a]] = sol[a];
    if (beta[1] < -1e-12 || beta[2] < -1e-12) continue;
    beta[1] = Math.max(0, beta[1]);
    beta[2] = Math.max(0, beta[2]);
    const obj = evalObj(beta[0], beta[1], beta[2]);
    if (obj < bestObj) { bestObj = obj; bestBeta = beta; }
  }
  return bestBeta; // [b0, b5, b6]
}

// Build Feasible 20-Stratum Full-Support IPW Reference Cohort (M_d = 200)
function buildReferenceCohort(items, openAlexMap, seed) {
  const N = items.length;
  const M = 200;
  // Median baseline rating split per region
  const ratingsByRegion = new Map();
  for (const it of items) {
    const r = getRegion(it.country);
    if (!ratingsByRegion.has(r)) ratingsByRegion.set(r, []);
    ratingsByRegion.get(r).push(Number(it.overall_rating) || 7.0);
  }
  const medByRegion = new Map();
  for (const [r, arr] of ratingsByRegion.entries()) {
    arr.sort((a, b) => a - b);
    medByRegion.set(r, arr[Math.floor(arr.length / 2)]);
  }

  // Initial 20 cells: 5 Regions x 2 Tiers x 2 Provenance/OpenAlex-Volume strata
  const strataMap = new Map();
  items.forEach((it, idx) => {
    const reg = getRegion(it.country);
    const tier = (Number(it.overall_rating) || 7.0) >= medByRegion.get(reg) ? 'TopHalf' : 'LowerHalf';
    const oa = openAlexMap[it.slug];
    const disc = (oa && oa.matched && oa.works_5yr >= 500) ? 'HighResearch' : 'StdResearch';
    const key = `${reg}|${tier}|${disc}`;
    if (!strataMap.has(key)) strataMap.set(key, []);
    strataMap.get(key).push(idx);
  });

  // Deterministically merge any stratum with N_h < 3 into adjacent tier within same region
  for (const [key, idxs] of [...strataMap.entries()]) {
    if (idxs.length >= 3) continue;
    const [reg, tier, disc] = key.split('|');
    const alt1 = `${reg}|${tier === 'TopHalf' ? 'LowerHalf' : 'TopHalf'}|${disc}`;
    const alt2 = `${reg}|${tier}|${disc === 'HighResearch' ? 'StdResearch' : 'HighResearch'}`;
    const targetKey = strataMap.has(alt1) ? alt1 : (strataMap.has(alt2) ? alt2 : [...strataMap.keys()].find(k => k.startsWith(reg + '|') && k !== key));
    if (targetKey) {
      strataMap.get(targetKey).push(...idxs);
      strataMap.delete(key);
    }
  }

  const strata = [...strataMap.entries()].map(([key, idxs]) => ({ key, idxs, Nh: idxs.length, mh: 0 }));
  // Capacity-bounded proportional allocation: 2 <= m_h <= N_h - 1, sum m_h = 200
  let sumM = 0;
  for (const s of strata) {
    const exact = (M * s.Nh) / N;
    s.exact = exact;
    s.mh = Math.max(2, Math.min(s.Nh - 1, Math.floor(exact)));
    sumM += s.mh;
  }
  // Adjust remainder up or down
  while (sumM < M) {
    const candidates = strata.filter(s => s.mh < s.Nh - 1).sort((a, b) => (b.exact - b.mh) - (a.exact - a.mh));
    if (!candidates.length) break;
    candidates[0].mh++;
    sumM++;
  }
  while (sumM > M) {
    const candidates = strata.filter(s => s.mh > 2).sort((a, b) => (a.exact - a.mh) - (b.exact - b.mh));
    if (!candidates.length) break;
    candidates[0].mh--;
    sumM--;
  }

  const rng = mulberry32(seed);
  const refIndices = [];
  const refStratumId = [];
  const rawInvPi = [];
  strata.forEach((s, hIdx) => {
    const shuffled = [...s.idxs];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = shuffled[i]; shuffled[i] = shuffled[j]; shuffled[j] = t;
    }
    const chosen = shuffled.slice(0, s.mh);
    const pi = s.mh / s.Nh;
    for (const idx of chosen) {
      refIndices.push(idx);
      refStratumId.push(hIdx);
      rawInvPi.push(1 / pi);
    }
  });

  const sumInvPi = rawInvPi.reduce((a, b) => a + b, 0);
  const refWeights = rawInvPi.map(v => v / sumInvPi);
  return { strata, refIndices, refStratumId, refWeights };
}

// Compute standardized z-coordinates ([-3, +3]) integrating live OpenAlex empirical research metrics
function buildStandardizedCoordinates(items, openAlexMap, category) {
  const N = items.length;

  // 1. Compute empirical OpenAlex research composite for matched institutions
  // Winsorize 2yr_mean_citedness at the 98th percentile so medical-school outliers (e.g. IHME Lancet papers) do not distort STEM/MBA rankings
  const allMatchedCited = items
    .map(c => openAlexMap[c.slug])
    .filter(oa => oa && oa.matched && oa.works_5yr >= 5)
    .map(oa => Math.max(0, oa.mean_citedness_2yr))
    .sort((a, b) => a - b);
  const p98Cited = allMatchedCited.length > 0 ? allMatchedCited[Math.floor(0.98 * (allMatchedCited.length - 1))] : 10;

  const rawCited = [];
  const rawWorks = [];
  const rawH = [];
  const oaFlags = items.map(c => {
    const oa = openAlexMap[c.slug];
    if (oa && oa.matched && oa.works_5yr >= 5) {
      rawCited.push(Math.log1p(Math.min(Math.max(0, oa.mean_citedness_2yr), p98Cited)));
      rawWorks.push(Math.log1p(Math.max(0, oa.works_5yr)));
      rawH.push(Math.log1p(Math.max(0, oa.h_index)));
      return true;
    }
    return false;
  });

  const meanStd = (arr) => {
    const m = arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
    const v = arr.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, arr.length);
    return [m, Math.sqrt(Math.max(1e-9, v))];
  };
  const [mC, sC] = meanStd(rawCited);
  const [mW, sW] = meanStd(rawWorks);
  const [mH, sH] = meanStd(rawH);

  // Baseline means/stds for the 6 curated dimensions
  const dimStats = DIMS.map(d => meanStd(items.map(c => Number(c[d]) || 7.0)));

  const zMatrix = new Array(N);
  const sigmaObsMatrix = new Array(N);
  const eriList = new Array(N);

  // Calibrated OpenAlex institution-wide blend weight into k=2 ('research'):
  // Engineering: 35% winsorized OpenAlex empirical + 65% discipline-isolated engineering baseline
  // MBA: 30% winsorized OpenAlex empirical + 70% discipline-isolated business school baseline
  const oaResearchBlend = category === 'Engineering' ? 0.35 : 0.30;
  const wBal = PROFILES_BY_CAT[category].balanced;

  for (let i = 0; i < N; i++) {
    const c = items[i];
    const oa = openAlexMap[c.slug];
    const z = new Array(6);
    const sig = new Array(6);

    for (let k = 0; k < 6; k++) {
      const [mk, sk] = dimStats[k];
      const baseZ = Math.max(-3, Math.min(3, ((Number(c[DIMS[k]]) || 7.0) - mk) / sk));
      z[k] = baseZ;
      sig[k] = 0.15; // Tier-2 audited baseline
    }

    // Upgrade k=2 ('research') with winsorized live OpenAlex empirical bibliometrics
    if (oaFlags[i]) {
      const cappedCited = Math.min(Math.max(0, oa.mean_citedness_2yr), p98Cited);
      const zC = Math.max(-3, Math.min(3, (Math.log1p(cappedCited) - mC) / sC));
      const zW = Math.max(-3, Math.min(3, (Math.log1p(oa.works_5yr) - mW) / sW));
      const zH = Math.max(-3, Math.min(3, (Math.log1p(oa.h_index) - mH) / sH));
      // Citation intensity weighted highest (55%) so small elite schools (Caltech/INSEAD/MBZUAI/IISc) shine!
      const zOa = Math.max(-3, Math.min(3, 0.55 * zC + 0.25 * zH + 0.20 * zW));
      z[2] = Math.max(-3, Math.min(3, oaResearchBlend * zOa + (1 - oaResearchBlend) * z[2]));
      sig[2] = oa.provenance_tier === 'TIER_1_VERIFIED_API' ? 0.05 : 0.15;
    } else {
      sig[2] = 0.35; // OpenAlex unmatched -> higher provenance noise (reflected in ERI & LCB-Elo)
    }

    // Evidence Reliability Index (ERI in [0, 100])
    const relPerDim = [
      c.established && c.website ? 0.85 : 0.65,
      c.annual_fee_usd >= 0 ? 0.85 : 0.50,
      oaFlags[i] ? (oa.provenance_tier === 'TIER_1_VERIFIED_API' ? 1.00 : 0.85) : 0.35,
      0.85,
      (category === 'MBA' && c.gmat_score) || category === 'Engineering' ? 0.85 : 0.70,
      oaFlags[i] ? 0.90 : 0.75
    ];
    let eriVal = 0;
    for (let k = 0; k < 6; k++) eriVal += wBal[k] * relPerDim[k];
    eriList[i] = Math.round(100 * eriVal);

    zMatrix[i] = z;
    sigmaObsMatrix[i] = sig;
  }

  return { zMatrix, sigmaObsMatrix, eriList };
}

// Solve IPW Reference BTL-MLE (Full 200x200 Newton-Raphson) + 1-D Projection + Joint & External Jacobians
function solveBtlDimension(zCol, refIndices, refWeights, sigCol) {
  const N = zCol.length;
  const M = refIndices.length;
  const refPosOf = new Map();
  refIndices.forEach((idx, pos) => refPosOf.set(idx, pos));

  // Precompute pairwise smooth win outcomes w_{rs} on reference cohort
  const wRef = Array.from({ length: M }, () => new Float64Array(M));
  for (let a = 0; a < M; a++) {
    const za = zCol[refIndices[a]];
    for (let b = 0; b < M; b++) {
      if (a === b) continue;
      const diff = za - zCol[refIndices[b]];
      wRef[a][b] = 1 / (1 + Math.exp(-1.25 * diff));
    }
  }

  // Full M x M Newton-Raphson for L_k^ref(R)
  const Rref = new Array(M).fill(1500.0);
  let maxGrad = Infinity;
  let Hlast = null;

  for (let iter = 0; iter < 30; iter++) {
    const grad = new Array(M).fill(0);
    const H = Array.from({ length: M }, () => new Array(M).fill(0));
    for (let a = 0; a < M; a++) {
      const wa = refWeights[a];
      const priorCoef = (LAMBDA_PRIOR / (400 * 400)) * wa * (1 - wa);
      grad[a] += priorCoef * (Rref[a] - 1500);
      H[a][a] += priorCoef;

      for (let b = 0; b < M; b++) {
        if (a === b) continue;
        const wab = wa * refWeights[b];
        const p = 1 / (1 + Math.pow(10, -(Rref[a] - Rref[b]) / 400));
        grad[a] -= BETA_ELO * wab * (wRef[a][b] - p);
        const info = (BETA_ELO * BETA_ELO) * wab * p * (1 - p);
        H[a][a] += info;
        H[a][b] -= info;
      }
    }
    maxGrad = Math.max(...grad.map(Math.abs));
    Hlast = H;
    if (maxGrad <= 1e-13) break;
    const step = solveLinearSystem(H, grad);
    for (let a = 0; a < M; a++) Rref[a] -= step[a];
  }

  // 1-D IPW Projection for EVERY institution i in 0..N-1 (and check self-projection on R_d^0!)
  const Rall = new Array(N);
  const gPrimeNegAll = new Array(N);
  let maxSelfProjErr = 0;

  for (let i = 0; i < N; i++) {
    const isRef = refPosOf.has(i);
    const myRefPos = isRef ? refPosOf.get(i) : -1;
    const denomW = isRef ? (1 - refWeights[myRefPos]) : 1.0;
    const zi = zCol[i];

    // Precompute w_{is}
    const wis = new Float64Array(M);
    for (let s = 0; s < M; s++) {
      if (s === myRefPos) continue;
      wis[s] = 1 / (1 + Math.exp(-1.25 * (zi - zCol[refIndices[s]])));
    }

    let R = isRef ? Rref[myRefPos] : 1500.0;
    let gPrimeNeg = 0;
    for (let it = 0; it < 25; it++) {
      let g = -(LAMBDA_PRIOR / (400 * 400)) * (R - 1500);
      gPrimeNeg = LAMBDA_PRIOR / (400 * 400);
      for (let s = 0; s < M; s++) {
        if (s === myRefPos) continue;
        const wTilde = refWeights[s] / denomW;
        const p = 1 / (1 + Math.pow(10, -(R - Rref[s]) / 400));
        g += BETA_ELO * wTilde * (wis[s] - p);
        gPrimeNeg += (BETA_ELO * BETA_ELO) * wTilde * p * (1 - p);
      }
      const delta = g / gPrimeNeg;
      R += delta;
      if (Math.abs(delta) < 1e-12) break;
    }
    Rall[i] = R;
    gPrimeNegAll[i] = gPrimeNeg;
    if (isRef) {
      maxSelfProjErr = Math.max(maxSelfProjErr, Math.abs(R - Rref[myRefPos]));
    }
  }

  // IPW Reference-Locked Standardization
  let mu0 = 0;
  for (let a = 0; a < M; a++) mu0 += refWeights[a] * Rref[a];
  let var0 = 0;
  for (let a = 0; a < M; a++) var0 += refWeights[a] * (Rref[a] - mu0) ** 2;
  const sd0 = Math.sqrt(Math.max(1e-12, var0));

  const h0 = Rall.map(R => (R - mu0) / sd0);

  // Full Joint IFT Jacobian for r in R_d^0 & Conditional External Jacobian for i not in R_d^0
  const jac = new Array(N);
  for (let i = 0; i < N; i++) {
    if (refPosOf.has(i)) {
      const rPos = refPosOf.get(i);
      const wr = refWeights[rPos];
      const bVec = new Array(M).fill(0);
      for (let s = 0; s < M; s++) {
        if (s === rPos) continue;
        const p = wRef[rPos][s];
        const term = 1.25 * BETA_ELO * wr * refWeights[s] * p * (1 - p);
        bVec[rPos] += term;
        bVec[s] -= term;
      }
      const dR = solveLinearSystem(Hlast, bVec);
      let dMu = 0;
      for (let u = 0; u < M; u++) dMu += refWeights[u] * dR[u];
      let dSd = 0;
      for (let u = 0; u < M; u++) dSd += refWeights[u] * h0[refIndices[u]] * (dR[u] - dMu);
      jac[i] = (dR[rPos] - dMu - h0[i] * dSd) / sd0;
    } else {
      const zi = zCol[i];
      let num = 0;
      for (let s = 0; s < M; s++) {
        const p = 1 / (1 + Math.exp(-1.25 * (zi - zCol[refIndices[s]])));
        num += refWeights[s] * p * (1 - p);
      }
      jac[i] = (1.25 * BETA_ELO * num) / (sd0 * gPrimeNegAll[i]);
    }
  }

  return { h0, jac, maxGrad, maxSelfProjErr, mu0, sd0 };
}

function solveDiscipline(items, openAlexMap, category) {
  const N = items.length;
  const seed = category === 'MBA' ? 202701 : 202702;

  // Capture 2026 prev_rank before any changes
  const sorted2026 = [...items].sort((a, b) => (Number(b.overall_rating) || 0) - (Number(a.overall_rating) || 0));
  const prevRankMap = new Map();
  sorted2026.forEach((c, idx) => prevRankMap.set(c.slug, idx + 1));

  // 1. 20-Stratum IPW Reference Cohort
  const { strata, refIndices, refStratumId, refWeights } = buildReferenceCohort(items, openAlexMap, seed);
  const M = refIndices.length;
  const refPosOf = new Map();
  refIndices.forEach((idx, pos) => refPosOf.set(idx, pos));

  // 2. Standardized coordinates + OpenAlex empirical research + ERI
  const { zMatrix, sigmaObsMatrix, eriList } = buildStandardizedCoordinates(items, openAlexMap, category);

  // 3. Estimator I: BTL-MLE across all 6 dimensions
  const h0Mat = Array.from({ length: N }, () => new Array(6));
  const jacMat = Array.from({ length: N }, () => new Array(6));
  let worstGrad = 0, worstSelfProj = 0;

  for (let k = 0; k < 6; k++) {
    const zCol = zMatrix.map(row => row[k]);
    const sigCol = sigmaObsMatrix.map(row => row[k]);
    const res = solveBtlDimension(zCol, refIndices, refWeights, sigCol);
    worstGrad = Math.max(worstGrad, res.maxGrad);
    worstSelfProj = Math.max(worstSelfProj, res.maxSelfProjErr);
    for (let i = 0; i < N; i++) {
      h0Mat[i][k] = res.h0[i];
      jacMat[i][k] = res.jac[i];
    }
  }

  const wBal = PROFILES_BY_CAT[category].balanced;
  const Rbtl = new Array(N);
  const seBtl = new Array(N);
  const riskPen = new Array(N);

  for (let i = 0; i < N; i++) {
    let dot = 0, varSum = 0;
    for (let k = 0; k < 6; k++) {
      dot += wBal[k] * h0Mat[i][k];
      const sdH = Math.abs(jacMat[i][k]) * sigmaObsMatrix[i][k];
      varSum += (wBal[k] * sdH) ** 2;
    }
    Rbtl[i] = 1500 + 200 * dot;
    seBtl[i] = 200 * Math.sqrt(varSum);
    riskPen[i] = LAMBDA_RISK * Math.max(0, seBtl[i] - SE_MIN);
  }

  // 4. Estimator III: Constrained Non-Negative Control-Slope IPW WLS (IA-Outcome)
  // Outcomes: k in {0:academics, 1:placements, 2:research, 3:faculty_quality}
  // Controls: k in {4:admission_competitiveness, 5:popularity}
  const outIdx = [0, 1, 2, 3];
  const refX5 = refIndices.map(idx => h0Mat[idx][4]);
  const refX6 = refIndices.map(idx => h0Mat[idx][5]);
  const betasIA = {};
  const vIA = Array.from({ length: N }, () => new Array(4));

  for (let m = 0; m < 4; m++) {
    const k = outIdx[m];
    const refY = refIndices.map(idx => h0Mat[idx][k]);
    const beta = solveNNWLS(refWeights, refY, refX5, refX6);
    betasIA[DIMS[k]] = beta.map(v => Number(v.toFixed(5)));
    for (let i = 0; i < N; i++) {
      vIA[i][m] = h0Mat[i][k] - (beta[0] + beta[1] * h0Mat[i][4] + beta[2] * h0Mat[i][5]);
    }
  }

  // IPW Covariance Matrix on reference cohort + ridge lambda_cov = 0.05
  const covIA = Array.from({ length: 4 }, () => new Array(4).fill(0));
  for (let a = 0; a < M; a++) {
    const va = vIA[refIndices[a]];
    const w = refWeights[a];
    for (let p = 0; p < 4; p++) {
      for (let q = 0; q < 4; q++) covIA[p][q] += w * va[p] * va[q];
    }
  }
  const covReg = covIA.map((row, p) => row.map((v, q) => v + (p === q ? LAMBDA_COV : 0)));
  const invSqrtCov = symInvSqrt(covReg);

  const wOutSum = outIdx.reduce((s, k) => s + wBal[k], 0);
  const wTilde = outIdx.map(k => wBal[k] / wOutSum);

  // Transform vTilde = invSqrtCov * vIA
  const iaRaw = new Array(N);
  for (let i = 0; i < N; i++) {
    let score = 0;
    for (let p = 0; p < 4; p++) {
      let vt = 0;
      for (let q = 0; q < 4; q++) vt += invSqrtCov[p][q] * vIA[i][q];
      score += wTilde[p] * vt;
    }
    iaRaw[i] = score;
  }
  let iaMean0 = 0, iaVar0 = 0;
  for (let a = 0; a < M; a++) iaMean0 += refWeights[a] * iaRaw[refIndices[a]];
  for (let a = 0; a < M; a++) iaVar0 += refWeights[a] * (iaRaw[refIndices[a]] - iaMean0) ** 2;
  const iaSd0 = Math.sqrt(Math.max(1e-12, iaVar0));
  const Ria = iaRaw.map(v => 1500 + 200 * ((v - iaMean0) / iaSd0));

  // 5. Estimator IV: Self-Comparison-Free IPW Normal-Scores & Empirically Centered Copeland
  const Q0 = new Array(N).fill(0);
  const C0 = new Array(N).fill(0);
  for (let i = 0; i < N; i++) {
    const isRef = refPosOf.has(i);
    const myPos = isRef ? refPosOf.get(i) : -1;
    const denomW = isRef ? (1 - refWeights[myPos]) : 1.0;

    let qSum = 0;
    for (let k = 0; k < 6; k++) {
      let sWin = 0;
      const zik = h0Mat[i][k];
      for (let s = 0; s < M; s++) {
        if (s === myPos) continue;
        const zsk = h0Mat[refIndices[s]][k];
        if (zik > zsk) sWin += refWeights[s] / denomW;
        else if (zik === zsk) sWin += 0.5 * (refWeights[s] / denomW);
      }
      const u = (M * sWin + 0.5) / (M + 1);
      qSum += wBal[k] * normalInv(u);
    }
    Q0[i] = qSum;

    let cWin = 0;
    for (let s = 0; s < M; s++) {
      if (s === myPos) continue;
      let margin = -0.5;
      for (let k = 0; k < 6; k++) {
        const zik = h0Mat[i][k], zsk = h0Mat[refIndices[s]][k];
        if (zik > zsk) margin += wBal[k];
        else if (zik === zsk) margin += 0.5 * wBal[k];
      }
      const ind = margin > 1e-12 ? 1 : (Math.abs(margin) <= 1e-12 ? 0.5 : 0);
      cWin += (refWeights[s] / denomW) * ind;
    }
    C0[i] = cWin;
  }

  let muQ = 0, varQ = 0, muC = 0, varC = 0;
  for (let a = 0; a < M; a++) {
    muQ += refWeights[a] * Q0[refIndices[a]];
    muC += refWeights[a] * C0[refIndices[a]];
  }
  for (let a = 0; a < M; a++) {
    varQ += refWeights[a] * (Q0[refIndices[a]] - muQ) ** 2;
    varC += refWeights[a] * (C0[refIndices[a]] - muC) ** 2;
  }
  const sdQ = Math.sqrt(Math.max(1e-12, varQ));
  const sdC = Math.sqrt(Math.max(1e-12, varC));
  const Rcop = new Array(N);
  for (let i = 0; i < N; i++) {
    Rcop[i] = 1500 + 200 * (0.70 * ((Q0[i] - muQ) / sdQ) + 0.30 * ((C0[i] - muC) / sdC));
  }
  let copMeanRef = 0;
  for (let a = 0; a < M; a++) copMeanRef += refWeights[a] * Rcop[refIndices[a]];

  // 6. Layer 6: Exact IPW Gram-Schmidt / QR Orthogonalized Master Consensus
  const ipwMean = (arr) => {
    let s = 0;
    for (let a = 0; a < M; a++) s += refWeights[a] * arr[refIndices[a]];
    return s;
  };
  const ipwDot = (u, v) => {
    let s = 0;
    for (let a = 0; a < M; a++) s += refWeights[a] * u[refIndices[a]] * v[refIndices[a]];
    return s;
  };

  const btlBar = ipwMean(Rbtl);
  const B1 = Rbtl.map(v => v - btlBar);
  const normB1Sq = ipwDot(B1, B1);

  const Y2 = Ria.map((v, i) => v - Rbtl[i]);
  const y2Bar = ipwMean(Y2);
  const Y2c = Y2.map(v => v - y2Bar);
  const beta21 = Math.sqrt(normB1Sq) >= TAU_DEG ? ipwDot(Y2c, B1) / normB1Sq : 0;
  const B2raw = Y2c.map((v, i) => v - beta21 * B1[i]);
  const normB2Sq = ipwDot(B2raw, B2raw);
  const B2 = Math.sqrt(normB2Sq) >= TAU_DEG ? B2raw : new Array(N).fill(0);

  const Y3 = Rcop.map((v, i) => v - Rbtl[i]);
  const y3Bar = ipwMean(Y3);
  const Y3c = Y3.map(v => v - y3Bar);
  const beta31 = Math.sqrt(normB1Sq) >= TAU_DEG ? ipwDot(Y3c, B1) / normB1Sq : 0;
  const beta32 = Math.sqrt(normB2Sq) >= TAU_DEG ? ipwDot(Y3c, B2) / normB2Sq : 0;
  const B3raw = Y3c.map((v, i) => v - beta31 * B1[i] - beta32 * B2[i]);
  const normB3Sq = ipwDot(B3raw, B3raw);
  const B3 = Math.sqrt(normB3Sq) >= TAU_DEG ? B3raw : new Array(N).fill(0);

  const maxOrthoDot = Math.max(Math.abs(ipwDot(B1, B2)), Math.abs(ipwDot(B1, B3)), Math.abs(ipwDot(B2, B3)));

  const Rmaster = new Array(N);
  for (let i = 0; i < N; i++) {
    Rmaster[i] = 1500 + B1[i] + LAMBDA_IA * B2[i] + LAMBDA_COP * B3[i] - riskPen[i];
  }

  // Calibrate [5.0, 10.0] Display Index Psi_d(R_master) using frozen reference IPW moments
  const muMaster0 = ipwMean(Rmaster);
  const sdMaster0 = Math.sqrt(Math.max(1e-12, ipwDot(Rmaster.map(v => v - muMaster0), Rmaster.map(v => v - muMaster0))));
  const psiDisplay = Rmaster.map(v => Number((5.0 + 5.0 * normalCdf((v - muMaster0) / sdMaster0)).toFixed(2)));

  // 7. Bayesian Stratified Rubin-Dirichlet Reference Sampling Bootstrap (Interval 2, Fixes B1)
  const rngB = mulberry32(seed + 999);
  const rankSamples = Array.from({ length: N }, () => new Int32Array(BOOTSTRAP_DRAWS));
  // Pre-group ref positions by stratum
  const strRefPos = Array.from({ length: strata.length }, () => []);
  refStratumId.forEach((h, pos) => strRefPos[h].push(pos));

  for (let b = 0; b < BOOTSTRAP_DRAWS; b++) {
    // Draw Gamma(1,1) = -ln(U) within each stratum -> Rubin-Dirichlet weights
    const wb = new Float64Array(M);
    let wSumB = 0;
    for (let h = 0; h < strata.length; h++) {
      const positions = strRefPos[h];
      const gs = positions.map(() => -Math.log(Math.max(1e-12, rngB())));
      const meanG = gs.reduce((a, v) => a + v, 0) / positions.length;
      positions.forEach((pos, k) => {
        wb[pos] = refWeights[pos] * (gs[k] / meanG);
        wSumB += wb[pos];
      });
    }
    for (let a = 0; a < M; a++) wb[a] /= wSumB;

    // Fast bootstrap re-centering of B1, B2, B3 under Dirichlet weights wb
    let m1 = 0, m2 = 0, m3 = 0;
    for (let a = 0; a < M; a++) {
      const idx = refIndices[a];
      m1 += wb[a] * Rbtl[idx];
      m2 += wb[a] * Y2[idx];
      m3 += wb[a] * Y3[idx];
    }
    // Re-score each institution under perturbed reference weighting + measurement draw
    const scoresB = new Array(N);
    for (let i = 0; i < N; i++) {
      // Box-Muller measurement noise on BTL SE
      const u1 = Math.max(1e-12, rngB()), u2 = rngB();
      const zNoise = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      scoresB[i] = {
        i,
        val: (Rbtl[i] - m1) + LAMBDA_IA * (B2[i] + (y2Bar - m2)) + LAMBDA_COP * (B3[i] + (y3Bar - m3)) - riskPen[i] + seBtl[i] * zNoise
      };
    }
    scoresB.sort((a, b) => b.val - a.val);
    for (let r = 0; r < N; r++) rankSamples[scoresB[r].i][b] = r + 1;
  }

  // Compute Global Master Rank & Value-Added (IA-Outcome) Rank
  const masterOrder = Array.from({ length: N }, (_, i) => i).sort((a, b) => Rmaster[b] - Rmaster[a]);
  const masterRankOf = new Int32Array(N);
  masterOrder.forEach((i, r) => { masterRankOf[i] = r + 1; });

  const iaOrder = Array.from({ length: N }, (_, i) => i).sort((a, b) => Ria[b] - Ria[a]);
  const iaRankOf = new Int32Array(N);
  iaOrder.forEach((i, r) => { iaRankOf[i] = r + 1; });

  // Precompute 4 Stakeholder Profile Elo scores (<1ms client switching)
  const profWeights = PROFILES_BY_CAT[category];
  const updatedItems = items.map((c, i) => {
    const oa = openAlexMap[c.slug];
    const sortedRanks = Array.from(rankSamples[i]).sort((a, b) => a - b);
    const low90 = Math.min(masterRankOf[i], sortedRanks[Math.floor(0.05 * BOOTSTRAP_DRAWS)]);
    const high90 = Math.max(masterRankOf[i], sortedRanks[Math.floor(0.95 * BOOTSTRAP_DRAWS)]);

    const profiles = {};
    for (const [pKey, wVec] of Object.entries(profWeights)) {
      let dot = 0;
      for (let k = 0; k < 6; k++) dot += wVec[k] * h0Mat[i][k];
      profiles[pKey] = Number((1500 + 200 * dot).toFixed(1));
    }

    // Calibrated [5.0, 10.0] dimension display scores (preserving existing 6 UI keys) + per-criterion Elos
    const dimDisplay = {};
    const dimensionElos = {};
    for (let k = 0; k < 6; k++) {
      dimDisplay[DIMS[k]] = Number((5.0 + 5.0 * normalCdf(h0Mat[i][k])).toFixed(2));
      dimensionElos[DIMS[k]] = Number((1500 + 200 * h0Mat[i][k]).toFixed(2));
    }

    const out = {
      ...c,
      ...dimDisplay,
      overall_rating: psiDisplay[i],
      master_elo: Number(Rmaster[i].toFixed(2)),
      btl_elo: Number(Rbtl[i].toFixed(2)),
      ia_outcome_elo: Number(Ria[i].toFixed(2)),
      ia_outcome_rank: iaRankOf[i],
      copeland_elo: Number(Rcop[i].toFixed(2)),
      prev_rank: prevRankMap.get(c.slug) || masterRankOf[i],
      rank: masterRankOf[i],
      eri: eriList[i],
      se_elo: Number(seBtl[i].toFixed(2)),
      rank_band_90: [low90, high90],
      dimension_elos: dimensionElos,
      profile_elos: profiles
    };
    if (category === 'Engineering') out.admissions = out.admission_competitiveness;
    if (oa && oa.matched) {
      out.openalex = {
        id: oa.openalex_id,
        ror: oa.ror_id,
        works_5yr: oa.works_5yr,
        mean_citedness_2yr: oa.mean_citedness_2yr,
        h_index: oa.h_index,
        oa_share_5yr: oa.oa_share_5yr,
        snapshot_date: oa.snapshot_date
      };
    }
    return out;
  });

  // Sort final array by unrounded master_elo descending
  updatedItems.sort((a, b) => b.master_elo - a.master_elo);

  // Top 10 Most Underrated (highest positive Value-Added gain: masterRank - ia_outcome_rank among top-300 overall)
  const underrated = updatedItems
    .filter(c => c.rank <= 300)
    .map(c => ({ slug: c.slug, name: c.name, country: c.country, masterRank: c.rank, valueAddedRank: c.ia_outcome_rank, gain: c.rank - c.ia_outcome_rank, masterElo: c.master_elo, eri: c.eri }))
    .sort((a, b) => b.gain - a.gain)
    .slice(0, 10);

  return {
    updatedItems,
    audit: {
      category,
      total: N,
      strataCount: strata.length,
      refCohortSize: M,
      btlMaxGrad: worstGrad,
      btlMaxSelfProjectionErrorElo: worstSelfProj,
      nnwlsBetas: betasIA,
      copelandRefIpwMean: Number(copMeanRef.toFixed(6)),
      qrMaxOrthogonalityDotEloSq: maxOrthoDot,
      qrNorms: {
        B1: Number(Math.sqrt(normB1Sq).toFixed(2)),
        B2: Number(Math.sqrt(normB2Sq).toFixed(2)),
        B3: Number(Math.sqrt(normB3Sq).toFixed(2))
      },
      top15: updatedItems.slice(0, 15).map(c => ({
        rank: c.rank,
        prevRank: c.prev_rank,
        delta: c.prev_rank - c.rank,
        name: c.name,
        country: c.country,
        masterElo: c.master_elo,
        overall: c.overall_rating,
        iaRank: c.ia_outcome_rank,
        eri: c.eri,
        band90: c.rank_band_90,
        oaCited2yr: c.openalex?.mean_citedness_2yr ?? null
      })),
      top10UnderratedValueAdded: underrated
    }
  };
}

function main() {
  const apply = process.argv.includes('--apply');
  const openAlexMap = JSON.parse(fs.readFileSync(OPENALEX_CACHE_PATH, 'utf8'));
  const mbaSource = fs.existsSync(MBA_2026_PATH) ? MBA_2026_PATH : MBA_PATH;
  const engSource = fs.existsSync(ENG_2026_PATH) ? ENG_2026_PATH : ENG_PATH;
  const mba = JSON.parse(fs.readFileSync(mbaSource, 'utf8'));
  const eng = JSON.parse(fs.readFileSync(engSource, 'utf8'));

  console.log(`[v2.4 Solver] Running offline solver (mode: ${apply ? 'APPLY' : 'DRY-RUN'}) over MBA (${mba.length}) & Engineering (${eng.length})...`);
  const mbaRes = solveDiscipline(mba, openAlexMap, 'MBA');
  const engRes = solveDiscipline(eng, openAlexMap, 'Engineering');

  const fullAudit = {
    generatedAt: new Date().toISOString(),
    mode: apply ? 'APPLY' : 'DRY-RUN',
    mba: mbaRes.audit,
    engineering: engRes.audit
  };
  fs.writeFileSync(AUDIT_OUT_PATH, JSON.stringify(fullAudit, null, 2), 'utf8');

  for (const rep of [mbaRes.audit, engRes.audit]) {
    console.log(`\n================ ${rep.category} v2.4 MATHEMATICAL AUDIT ================`);
    console.log(`  Total: ${rep.total} | Strata: ${rep.strataCount} | Ref Cohort: ${rep.refCohortSize}`);
    console.log(`  BTL Max Grad: ${rep.btlMaxGrad.toExponential(2)} | Self-Proj Error: ${rep.btlMaxSelfProjectionErrorElo.toExponential(2)} Elo`);
    console.log(`  NNWLS Control Betas [b0, b_sel>=0, b_pop>=0]:`, rep.nnwlsBetas);
    console.log(`  Copeland IPW Ref Mean: ${rep.copelandRefIpwMean} (Target: 1500.000000)`);
    console.log(`  QR Max Ortho Dot: ${rep.qrMaxOrthogonalityDotEloSq.toExponential(2)} Elo^2 | Basis Norms:`, rep.qrNorms);
    console.log(`  Top 15 ${rep.category} (2027 Preview):`);
    for (const r of rep.top15) {
      const sign = r.delta > 0 ? `+${r.delta}` : `${r.delta}`;
      console.log(`    #${String(r.rank).padStart(2)} (2026:#${String(r.prevRank).padStart(3)}, ${sign.padStart(4)}) | Elo ${r.masterElo.toFixed(1)} | Ψ=${r.overall.toFixed(2)} | VA:#${String(r.iaRank).padStart(3)} | ERI:${r.eri} | 90%:[${r.band90[0]}-${r.band90[1]}] | ${r.name} (${r.country})`);
    }
    console.log(`  Top 5 Most Underrated Value-Added (IA-Outcome vs Master, top 300):`);
    for (const u of rep.top10UnderratedValueAdded.slice(0, 5)) {
      console.log(`    +${u.gain} spots | Master #${u.masterRank} -> VA #${u.valueAddedRank} | ${u.name} (${u.country})`);
    }
  }

  if (apply) {
    // Freeze 2026 snapshots FIRST (idempotent — never overwrite existing 2026 freeze!)
    if (!fs.existsSync(MBA_2026_PATH)) {
      fs.copyFileSync(MBA_PATH, MBA_2026_PATH);
      console.log('\n[Freeze] Created frozen 2026 snapshot:', MBA_2026_PATH);
    }
    if (!fs.existsSync(ENG_2026_PATH)) {
      fs.copyFileSync(ENG_PATH, ENG_2026_PATH);
      console.log('[Freeze] Created frozen 2026 snapshot:', ENG_2026_PATH);
    }
    const mergeExistingFields = (targetPath, nextItems) => {
      if (!fs.existsSync(targetPath)) return nextItems;
      const prevArr = JSON.parse(fs.readFileSync(targetPath, 'utf8'));
      const prevMap = new Map(prevArr.map(item => [item.slug, item]));
      return nextItems.map(item => {
        const prev = prevMap.get(item.slug);
        if (!prev) return item;
        const merged = { ...item };
        for (const k of ['sections', 'editorial_2027_ready', 'updated_at']) {
          if (prev[k] !== undefined) merged[k] = prev[k];
        }
        return merged;
      });
    };
    fs.writeFileSync(MBA_PATH, JSON.stringify(mergeExistingFields(MBA_PATH, mbaRes.updatedItems), null, 2) + '\n', 'utf8');
    fs.writeFileSync(ENG_PATH, JSON.stringify(mergeExistingFields(ENG_PATH, engRes.updatedItems), null, 2) + '\n', 'utf8');
    console.log('[Apply] Updated collegesData.json and engineeringCollegesData.json with v2.4 2027 rankings!');
  } else {
    console.log('\n[DRY-RUN] No production JSONs modified. Audit saved to:', AUDIT_OUT_PATH);
  }
}

main();
