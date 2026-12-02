// --- Entropy Simulator (Web Version, N-D: any number of continuous/categorical vars) ---
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// =============================================================================
// Mystery Sources (continuous variables) & Alphabets (categorical variables)
// =============================================================================

const SOURCES = {
  'Source A': { name: 'Uniform(0,1)', glyph: '●', type: 'uniform' },
  'Source B': { name: 'Beta(2,5)', glyph: '▲', alpha: 2, beta: 5, type: 'beta' },
  'Source C': { name: 'Beta(0.5,0.5)', glyph: '■', alpha: 0.5, beta: 0.5, type: 'beta' },
  'Source D': { name: 'Beta(5,5)', glyph: '◆', alpha: 5, beta: 5, type: 'beta' },
  'Source E': { name: 'Beta(0.3,0.3)', glyph: '★', alpha: 0.3, beta: 0.3, type: 'beta' },
  'Source F': {
    name: 'Mixture: 0.5*Beta(2,2)+0.5*Beta(20,20)', glyph: '✚', type: 'mixture',
    components: [{ alpha: 2, beta: 2, weight: 0.5 }, { alpha: 20, beta: 20, weight: 0.5 }],
  },
};

function sampleSource(key) {
  const src = SOURCES[key];
  if (src.type === 'uniform') return Math.random();
  if (src.type === 'beta') return jStat.beta.sample(src.alpha, src.beta);
  const r = Math.random();
  let cum = 0;
  for (const c of src.components) {
    cum += c.weight;
    if (r < cum) return jStat.beta.sample(c.alpha, c.beta);
  }
  const last = src.components[src.components.length - 1];
  return jStat.beta.sample(last.alpha, last.beta);
}

const ALPHABETS = {
  'Alphabet A': { name: 'Uniform', glyph: '●', type: 'uniform' },
  'Alphabet B': { name: 'Zipf (s=1)', glyph: '▲', type: 'zipf', s: 1 },
  'Alphabet C': { name: 'Zipf (s=2)', glyph: '■', type: 'zipf', s: 2 },
  'Alphabet D': { name: 'Geometric (r=0.5)', glyph: '◆', type: 'geometric', r: 0.5 },
  'Alphabet E': { name: 'Dominant symbol (90%)', glyph: '★', type: 'dominant', p: 0.9 },
};

function alphabetPmf(key, n) {
  const src = ALPHABETS[key];
  if (src.type === 'uniform') return new Array(n).fill(1 / n);
  if (src.type === 'zipf') {
    const raw = Array.from({ length: n }, (_, i) => 1 / Math.pow(i + 1, src.s));
    const total = raw.reduce((a, b) => a + b, 0);
    return raw.map(v => v / total);
  }
  if (src.type === 'geometric') {
    const raw = Array.from({ length: n }, (_, i) => Math.pow(src.r, i));
    const total = raw.reduce((a, b) => a + b, 0);
    return raw.map(v => v / total);
  }
  // dominant
  if (n === 1) return [1];
  const rest = (1 - src.p) / (n - 1);
  return Array.from({ length: n }, (_, i) => i === 0 ? src.p : rest);
}

function sampleAlphabet(key, n) {
  const pmf = alphabetPmf(key, n);
  const r = Math.random();
  let cum = 0;
  for (let i = 0; i < pmf.length; i++) {
    cum += pmf[i];
    if (r < cum) return i;
  }
  return pmf.length - 1;
}

function categoryLabel(i) {
  return String.fromCharCode(97 + i); // 0 -> 'a', 1 -> 'b', ...
}

// =============================================================================
// Continuous binning — each continuous variable owns its own bin config,
// since different variables can have independently-chosen bin counts.
// =============================================================================

// No assumed domain: bins are just equal-width slices of the whole real line,
// identified by an integer index. Bin i = [i*width, (i+1)*width) — i can be
// negative, and only bins that actually receive data ever get instantiated
// (as keys in a variable's `counts` Map), so the bin space has no fixed size.
function makeBinConfig(width) {
  return { width };
}

function getBin(binCfg, value) {
  return Math.floor(value / binCfg.width);
}

// =============================================================================
// Entropy & Surprisal Math (all in bits, Laplace/add-1 smoothed)
// =============================================================================

function entropyOfCounts(counts) {
  const smoothed = counts.map(c => c + 1);
  const total = smoothed.reduce((a, b) => a + b, 0);
  let h = 0;
  for (const s of smoothed) {
    const p = s / total;
    h -= p * Math.log2(p);
  }
  return h;
}

// Surprisal of a single value against a variable's own (smoothed) counts,
// evaluated BEFORE that count is incremented for the new event.
function marginalSurprisal(counts, idx) {
  const smoothed = counts.map(c => c + 1);
  const total = smoothed.reduce((a, b) => a + b, 0);
  return -Math.log2(smoothed[idx] / total);
}

// Same Laplace smoothing as marginalSurprisal, but for a continuous variable's
// counts (a bin-index -> count Map, since the bin space is unbounded). There's
// no fixed "number of possible bins" to smooth over, so the smoothing universe
// is the set of bins actually observed so far — growing by one each time a
// genuinely new bin shows up (including, possibly, `idx` itself right now).
function marginalSurprisalBinned(counts, idx) {
  const raw = counts.get(idx) || 0;
  const isNewBin = !counts.has(idx);
  const sumRaw = Array.from(counts.values()).reduce((a, b) => a + b, 0);
  const total = sumRaw + counts.size + (isNewBin ? 1 : 0);
  return -Math.log2((raw + 1) / total);
}

// Number of distinct joint cells the joint entropy is smoothed over, as a
// product of each variable's alphabet size — only meaningful when every
// variable has one (i.e. all-categorical). With any continuous (unbounded)
// variable in the mix there's no fixed total, so this returns null and
// jointEntropyOfCounts falls back to smoothing over cells observed so far.
function totalJointCells() {
  if (state.variables.some(v => v.kind === 'continuous')) return null;
  return state.variables.reduce((acc, v) => acc * v.alphabetSize, 1);
}

function jointCellKey(valuesByVarId) {
  return state.variables.map(v => {
    const val = valuesByVarId[v.id];
    return v.kind === 'continuous' ? getBin(v.binCfg, val) : val;
  }).join(',');
}

function hasAllCurrentVars(valuesByVarId) {
  return state.variables.every(v => v.id in valuesByVarId);
}

// Entropy of the empirical joint distribution over `counts` (a Map of
// observed joint-cell key -> count), Laplace/add-1 smoothed over all
// `totalCells` possible cells, `n` of which have actually been observed.
// `totalCells` is null when the joint space is unbounded (any continuous
// variable involved) — then the smoothing universe is just the cells
// observed so far (`counts.size`), with no further "unobserved cells" term.
function jointEntropyOfCounts(counts, n, totalCells) {
  const cellsInUniverse = totalCells === null ? counts.size : totalCells;
  const smoothedTotal = n + cellsInUniverse;
  let h = 0;
  for (const c of counts.values()) {
    const p = (c + 1) / smoothedTotal;
    h -= p * Math.log2(p);
  }
  if (totalCells !== null) {
    const unobservedCells = totalCells - counts.size;
    if (unobservedCells > 0) {
      const p = 1 / smoothedTotal;
      h -= unobservedCells * p * Math.log2(p);
    }
  }
  return h;
}

// Surprisal of the joint cell identified by `key` against the joint
// distribution's own (smoothed) counts, evaluated BEFORE that cell's count is
// incremented for the new event — same Laplace-smoothing convention as
// marginalSurprisal/marginalSurprisalBinned, generalized to jointEntropyOfCounts's
// notion of "cells in the smoothing universe" (a fixed total when every variable
// is categorical, otherwise the set of joint cells observed so far, growing by
// one when `key` itself is new).
function jointSurprisalOfCounts(counts, n, key, totalCells) {
  const raw = counts.get(key) || 0;
  const isNewCell = !counts.has(key);
  const cellsInUniverse = totalCells === null ? counts.size + (isNewCell ? 1 : 0) : totalCells;
  return -Math.log2((raw + 1) / (n + cellsInUniverse));
}

// Rebuilds the joint entropy & joint surprisal histories from scratch by
// replaying state.events — needed whenever the set of variables or any
// variable's cardinality changes, since past joint-cell assignments are
// invalidated by those changes.
function rebuildJointHistories() {
  state.jointCounts = new Map();
  state.jointN = 0;
  state.jointEntropyHistory = new Array(state.events.length).fill(null);
  state.jointSurprisalHistory = new Array(state.events.length).fill(null);
  if (state.variables.length === 0) return;

  const totalCells = totalJointCells();
  for (let i = 0; i < state.events.length; i++) {
    const ev = state.events[i];
    if (!hasAllCurrentVars(ev)) continue;
    const key = jointCellKey(ev);
    state.jointSurprisalHistory[i] = jointSurprisalOfCounts(state.jointCounts, state.jointN, key, totalCells);
    state.jointCounts.set(key, (state.jointCounts.get(key) || 0) + 1);
    state.jointN++;
    state.jointEntropyHistory[i] = jointEntropyOfCounts(state.jointCounts, state.jointN, totalCells);
  }
}

// =============================================================================
// Moments Math (continuous variables only — a categorical alphabet is
// unordered, so statistical moments aren't a meaningful summary of it)
// =============================================================================

const MOMENT_COLORS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];

function snapFloatNoise(x) {
  return x === 0 ? 0 : Number(x.toPrecision(9));
}

// Padding the span by 10% before rounding guarantees visible headroom above/below the
// data even when a value lands exactly on what would otherwise become the axis edge
// (e.g. a line pinned at a trivial constant like 1) — without this, such a line would
// hug the plot border instead of sitting visibly inside it.
const AXIS_PADDING_FRACTION = 0.1;

function niceAxisBounds(rawMin, rawMax) {
  let min = snapFloatNoise(rawMin);
  let max = snapFloatNoise(rawMax);
  if (min === max) { min -= 1; max += 1; }
  const pad = (max - min) * AXIS_PADDING_FRACTION;
  min -= pad;
  max += pad;
  const roughStep = (max - min) / 5;
  const exponent = Math.floor(Math.log10(roughStep));
  const fraction = roughStep / Math.pow(10, exponent);
  const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  const step = niceFraction * Math.pow(10, exponent);
  return { min: Math.floor(min / step) * step, max: Math.ceil(max / step) * step };
}

function ordinal(n) {
  if (n % 10 === 1 && n % 100 !== 11) return `${n}st`;
  if (n % 10 === 2 && n % 100 !== 12) return `${n}nd`;
  if (n % 10 === 3 && n % 100 !== 13) return `${n}rd`;
  return `${n}th`;
}

function momentLabel(type, order) {
  if (order === 0) return '0th moment';
  if (type === 'raw') return order === 1 ? 'Mean' : `${ordinal(order)} moment`;
  if (type === 'central') {
    if (order === 1) return `${ordinal(order)} moment (≡ 0)`;
    if (order === 2) return 'Variance';
    return `${ordinal(order)} moment`;
  }
  // standardized
  if (order === 1) return `${ordinal(order)} moment (≡ 0)`;
  if (order === 2) return `${ordinal(order)} moment (≡ 1)`;
  if (order === 3) return 'Skewness';
  if (order === 4) return 'Kurtosis';
  return `${ordinal(order)} moment`;
}

function binomial(n, k) {
  let r = 1;
  for (let i = 0; i < k; i++) r = r * (n - i) / (i + 1);
  return r;
}

function centralMoment(powerSums, n, mean, j) {
  let m = 0;
  for (let k = 0; k <= j; k++) {
    const sk = k === 0 ? n : powerSums[k];
    m += binomial(j, k) * Math.pow(-mean, j - k) * sk;
  }
  return m / n;
}

function computeMoment(powerSums, n, j) {
  if (j === 0) return { raw: 1, central: 1, standardized: 1 };
  const mean = powerSums[1] / n;
  const raw = powerSums[j] / n;
  const central = centralMoment(powerSums, n, mean, j);
  const variance = j === 2 ? central : centralMoment(powerSums, n, mean, 2);
  const sigma = Math.sqrt(Math.max(variance, 0));
  const standardized = sigma > 0 ? central / Math.pow(sigma, j) : 0;
  return { raw, central, standardized };
}

// Recomputes the full history (all three types) for moment order `order` by replaying
// `values` from scratch — used only when the slider requests an order for the first time.
// Returns the running power sums too, so the caller can resume incremental updates from
// the right total instead of restarting at 0 — they live in the same object as the
// history they were computed from, so there's nothing else to keep in sync.
function backfillMomentOrder(order, values) {
  const history = { raw: [], central: [], standardized: [], powerSums: new Array(order + 1).fill(0) };
  for (let i = 0; i < values.length; i++) {
    for (let k = 1; k <= order; k++) history.powerSums[k] += Math.pow(values[i], k);
    const { raw, central, standardized } = computeMoment(history.powerSums, i + 1, order);
    history.raw.push(raw);
    history.central.push(central);
    history.standardized.push(standardized);
  }
  return history;
}

// =============================================================================
// Application State
// =============================================================================

const COLORS = {
  accent: '#e94560',
  highlight: '#e2d810', // true-joint quantities (H(joint), s(joint))
  jointAlt: '#9085e9', // sum-of-marginals reference quantities (sum H(vars), s(sum marginals))
  bg: '#1a1a2e',
  barFill: 0x0f3460,
  barEdge: 0xe94560,
};

// Bars (and their edges) render at this opacity, user-adjustable via the opacity slider.
const DEFAULT_BAR_OPACITY = 1;

// Just a UI convenience default (not a claim about the data's domain) — picked
// to show a handful of bins across the range the built-in sources happen to
// occupy, so a freshly-added variable isn't one giant bin or a hundred slivers.
const DEFAULT_BIN_WIDTH = 0.1;

let nextVarId = 1;

function createVariable(kind) {
  const v = {
    id: nextVarId++,
    kind, // 'continuous' | 'categorical'
    entropyHistory: new Array(state.events.length).fill(null),
    surprisalHistory: new Array(state.events.length).fill(null),
  };
  if (kind === 'continuous') {
    v.source = 'Source A';
    v.binCfg = makeBinConfig(DEFAULT_BIN_WIDTH);
    v.counts = new Map(); // bin index -> count; only observed bins are keys
    v.momentsCache = {}; // { order: { raw, central, standardized, powerSums } }
  } else {
    v.alphabet = 'Alphabet A';
    v.alphabetSize = 3;
    v.counts = new Array(3).fill(0);
  }
  v.label = `Var ${v.id}`;
  return v;
}

const state = {
  variables: [],
  events: [], // array of { [varId]: value } — value is a float for continuous, a category index for categorical
  playing: false,
  sourcesHidden: true,
  barOpacity: DEFAULT_BAR_OPACITY,
  speed: 10,
  surprisalHistory: [], // sum of each variable's own marginal surprisal, per event
  histoVarA: null,
  histoVarB: null,
  histoCounts2d: new Map(), // "row,col" -> count; only cells that actually occurred have an entry
  jointCounts: new Map(), // joint cell key -> count, over the current set of variables
  jointN: 0, // number of events counted into jointCounts so far
  jointEntropyHistory: [], // one entry per event; null before all current variables existed
  jointSurprisalHistory: [], // one entry per event; null before all current variables existed
  momentVarId: null,
  maxMomentOrder: 4,
  momentType: 'standardized',
  logScale: false,
  entropyLogScale: false,
  surprisalLogScale: false,
  timer: null,
  selectedEventIdx: null, // index into state.events of the event selected from the surprisal pane, or null
};

function findVariable(id) {
  return state.variables.find(v => v.id === id) || null;
}

function continuousVariables() {
  return state.variables.filter(v => v.kind === 'continuous');
}

// Values this variable has seen, in order — only defined for events from the
// point this variable was added onward, since earlier events predate it.
function ownValues(v) {
  return state.events.filter(e => v.id in e).map(e => e[v.id]);
}

function resetData() {
  state.events = [];
  state.surprisalHistory = [];
  state.selectedEventIdx = null;
  for (const v of state.variables) {
    v.entropyHistory = [];
    v.surprisalHistory = [];
    v.counts = v.kind === 'continuous' ? new Map() : new Array(v.alphabetSize).fill(0);
    if (v.kind === 'continuous') v.momentsCache = {};
  }
  rebuildHistoGrid();
  rebuildJointHistories();
}

// =============================================================================
// Moments cache (per continuous variable)
// =============================================================================

function ensureMomentsTrackedUpTo(v, order) {
  let missing = false;
  for (let k = 0; k <= order; k++) {
    if (!(k in v.momentsCache)) { missing = true; break; }
  }
  if (!missing) return;

  const values = ownValues(v);
  for (let k = 0; k <= order; k++) {
    if (k in v.momentsCache) continue;
    v.momentsCache[k] = backfillMomentOrder(k, values);
  }
}

// =============================================================================
// Histogram pair axis descriptors
// =============================================================================

function formatBinEdge(x) {
  if (Math.abs(x) < 1e-9) return '0';
  return Number(x.toPrecision(3)).toString();
}

// Describes how to lay a variable's values out along one axis of the 3D grid
// — a continuous variable's bins (which can start/end anywhere, since there's
// no assumed domain) or a categorical variable's evenly-spaced slots — so a
// continuous-continuous, continuous-categorical, or categorical-categorical
// pair all share the exact same grid-building code. `extent` is the tight
// world-space span the bars/slots actually occupy, with no padding; the
// placeholder (no variable in this slot) reports the old fixed [0,1] stub so
// an empty histogram looks exactly as it used to.
function axisDescriptor(v) {
  if (!v) {
    return { size: 1, posFor: () => 0, barSize: 0.9, ticks: [], name: '(none)', extent: { min: 0, max: 1 } };
  }
  if (v.kind === 'continuous') {
    const { width } = v.binCfg;
    // Only bins that actually received an event get a column — a far-off
    // outlier no longer forces every empty bin between it and the rest to be
    // built too. Columns are sparse, but each one still sits at its bin's
    // true position, so gaps between isolated bins are visually honest.
    const bins = Array.from(v.counts.keys()).sort((a, b) => a - b);
    if (bins.length === 0) bins.push(0); // nothing observed yet: one empty placeholder bin
    const size = bins.length;
    const colOfBin = new Map(bins.map((b, i) => [b, i]));
    const leftEdge = bins[0] * width;
    const rightEdge = (bins[size - 1] + 1) * width;
    return {
      size,
      posFor: (i) => (bins[i] + 0.5) * width,
      barSize: width * 0.9,
      ticks: [
        { pos: leftEdge, label: formatBinEdge(leftEdge) },
        { pos: rightEdge, label: formatBinEdge(rightEdge) },
      ],
      name: `${v.label} (continuous)`,
      indexFor: (value) => colOfBin.get(getBin(v.binCfg, value)),
      extent: { min: leftEdge, max: rightEdge },
    };
  }
  const size = v.alphabetSize;
  const step = 1 / size;
  return {
    size,
    posFor: (i) => (i + 0.5) * step,
    barSize: step * 0.9,
    ticks: Array.from({ length: size }, (_, i) => ({ pos: (i + 0.5) * step, label: categoryLabel(i) })),
    name: `${v.label} (categorical)`,
    indexFor: (value) => value,
    extent: { min: 0, max: 1 },
  };
}

// Slot A always maps to the X axis and slot B always maps to the Z (depth)
// axis — whichever variable (if any) sits in a slot renders on that slot's
// axis, regardless of whether the other slot is empty. Nothing remaps a
// variable from one axis to the other based on what's filled in.
function getHistoAxisVars() {
  return { varA: findVariable(state.histoVarA), varB: findVariable(state.histoVarB) };
}

function rebuildHistoGrid() {
  const { varA, varB } = getHistoAxisVars();
  const axisA = axisDescriptor(varA);
  const axisB = axisDescriptor(varB);

  // Only joint cells that actually occurred get an entry — the grid is the
  // cross product of nothing: pairing a varA bin with a varB bin doesn't
  // imply that combination happened, so it doesn't get a bar.
  state.histoCounts2d = new Map();
  if (varA || varB) {
    for (const e of state.events) {
      if (varA && !(varA.id in e)) continue;
      if (varB && !(varB.id in e)) continue;
      const col = varA ? axisA.indexFor(e[varA.id]) : 0;
      const row = varB ? axisB.indexFor(e[varB.id]) : 0;
      const key = `${row},${col}`;
      state.histoCounts2d.set(key, (state.histoCounts2d.get(key) || 0) + 1);
    }
  }
  buildHistogramGrid();
}

function eventVariableIds(event) {
  return state.variables.filter(v => v.id in event).map(v => v.id);
}

// Switches the histogram's axis pair to variable(s) the given event actually
// has values for, if the current pair doesn't already cover it (e.g. the
// event predates one of the currently-shown variables, or an axis is unset).
// Left as-is once set — a later deselect doesn't revert it.
function alignHistoVarsToEvent(event) {
  const covered = eventVariableIds(event);
  if (covered.length === 0) return;
  let { histoVarA: a, histoVarB: b } = state;
  const aOk = a !== null && covered.includes(a);
  const bOk = b !== null && covered.includes(b);
  if (aOk && bOk) return;
  const available = covered.filter(id => id !== a && id !== b);
  if (!aOk) a = available.shift() ?? null;
  if (!bOk) b = available.shift() ?? null;
  state.histoVarA = a;
  state.histoVarB = b;
  renderHistoSelectors();
  rebuildHistoGrid();
}

// The "row,col" key of the single histogram cell the selected event falls
// into, under the current axis pair — null if nothing is selected, or if the
// current axes still can't represent the selection (e.g. neither axis holds
// a variable this event has a value for).
function selectedHistoCellKey() {
  if (state.selectedEventIdx === null) return null;
  const event = state.events[state.selectedEventIdx];
  const { varA, varB } = getHistoAxisVars();
  if (varA && !(varA.id in event)) return null;
  if (varB && !(varB.id in event)) return null;
  const axisA = axisDescriptor(varA);
  const axisB = axisDescriptor(varB);
  const col = varA ? axisA.indexFor(event[varA.id]) : 0;
  const row = varB ? axisB.indexFor(event[varB.id]) : 0;
  return `${row},${col}`;
}

// =============================================================================
// Three.js Histogram (Panel 1): grid of bars over (axis A, axis B)
// =============================================================================

let scene, camera, renderer, orbitControls;
let barMeshes = []; // flat list, one mesh per occupied cell in state.histoCounts2d
let gridHelperObjects = [];
let initialCameraPosition, initialCameraTarget;
let cameraMode = 'perspective';
const ORTHO_VIEW_SIZE = 1.6;

// Sets the starting camera framing once, at startup. Changing the histogram
// dropdowns afterward must never move or reorient the camera.
function setInitialHistogramCamera() {
  setCameraMode('perspective', new THREE.Vector3(1.6, 1.1, 1.9), new THREE.Vector3(0.5, 0.15, 0.5));
  initialCameraPosition = camera.position.clone();
  initialCameraTarget = orbitControls.target.clone();
}

function makeTextSprite(text, { fontSize = 48, color = '#ccc', scale = 0.09 } = {}) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  ctx.font = `${fontSize}px sans-serif`;
  const textWidth = ctx.measureText(text).width;
  canvas.width = textWidth + 16;
  canvas.height = fontSize * 1.4;
  ctx.font = `${fontSize}px sans-serif`;
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 8, canvas.height / 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(material);
  const aspect = canvas.width / canvas.height;
  sprite.scale.set(scale * aspect, scale, 1);
  return sprite;
}

function clearHistogramGrid() {
  for (const mesh of barMeshes) {
    scene.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
  barMeshes = [];
  for (const obj of gridHelperObjects) scene.remove(obj);
  gridHelperObjects = [];
}

function buildHistogramGrid() {
  clearHistogramGrid();

  const { varA, varB } = getHistoAxisVars();
  const axisA = axisDescriptor(varA);
  const axisB = axisDescriptor(varB);

  const barColor = new THREE.Color(COLORS.barFill);
  const edgeColor = new THREE.Color(COLORS.barEdge);
  const barSizeX = varA ? axisA.barSize : 0.001;
  const barSizeZ = varB ? axisB.barSize : 0.001;

  // One mesh per cell that actually occurred — pairing a varA bin with a
  // varB bin that never co-occurred with it doesn't get a bar, so a 2D
  // histogram doesn't fill in the full cross product of each axis's bins.
  for (const key of state.histoCounts2d.keys()) {
    const [row, col] = key.split(',').map(Number);
    const geo = new THREE.BoxGeometry(barSizeX, 1, barSizeZ);
    const mat = new THREE.MeshBasicMaterial({
      color: barColor.clone(),
      transparent: true,
      opacity: state.barOpacity,
    });
    const mesh = new THREE.Mesh(geo, mat);

    mesh.position.set(axisA.posFor(col), 0, axisB.posFor(row));
    mesh.scale.y = 0.0001;
    mesh.userData = { row, col };
    scene.add(mesh);

    const edgeGeo = new THREE.EdgesGeometry(geo);
    const edgeMat = new THREE.LineBasicMaterial({
      color: edgeColor.clone(),
      transparent: true,
      opacity: state.barOpacity,
    });
    const edgeLines = new THREE.LineSegments(edgeGeo, edgeMat);
    mesh.add(edgeLines);
    mesh.userData.edgeLines = edgeLines;

    barMeshes.push(mesh);
  }

  // Scaffolding (axis lines, tick labels, row markers) is sized to the span the
  // bars actually occupy right now, not a fixed [0,1] domain — it grows or
  // shrinks as the data does, with a little padding past the outermost bar,
  // and stops exactly there (no extending "to the horizon").
  const xSpan = axisA.extent.max - axisA.extent.min || 1;
  const xStart = axisA.extent.min - 0.1 * xSpan;
  const xEnd = axisA.extent.max + 0.15 * xSpan;
  const zSpan = axisB.extent.max - axisB.extent.min || 1;
  const zStart = axisB.extent.min - 0.05 * zSpan;
  const zEnd = axisB.extent.max + 0.05 * zSpan;

  const axisMat = new THREE.LineBasicMaterial({ color: 0xaaaaaa });
  const xAxisGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(xStart, 0, 0), new THREE.Vector3(xEnd, 0, 0),
  ]);
  const xAxis = new THREE.Line(xAxisGeo, axisMat);
  scene.add(xAxis);
  gridHelperObjects.push(xAxis);

  if (varB) {
    const zAxisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, zStart), new THREE.Vector3(0, 0, zEnd),
    ]);
    const zAxis = new THREE.Line(zAxisGeo, axisMat.clone());
    scene.add(zAxis);
    gridHelperObjects.push(zAxis);
  }

  // The probability axis is a fixed reference, not part of the data scaffolding
  // that grows/shrinks with the observed range — it stays put at a constant
  // corner regardless of how far bins extend, so it never visibly shifts as
  // new (e.g. negative) bins appear.
  const yAxisGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-0.05, 0, -0.05), new THREE.Vector3(-0.05, 0.5, -0.05),
  ]);
  const yAxis = new THREE.Line(yAxisGeo, axisMat.clone());
  scene.add(yAxis);
  gridHelperObjects.push(yAxis);

  // Row-boundary markers along the depth axis — only meaningful for a
  // categorical varB, whose rows are fixed, contiguous slots. A continuous
  // varB's rows are sparse (only observed bins get a column), so adjacent
  // columns aren't necessarily adjacent bins — there's no shared edge to
  // mark between them — so this is skipped for that case.
  if (varB && varB.kind === 'categorical') {
    const markerMat = new THREE.LineDashedMaterial({
      color: 0xaaaaaa, transparent: true, opacity: 0.4, dashSize: 0.02, gapSize: 0.01,
    });
    for (let row = 0; row <= axisB.size; row++) {
      const z = row / axisB.size;
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(xStart, 0, z), new THREE.Vector3(xEnd, 0, z),
      ]);
      const line = new THREE.Line(geo, markerMat.clone());
      line.computeLineDistances();
      scene.add(line);
      gridHelperObjects.push(line);
    }
  }

  if (varA) {
    const xLabel = makeTextSprite(axisA.name);
    xLabel.position.set(xEnd + 0.07 * xSpan, 0, 0);
    scene.add(xLabel);
    gridHelperObjects.push(xLabel);
  }

  const yLabel = makeTextSprite('ℙ');
  yLabel.position.set(-0.05, 0.55, -0.05);
  scene.add(yLabel);
  gridHelperObjects.push(yLabel);

  if (varB) {
    const zLabel = makeTextSprite(axisB.name);
    zLabel.position.set(0, 0, zEnd + 0.10 * zSpan);
    scene.add(zLabel);
    gridHelperObjects.push(zLabel);
  }

  for (const tick of axisA.ticks) {
    const label = makeTextSprite(tick.label, { fontSize: 40, scale: 0.065 });
    label.position.set(tick.pos, -0.04, 0);
    scene.add(label);
    gridHelperObjects.push(label);
  }

  if (varB) {
    for (const tick of axisB.ticks) {
      const label = makeTextSprite(tick.label, { fontSize: 40, scale: 0.065 });
      label.position.set(xStart, 0, tick.pos);
      scene.add(label);
      gridHelperObjects.push(label);
    }
  }

}

function makeCamera(mode, aspect) {
  if (mode === 'orthographic') {
    return new THREE.OrthographicCamera(
      -ORTHO_VIEW_SIZE * aspect / 2, ORTHO_VIEW_SIZE * aspect / 2,
      ORTHO_VIEW_SIZE / 2, -ORTHO_VIEW_SIZE / 2, -10, 20,
    );
  }
  return new THREE.PerspectiveCamera(45, aspect, 0.01, 20);
}

function setCameraMode(mode, overridePosition, overrideTarget) {
  cameraMode = mode;
  const container = document.getElementById('histogram-container');
  const aspect = container.offsetWidth / container.offsetHeight;
  const prevPosition = overridePosition || (camera ? camera.position.clone() : new THREE.Vector3(1.6, 1.1, 1.9));
  const prevTarget = overrideTarget || (orbitControls ? orbitControls.target.clone() : new THREE.Vector3(0.5, 0.15, 0.5));

  if (orbitControls) orbitControls.dispose();

  camera = makeCamera(mode, aspect);
  camera.position.copy(prevPosition);
  camera.lookAt(prevTarget);
  camera.updateProjectionMatrix();

  orbitControls = new OrbitControls(camera, renderer.domElement);
  orbitControls.enableDamping = true;
  orbitControls.rotateSpeed = 0.7;
  orbitControls.zoomSpeed = 0.8;
  orbitControls.panSpeed = 1.0;
  orbitControls.target.copy(prevTarget);
  orbitControls.update();

  const perspBtn = document.getElementById('perspectiveCameraBtn');
  const orthoBtn = document.getElementById('orthographicCameraBtn');
  if (perspBtn) perspBtn.classList.toggle('active', mode === 'perspective');
  if (orthoBtn) orthoBtn.classList.toggle('active', mode === 'orthographic');
}

function initHistogram() {
  const container = document.getElementById('histogram-container');

  scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.bg);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(container.offsetWidth, container.offsetHeight);
  renderer.setPixelRatio(window.devicePixelRatio);
  container.insertBefore(renderer.domElement, container.firstChild);

  setInitialHistogramCamera();

  rebuildHistoGrid();

  document.getElementById('resetCameraBtn').addEventListener('click', () => {
    camera.position.copy(initialCameraPosition);
    orbitControls.target.copy(initialCameraTarget);
    camera.updateProjectionMatrix();
    orbitControls.update();
  });

  document.getElementById('perspectiveCameraBtn').addEventListener('click', () => setCameraMode('perspective'));
  document.getElementById('orthographicCameraBtn').addEventListener('click', () => setCameraMode('orthographic'));

  const tooltip = document.getElementById('histo-tooltip');
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  renderer.domElement.addEventListener('pointermove', (e) => {
    const rect = container.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(barMeshes, false)[0];

    if (!hit) {
      tooltip.style.display = 'none';
      return;
    }

    const { row, col } = hit.object.userData;
    const total = Array.from(state.histoCounts2d.values()).reduce((a, b) => a + b, 0);
    const prob = total > 0 ? (state.histoCounts2d.get(`${row},${col}`) || 0) / total : 0;
    tooltip.textContent = prob.toFixed(3);
    tooltip.style.display = 'block';
    tooltip.style.left = `${e.clientX - rect.left}px`;
    tooltip.style.top = `${e.clientY - rect.top}px`;
  });

  renderer.domElement.addEventListener('pointerleave', () => {
    tooltip.style.display = 'none';
  });

  const ro = new ResizeObserver(() => {
    const w = container.offsetWidth;
    const h = container.offsetHeight;
    if (w === 0 || h === 0) return;
    renderer.setSize(w, h);
    const aspect = w / h;
    if (camera.isPerspectiveCamera) {
      camera.aspect = aspect;
    } else {
      camera.left = -ORTHO_VIEW_SIZE * aspect / 2;
      camera.right = ORTHO_VIEW_SIZE * aspect / 2;
      camera.top = ORTHO_VIEW_SIZE / 2;
      camera.bottom = -ORTHO_VIEW_SIZE / 2;
    }
    camera.updateProjectionMatrix();
  });
  ro.observe(container);

  (function animate() {
    requestAnimationFrame(animate);
    orbitControls.update();
    renderer.render(scene, camera);
  })();
}

// =============================================================================
// Chart.js Charts (Panels 2, 3 & 4)
// =============================================================================

let entropyChart, surprisalChart, momentsChart;

// Draws a dashed vertical marker at the selected event's position, so the
// entropy/moments panes show *where* a surprisal-pane selection falls even
// though they don't have a per-event dot of their own to click. `mapIndex`
// (per-chart plugin option) translates the globally-selected event index
// into that chart's own x-position when the two don't line up 1:1 — the
// moments chart's x-axis only counts events since its variable was added,
// not every event — and returning null means "this chart has nothing to
// show for that event."
const selectedEventLinePlugin = {
  id: 'selectedEventLine',
  afterDatasetsDraw(chart, _args, pluginOpts) {
    if (state.selectedEventIdx === null) return;
    const localIdx = pluginOpts.mapIndex ? pluginOpts.mapIndex(state.selectedEventIdx) : state.selectedEventIdx;
    if (localIdx === null || localIdx < 0 || localIdx >= chart.data.labels.length) return;
    const xScale = chart.scales.x;
    const yScale = chart.scales.y;
    if (!xScale || !yScale) return;
    const x = xScale.getPixelForValue(localIdx);
    if (!Number.isFinite(x)) return;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(x, yScale.top);
    ctx.lineTo(x, yScale.bottom);
    ctx.stroke();
    ctx.restore();
  },
};

// Resolves a dot clicked on the surprisal (scatter) chart to the global
// event index it belongs to, and selects that event — any series' dot for
// event #42 (a variable's own, or the joint one) selects event #42 alike.
function handleSurprisalClick(evt, _elements, chart) {
  const points = chart.getElementsAtEventForMode(evt, 'nearest', { intersect: true }, true);
  if (points.length === 0) return;
  const { datasetIndex, index } = points[0];
  const point = chart.data.datasets[datasetIndex].data[index];
  if (!point || typeof point.x !== 'number') return;
  const idx = Math.round(point.x) - 1;
  if (idx < 0 || idx >= state.events.length) return;
  selectEvent(idx);
}

function initCharts() {
  Chart.defaults.color = '#aaaaaa';
  Chart.defaults.borderColor = 'rgba(255,255,255,0.1)';

  entropyChart = new Chart(document.getElementById('entropy-canvas'), {
    type: 'line',
    data: { labels: [], datasets: [] },
    plugins: [selectedEventLinePlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: { title: { display: true, text: 'Events' }, min: 1, max: 10 },
        y: { title: { display: true, text: 'Entropy (bits)' }, ticks: {} },
      },
      plugins: {
        legend: { display: true, labels: { usePointStyle: true, pointStyle: 'line', boxWidth: 20, font: { size: 9 } } },
        selectedEventLine: {},
      },
    },
  });

  surprisalChart = new Chart(document.getElementById('surprisal-canvas'), {
    type: 'scatter',
    data: { datasets: [] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      onClick: handleSurprisalClick,
      onHover: (evt, elements) => {
        evt.native.target.style.cursor = elements.length ? 'pointer' : '';
      },
      scales: {
        x: { title: { display: true, text: 'Events' }, min: 1, max: 10 },
        y: { title: { display: true, text: 'Surprisal (bits)' }, min: 0, max: 8, ticks: {} },
      },
      plugins: {
        legend: { display: true, labels: { usePointStyle: true, boxWidth: 12, font: { size: 9 } } },
      },
    },
  });

  momentsChart = new Chart(document.getElementById('moments-canvas'), {
    type: 'line',
    data: { labels: [], datasets: [] },
    plugins: [selectedEventLinePlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: { title: { display: true, text: 'Events' }, min: 1, max: 10 },
        y: { title: { display: true, text: 'Value' }, ticks: {} },
      },
      plugins: {
        legend: { display: true, labels: { usePointStyle: true, boxWidth: 12, font: { size: 9 } } },
        // The moments x-axis only counts events since this variable was
        // added, so a global event index has to be re-counted into that
        // narrower local axis (or dropped, if this event predates the
        // variable currently shown).
        selectedEventLine: {
          mapIndex: (idx) => {
            const v = findVariable(state.momentVarId);
            const ev = v && state.events[idx];
            if (!v || !ev || !(v.id in ev)) return null;
            return state.events.slice(0, idx + 1).filter(e => v.id in e).length - 1;
          },
        },
      },
    },
  });
}

function buildMomentDataset(v, order) {
  return {
    label: momentLabel(state.momentType, order),
    data: v.momentsCache[order][state.momentType],
    borderColor: MOMENT_COLORS[order % MOMENT_COLORS.length],
    borderWidth: 1.5,
    pointRadius: 0,
    pointStyle: 'line',
    tension: 0,
  };
}

// =============================================================================
// Update Functions
// =============================================================================

function updateHistogram() {
  const total = Array.from(state.histoCounts2d.values()).reduce((a, b) => a + b, 0);

  for (const mesh of barMeshes) {
    const { row, col } = mesh.userData;
    const h = total > 0 ? (state.histoCounts2d.get(`${row},${col}`) || 0) / total : 0;
    mesh.scale.y = Math.max(h, 0.0001);
    mesh.position.y = h / 2;
  }
  updateBarOpacity();

  document.getElementById('event-count-badge').textContent = `Events: ${state.events.length}`;
}

// While an event is selected, this overrides the user's opacity slider:
// the matching bar is forced fully visible and every other bar is forced
// down near-invisible, regardless of where the slider sits.
function updateBarOpacity() {
  const selectedKey = selectedHistoCellKey();
  for (const mesh of barMeshes) {
    const key = `${mesh.userData.row},${mesh.userData.col}`;
    const opacity = state.selectedEventIdx !== null
      ? (key === selectedKey ? 1 : 0.06)
      : state.barOpacity;
    mesh.material.opacity = opacity;
    mesh.userData.edgeLines.material.opacity = opacity;
  }
}

// Chart.js tracks legend-click visibility per dataset *meta* (keyed by index), not on
// the dataset object itself. Since the entropy/moments charts replace data.datasets with
// fresh objects on every update, that meta gets reset to visible unless we reapply it
// after the new datasets are registered (a second update() is required for it to stick).
function captureHiddenLabels(chart) {
  const hidden = new Set();
  chart.data.datasets.forEach((ds, i) => {
    if (!chart.isDatasetVisible(i)) hidden.add(ds.label);
  });
  return hidden;
}

function restoreHiddenLabels(chart, hiddenLabels) {
  if (hiddenLabels.size === 0) return;
  let changed = false;
  chart.data.datasets.forEach((ds, i) => {
    if (hiddenLabels.has(ds.label)) {
      chart.getDatasetMeta(i).hidden = true;
      changed = true;
    }
  });
  if (changed) chart.update('none');
}

function updateEntropyChart() {
  const n = state.events.length;
  const labels = Array.from({ length: n }, (_, i) => i + 1);
  const hiddenLabels = captureHiddenLabels(entropyChart);
  entropyChart.data.labels = labels;
  entropyChart.data.datasets = state.variables.map((v, i) => ({
    label: `H(${v.label})`,
    data: v.entropyHistory,
    borderColor: MOMENT_COLORS[i % MOMENT_COLORS.length],
    borderWidth: 1.5,
    pointRadius: 0,
    tension: 0,
  }));

  if (state.variables.length > 1) {
    // Sum of each variable's own marginal entropy — a naive estimate that
    // only equals the true joint entropy below when the variables are
    // independent (subadditivity: H(X,Y) <= H(X)+H(Y)).
    const sumMarginalsHistory = Array.from({ length: n }, (_, i) => {
      let sum = 0;
      for (const v of state.variables) {
        const h = v.entropyHistory[i];
        if (h === null || h === undefined) return null;
        sum += h;
      }
      return sum;
    });
    entropyChart.data.datasets.push({
      label: 'sum H(vars)',
      data: sumMarginalsHistory,
      borderColor: COLORS.jointAlt,
      borderWidth: 1.5,
      borderDash: [2, 2],
      pointRadius: 0,
      tension: 0,
    });
    entropyChart.data.datasets.push({
      label: 'H(joint)',
      data: state.jointEntropyHistory,
      borderColor: COLORS.highlight,
      borderWidth: 1.5,
      borderDash: [6, 3],
      pointRadius: 0,
      tension: 0,
    });
  }

  entropyChart.options.scales.y.type = state.entropyLogScale ? 'logarithmic' : 'linear';
  entropyChart.options.scales.y.ticks.callback = state.entropyLogScale
    ? (value) => Number(value).toExponential(0)
    : undefined;

  if (n > 0) {
    entropyChart.options.scales.x.min = 1;
    entropyChart.options.scales.x.max = Math.max(n, 10);
    if (state.entropyLogScale) {
      delete entropyChart.options.scales.y.min;
      delete entropyChart.options.scales.y.max;
    } else {
      const allH = entropyChart.data.datasets.flatMap(d => d.data.filter(x => x !== null));
      if (allH.length > 0) {
        entropyChart.options.scales.y.min = Math.min(...allH) - 0.3;
        entropyChart.options.scales.y.max = Math.max(...allH) + 0.3;
      }
    }
  } else {
    entropyChart.options.scales.x.min = 1;
    entropyChart.options.scales.x.max = 10;
    delete entropyChart.options.scales.y.min;
    delete entropyChart.options.scales.y.max;
  }

  entropyChart.update('none');
  restoreHiddenLabels(entropyChart, hiddenLabels);
}

function cumulativeAverage(points) {
  let cumSum = 0;
  return points.map((p, i) => {
    cumSum += p.y;
    return { x: p.x, y: cumSum / (i + 1) };
  });
}

function hexToRgba(hex, alpha) {
  const h = hex.replace('#', '');
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// Per-point radius/color for a surprisal scatter dataset: while an event is
// selected, every point dims down to near-invisible except the selected
// one, which grows — rather than removing the others outright, so the shape
// of the stream stays visible for context.
function pointSelectionStyle(points, color) {
  if (state.selectedEventIdx === null) return { radii: 2.5, colors: color };
  const isSelected = (p) => Math.round(p.x) - 1 === state.selectedEventIdx;
  return {
    radii: points.map(p => isSelected(p) ? 6 : 1.5),
    colors: points.map(p => isSelected(p) ? color : hexToRgba(color, 0.12)),
  };
}

function updateSurprisalChart() {
  const hiddenLabels = captureHiddenLabels(surprisalChart);
  const datasets = [];

  state.variables.forEach((v, i) => {
    const color = MOMENT_COLORS[i % MOMENT_COLORS.length];
    const points = v.surprisalHistory
      .map((s, idx) => ({ x: idx + 1, y: s }))
      .filter(p => p.y !== null);
    const style = pointSelectionStyle(points, color);
    datasets.push({
      label: `s(${v.label})`,
      data: points,
      backgroundColor: style.colors,
      borderColor: style.colors,
      pointStyle: 'circle',
      pointRadius: style.radii,
    });
    datasets.push({
      label: `avg s(${v.label})`,
      data: cumulativeAverage(points),
      type: 'line',
      borderColor: color,
      borderWidth: 1.5,
      pointStyle: 'line',
      pointRadius: 0,
      tension: 0,
    });
  });

  if (state.variables.length > 1) {
    // Sum of each variable's own marginal surprisal — a naive estimate that
    // only equals the true joint surprisal below when the variables are
    // independent.
    const sumMarginalsPoints = state.surprisalHistory.map((s, i) => ({ x: i + 1, y: s }));
    const sumStyle = pointSelectionStyle(sumMarginalsPoints, COLORS.jointAlt);
    datasets.push({
      label: 's(sum marginals)',
      data: sumMarginalsPoints,
      backgroundColor: sumStyle.colors,
      borderColor: sumStyle.colors,
      pointStyle: 'circle',
      pointRadius: sumStyle.radii,
    });
    datasets.push({
      label: 'avg s(sum marginals)',
      data: cumulativeAverage(sumMarginalsPoints),
      type: 'line',
      borderColor: COLORS.jointAlt,
      borderWidth: 1.5,
      pointStyle: 'line',
      pointRadius: 0,
      tension: 0,
    });

    const jointPoints = state.jointSurprisalHistory
      .map((s, i) => ({ x: i + 1, y: s }))
      .filter(p => p.y !== null);
    const jointStyle = pointSelectionStyle(jointPoints, COLORS.highlight);
    datasets.push({
      label: 's(joint)',
      data: jointPoints,
      backgroundColor: jointStyle.colors,
      borderColor: jointStyle.colors,
      pointStyle: 'circle',
      pointRadius: jointStyle.radii,
    });
    datasets.push({
      label: 'avg s(joint)',
      data: cumulativeAverage(jointPoints),
      type: 'line',
      borderColor: COLORS.highlight,
      borderWidth: 1.5,
      pointStyle: 'line',
      pointRadius: 0,
      tension: 0,
    });
  }

  surprisalChart.data.datasets = datasets;

  surprisalChart.options.scales.y.type = state.surprisalLogScale ? 'logarithmic' : 'linear';
  surprisalChart.options.scales.y.ticks.callback = state.surprisalLogScale
    ? (value) => Number(value).toExponential(0)
    : undefined;

  const n = state.events.length;
  const allY = datasets.flatMap(d => d.data.map(p => p.y)).filter(y => y !== null && y !== undefined);
  if (allY.length > 0) {
    surprisalChart.options.scales.x.min = 1;
    surprisalChart.options.scales.x.max = Math.max(n, 10);
  } else {
    surprisalChart.options.scales.x.min = 1;
    surprisalChart.options.scales.x.max = 10;
  }

  if (state.surprisalLogScale) {
    delete surprisalChart.options.scales.y.min;
    delete surprisalChart.options.scales.y.max;
  } else {
    surprisalChart.options.scales.y.min = 0;
    surprisalChart.options.scales.y.max = allY.length > 0 ? Math.max(...allY, 1) * 1.2 : 8;
  }

  surprisalChart.update('none');
  restoreHiddenLabels(surprisalChart, hiddenLabels);
}

function updateMomentsChart() {
  const v = findVariable(state.momentVarId);
  if (!v) {
    momentsChart.data.labels = [];
    momentsChart.data.datasets = [];
    momentsChart.update('none');
    return;
  }

  ensureMomentsTrackedUpTo(v, state.maxMomentOrder);

  const n = ownValues(v).length;
  const labels = Array.from({ length: n }, (_, i) => i + 1);
  const hiddenLabels = captureHiddenLabels(momentsChart);
  momentsChart.data.labels = labels;
  momentsChart.data.datasets = Array.from({ length: state.maxMomentOrder + 1 }, (_, i) => buildMomentDataset(v, i));
  const visibleValues = momentsChart.data.datasets.flatMap(ds => ds.data);

  momentsChart.options.scales.y.type = state.logScale ? 'logarithmic' : 'linear';
  momentsChart.options.scales.y.ticks.callback = state.logScale
    ? (value) => Number(value).toExponential(0)
    : undefined;

  if (n > 0) {
    momentsChart.options.scales.x.min = 1;
    momentsChart.options.scales.x.max = Math.max(n, 10);
    if (state.logScale) {
      delete momentsChart.options.scales.y.min;
      delete momentsChart.options.scales.y.max;
    } else {
      const bounds = niceAxisBounds(Math.min(...visibleValues), Math.max(...visibleValues));
      momentsChart.options.scales.y.min = bounds.min;
      momentsChart.options.scales.y.max = bounds.max;
    }
  } else {
    momentsChart.options.scales.x.min = 1;
    momentsChart.options.scales.x.max = 10;
    delete momentsChart.options.scales.y.min;
    delete momentsChart.options.scales.y.max;
  }

  momentsChart.update('none');
  restoreHiddenLabels(momentsChart, hiddenLabels);
}

function formatEventValue(v, event) {
  const val = event[v.id];
  if (v.kind === 'continuous') {
    const idx = getBin(v.binCfg, val);
    const lo = idx * v.binCfg.width;
    const hi = lo + v.binCfg.width;
    return `${val.toFixed(4)} (bin [${formatBinEdge(lo)}, ${formatBinEdge(hi)}))`;
  }
  return `${categoryLabel(val)} (index ${val})`;
}

function updateEventDetail() {
  const panel = document.getElementById('event-detail-panel');
  const idx = state.selectedEventIdx;
  if (idx === null) {
    panel.classList.remove('visible');
    return;
  }
  panel.classList.add('visible');
  document.getElementById('event-detail-title').textContent = `Event #${idx + 1} detail`;

  const event = state.events[idx];
  const content = document.getElementById('event-detail-content');
  content.innerHTML = '';

  for (const v of state.variables) {
    if (!(v.id in event)) continue;
    const row = document.createElement('div');
    row.className = 'event-detail-row';
    row.innerHTML = `
      <span class="edr-label">${v.label} <span class="edr-kind">${v.kind}</span></span>
      <span class="edr-value">${formatEventValue(v, event)}</span>
      <span class="edr-stat">s = ${v.surprisalHistory[idx].toFixed(3)} bits</span>
      <span class="edr-stat">H after = ${v.entropyHistory[idx].toFixed(3)} bits</span>
    `;
    content.appendChild(row);
  }

  if (state.variables.length > 1) {
    const row = document.createElement('div');
    row.className = 'event-detail-row event-detail-joint';
    const jointS = state.jointSurprisalHistory[idx];
    const jointH = state.jointEntropyHistory[idx];
    const jointText = jointS !== null
      ? `s(joint) = ${jointS.toFixed(3)} bits, H(joint) after = ${jointH.toFixed(3)} bits`
      : 's(joint): n/a (event missing a current variable)';
    row.innerHTML = `
      <span class="edr-label">Joint</span>
      <span class="edr-value"></span>
      <span class="edr-stat">s(sum marginals) = ${state.surprisalHistory[idx].toFixed(3)} bits</span>
      <span class="edr-stat">${jointText}</span>
    `;
    content.appendChild(row);
  }
}

function updateAll() {
  updateHistogram();
  updateEntropyChart();
  updateSurprisalChart();
  updateMomentsChart();
  updateEventDetail();
}

// =============================================================================
// Core Event Loop
// =============================================================================

// valuesByVarId: { [varId]: value } — a float for continuous vars, a category
// index for categorical vars. Must include a value for every current variable.
function addEvent(valuesByVarId) {
  state.events.push(valuesByVarId);

  let jointSurprisal = 0;
  for (const v of state.variables) {
    const val = valuesByVarId[v.id];
    if (v.kind === 'continuous') {
      const idx = getBin(v.binCfg, val);
      const s = marginalSurprisalBinned(v.counts, idx);
      jointSurprisal += s;
      v.surprisalHistory.push(s);
      v.counts.set(idx, (v.counts.get(idx) || 0) + 1);
      v.entropyHistory.push(entropyOfCounts(Array.from(v.counts.values())));

      const n = ownValues(v).length;
      for (const key of Object.keys(v.momentsCache)) {
        const k = Number(key);
        const cache = v.momentsCache[k];
        for (let m = 1; m <= k; m++) cache.powerSums[m] += Math.pow(val, m);
        const { raw, central, standardized } = computeMoment(cache.powerSums, n, k);
        cache.raw.push(raw);
        cache.central.push(central);
        cache.standardized.push(standardized);
      }
    } else {
      const idx = val;
      const s = marginalSurprisal(v.counts, idx);
      jointSurprisal += s;
      v.surprisalHistory.push(s);
      v.counts[idx] += 1;
      v.entropyHistory.push(entropyOfCounts(v.counts));
    }
  }

  state.surprisalHistory.push(jointSurprisal);

  if (state.variables.length > 0 && hasAllCurrentVars(valuesByVarId)) {
    const key = jointCellKey(valuesByVarId);
    const totalCells = totalJointCells();
    state.jointSurprisalHistory.push(jointSurprisalOfCounts(state.jointCounts, state.jointN, key, totalCells));
    state.jointCounts.set(key, (state.jointCounts.get(key) || 0) + 1);
    state.jointN++;
    state.jointEntropyHistory.push(jointEntropyOfCounts(state.jointCounts, state.jointN, totalCells));
  } else {
    state.jointSurprisalHistory.push(null);
    state.jointEntropyHistory.push(null);
  }

  const { varA, varB } = getHistoAxisVars();
  if ((varA || varB) && (!varA || varA.id in valuesByVarId) && (!varB || varB.id in valuesByVarId)) {
    const axisA = axisDescriptor(varA);
    const axisB = axisDescriptor(varB);
    const col = varA ? axisA.indexFor(valuesByVarId[varA.id]) : 0;
    const row = varB ? axisB.indexFor(valuesByVarId[varB.id]) : 0;
    const key = `${row},${col}`;
    if (state.histoCounts2d.has(key)) {
      state.histoCounts2d.set(key, state.histoCounts2d.get(key) + 1);
    } else {
      // No bar exists yet for this cell — either axis grew a new bin, or
      // this exact (varA bin, varB bin) pairing just hasn't happened before
      // even though both bins individually already existed. Either way a
      // new bar is needed, so rebuild the grid (and its scaffolding) rather
      // than just bumping a count in place.
      rebuildHistoGrid();
    }
  }

  updateAll();
}

function sampleAllVariables() {
  const values = {};
  for (const v of state.variables) {
    values[v.id] = v.kind === 'continuous' ? sampleSource(v.source) : sampleAlphabet(v.alphabet, v.alphabetSize);
  }
  return values;
}

function step() {
  if (!state.playing) return;
  addEvent(sampleAllVariables());
}

function startTimer() {
  stopTimer();
  state.timer = setInterval(step, Math.max(10, Math.round(1000 / state.speed)));
}

function stopTimer() {
  if (state.timer !== null) {
    clearInterval(state.timer);
    state.timer = null;
  }
}

// =============================================================================
// Event selection (surprisal-pane click-through detail view)
// =============================================================================

function selectEvent(idx) {
  if (idx === state.selectedEventIdx) {
    deselectEvent();
    return;
  }
  if (state.playing) {
    state.playing = false;
    document.getElementById('btn-play').textContent = 'Play';
    stopTimer();
  }
  state.selectedEventIdx = idx;
  alignHistoVarsToEvent(state.events[idx]);
  updateAll();
}

function deselectEvent() {
  state.selectedEventIdx = null;
  updateAll();
}

// =============================================================================
// UI: Variable cards, histogram-pair selectors, moments selector, manual event
// =============================================================================

function buildDistributionRadios(container, name, options, checkedKey, onChange) {
  container.innerHTML = '';
  for (const key of Object.keys(options)) {
    const label = document.createElement('label');
    const radio = document.createElement('input');
    radio.type = 'radio';
    radio.name = name;
    radio.value = key;
    if (key === checkedKey) radio.checked = true;
    radio.addEventListener('change', () => onChange(key));
    const text = document.createElement('span');
    text.className = 'dist-label';
    text.dataset.key = key;
    label.appendChild(radio);
    label.appendChild(text);
    container.appendChild(label);
  }
  renderDistributionLabels(container, options);
}

function renderDistributionLabels(container, options) {
  container.querySelectorAll('.dist-label').forEach(span => {
    const opt = options[span.dataset.key];
    span.textContent = state.sourcesHidden ? opt.glyph : opt.name;
    span.classList.toggle('dist-glyph', state.sourcesHidden);
  });
}

function renderAllDistributionLabels() {
  document.querySelectorAll('.source-group').forEach(container => {
    const options = container.dataset.kind === 'continuous' ? SOURCES : ALPHABETS;
    renderDistributionLabels(container, options);
  });
}

// Rebuilds everything whose *options* depend on the current variable list
// (histogram-pair dropdowns, moments-variable dropdown, manual-event inputs).
// The variable cards themselves are rebuilt separately by renderVariableList.
function refreshVariableDependentUI() {
  renderHistoSelectors();
  renderMomentVarSelector();
  renderManualEventInputs();
}

function renderHistoSelectors() {
  const selA = document.getElementById('histo-var-a');
  const selB = document.getElementById('histo-var-b');

  if (state.histoVarA !== null && !findVariable(state.histoVarA)) state.histoVarA = null;
  if (state.histoVarB !== null && !findVariable(state.histoVarB)) state.histoVarB = null;

  for (const [sel, selected] of [[selA, state.histoVarA], [selB, state.histoVarB]]) {
    sel.innerHTML = '';
    const noneOpt = document.createElement('option');
    noneOpt.value = '';
    noneOpt.textContent = '(none)';
    sel.appendChild(noneOpt);
    for (const v of state.variables) {
      const opt = document.createElement('option');
      opt.value = String(v.id);
      opt.textContent = v.label;
      if (v.id === selected) opt.selected = true;
      sel.appendChild(opt);
    }
    if (selected === null) sel.value = '';
  }
}

function renderMomentVarSelector() {
  const sel = document.getElementById('moment-var-select');
  const options = continuousVariables();

  if (state.momentVarId === null || !findVariable(state.momentVarId) || findVariable(state.momentVarId).kind !== 'continuous') {
    state.momentVarId = options.length > 0 ? options[0].id : null;
  }

  sel.innerHTML = '';
  for (const v of options) {
    const opt = document.createElement('option');
    opt.value = String(v.id);
    opt.textContent = v.label;
    if (v.id === state.momentVarId) opt.selected = true;
    sel.appendChild(opt);
  }
}

function renderManualEventInputs() {
  const container = document.getElementById('manual-event-list');
  container.innerHTML = '';
  for (const v of state.variables) {
    const row = document.createElement('div');
    row.className = 'manual-event-row';
    const span = document.createElement('span');
    span.textContent = v.label;
    row.appendChild(span);

    if (v.kind === 'continuous') {
      const input = document.createElement('input');
      input.type = 'text';
      input.placeholder = 'e.g. 0.42';
      input.dataset.varId = String(v.id);
      row.appendChild(input);
    } else {
      const select = document.createElement('select');
      select.dataset.varId = String(v.id);
      for (let i = 0; i < v.alphabetSize; i++) {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.textContent = categoryLabel(i);
        select.appendChild(opt);
      }
      row.appendChild(select);
    }
    container.appendChild(row);
  }
}

function renderVariableList() {
  const container = document.getElementById('variables-list');
  container.innerHTML = '';
  for (const v of state.variables) {
    container.appendChild(buildVariableCard(v));
  }
  renderAllDistributionLabels();
}

function buildVariableCard(v) {
  const card = document.createElement('div');
  card.className = 'variable-panel';

  const h2 = document.createElement('h2');
  const titleSpan = document.createElement('span');
  titleSpan.className = 'variable-title';
  titleSpan.textContent = v.label;
  h2.appendChild(titleSpan);

  const rightGroup = document.createElement('span');
  rightGroup.className = 'variable-right-group';
  const kindSpan = document.createElement('span');
  kindSpan.className = 'variable-kind-tag';
  kindSpan.textContent = v.kind;
  rightGroup.appendChild(kindSpan);

  const removeBtn = document.createElement('button');
  removeBtn.className = 'remove-var-btn';
  removeBtn.textContent = '×';
  removeBtn.title = `Remove ${v.label}`;
  removeBtn.addEventListener('click', () => removeVariable(v.id));
  rightGroup.appendChild(removeBtn);

  h2.appendChild(rightGroup);
  card.appendChild(h2);

  const distLabel = document.createElement('div');
  distLabel.className = 'dist-sublabel';
  distLabel.textContent = 'Distribution';
  card.appendChild(distLabel);

  const radios = document.createElement('div');
  radios.className = 'source-group';
  radios.dataset.kind = v.kind;
  card.appendChild(radios);

  if (v.kind === 'continuous') {
    buildDistributionRadios(radios, `source-${v.id}`, SOURCES, v.source, (key) => {
      v.source = key;
      updateEntropyChart();
    });

    const sliderGroup = document.createElement('div');
    sliderGroup.className = 'slider-group';
    const label = document.createElement('label');
    const valSpan = document.createElement('span');
    valSpan.textContent = v.binCfg.width;
    label.appendChild(valSpan);
    label.appendChild(document.createTextNode(' bin width'));
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '0.01';
    slider.max = '0.5';
    slider.step = '0.01';
    slider.value = String(v.binCfg.width);
    slider.addEventListener('input', () => {
      const w = parseFloat(slider.value);
      valSpan.textContent = w;
      v.binCfg = makeBinConfig(w);
      const values = ownValues(v);
      v.counts = new Map();
      for (const val of values) {
        const idx = getBin(v.binCfg, val);
        v.counts.set(idx, (v.counts.get(idx) || 0) + 1);
      }
      rebuildHistoGrid();
      rebuildJointHistories();
      updateAll();
    });
    sliderGroup.appendChild(label);
    sliderGroup.appendChild(slider);
    card.appendChild(sliderGroup);
  } else {
    buildDistributionRadios(radios, `alphabet-${v.id}`, ALPHABETS, v.alphabet, (key) => {
      v.alphabet = key;
      updateEntropyChart();
    });

    const sliderGroup = document.createElement('div');
    sliderGroup.className = 'slider-group';
    const label = document.createElement('label');
    label.appendChild(document.createTextNode('Alphabet size'));
    const valSpan = document.createElement('span');
    valSpan.textContent = v.alphabetSize;
    label.appendChild(valSpan);
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '1';
    slider.max = '10';
    slider.value = String(v.alphabetSize);
    slider.addEventListener('input', () => {
      v.alphabetSize = parseInt(slider.value);
      valSpan.textContent = v.alphabetSize;
      v.counts = new Array(v.alphabetSize).fill(0);
      v.entropyHistory = new Array(state.events.length).fill(null);
      rebuildHistoGrid();
      rebuildJointHistories();
      renderManualEventInputs();
      updateAll();
    });
    sliderGroup.appendChild(label);
    sliderGroup.appendChild(slider);
    card.appendChild(sliderGroup);
  }

  return card;
}

function addVariable(kind) {
  const v = createVariable(kind);
  state.variables.push(v);
  if (state.variables.length === 1 && state.histoVarA === null) {
    state.histoVarA = v.id;
  } else if (state.variables.length === 2 && state.histoVarB === null) {
    state.histoVarB = v.id;
  }
  renderVariableList();
  refreshVariableDependentUI();
  rebuildHistoGrid();
  rebuildJointHistories();
  updateAll();
}

function removeVariable(id) {
  state.variables = state.variables.filter(v => v.id !== id);
  if (state.histoVarA === id) state.histoVarA = null;
  if (state.histoVarB === id) state.histoVarB = null;
  if (state.momentVarId === id) state.momentVarId = null;
  renderVariableList();
  refreshVariableDependentUI();
  rebuildHistoGrid();
  rebuildJointHistories();
  updateAll();
}

function initControls() {
  const playBtn = document.getElementById('btn-play');
  playBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    playBtn.textContent = state.playing ? 'Pause' : 'Play';
    if (state.playing) startTimer(); else stopTimer();
  });

  document.getElementById('btn-reset').addEventListener('click', () => {
    resetData();
    updateAll();
  });

  document.getElementById('event-detail-close').addEventListener('click', deselectEvent);

  const opacitySlider = document.getElementById('bar-opacity-slider');
  opacitySlider.value = String(state.barOpacity);
  opacitySlider.addEventListener('input', () => {
    state.barOpacity = parseFloat(opacitySlider.value);
    updateBarOpacity();
  });

  const hideCheckbox = document.getElementById('hide-distributions');
  hideCheckbox.addEventListener('change', () => {
    state.sourcesHidden = hideCheckbox.checked;
    renderAllDistributionLabels();
    updateEntropyChart();
  });

  const speedSlider = document.getElementById('speed-slider');
  const speedVal = document.getElementById('speed-value');
  const SPEED_MIN = 1;
  const SPEED_MAX = 1000;
  const SPEED_SLIDER_MAX = parseInt(speedSlider.max);
  function sliderPosToSpeed(pos) {
    return Math.round(SPEED_MIN * Math.pow(SPEED_MAX / SPEED_MIN, pos / SPEED_SLIDER_MAX));
  }
  speedSlider.addEventListener('input', () => {
    state.speed = sliderPosToSpeed(parseInt(speedSlider.value));
    speedVal.textContent = state.speed;
    if (state.playing) startTimer();
  });

  const momentOrderSlider = document.getElementById('moment-order-slider');
  const momentOrderVal = document.getElementById('moment-order-value');
  momentOrderSlider.addEventListener('input', () => {
    state.maxMomentOrder = parseInt(momentOrderSlider.value);
    momentOrderVal.textContent = state.maxMomentOrder;
    updateMomentsChart();
  });

  document.querySelectorAll('input[name="moment-type"]').forEach(radio => {
    radio.addEventListener('change', () => {
      state.momentType = radio.value;
      updateMomentsChart();
    });
  });

  document.getElementById('moment-log-scale').addEventListener('change', (e) => {
    state.logScale = e.target.checked;
    updateMomentsChart();
  });

  document.getElementById('entropy-log-scale').addEventListener('change', (e) => {
    state.entropyLogScale = e.target.checked;
    updateEntropyChart();
  });

  document.getElementById('surprisal-log-scale').addEventListener('change', (e) => {
    state.surprisalLogScale = e.target.checked;
    updateSurprisalChart();
  });

  document.getElementById('moment-var-select').addEventListener('change', (e) => {
    state.momentVarId = parseInt(e.target.value);
    updateMomentsChart();
  });

  document.getElementById('histo-var-a').addEventListener('change', (e) => {
    state.histoVarA = e.target.value === '' ? null : parseInt(e.target.value);
    renderHistoSelectors();
    rebuildHistoGrid();
    updateAll();
  });

  document.getElementById('histo-var-b').addEventListener('change', (e) => {
    state.histoVarB = e.target.value === '' ? null : parseInt(e.target.value);
    rebuildHistoGrid();
    updateAll();
  });

  document.getElementById('btn-add-continuous').addEventListener('click', () => addVariable('continuous'));
  document.getElementById('btn-add-categorical').addEventListener('click', () => addVariable('categorical'));

  const addEventBtn = document.getElementById('btn-add-event');
  addEventBtn.addEventListener('click', () => {
    const values = {};
    let valid = true;
    for (const v of state.variables) {
      const el = document.querySelector(`#manual-event-list [data-var-id="${v.id}"]`);
      if (!el) { valid = false; continue; }
      if (v.kind === 'continuous') {
        const val = parseFloat(el.value);
        if (isNaN(val)) { valid = false; continue; }
        values[v.id] = val;
      } else {
        values[v.id] = parseInt(el.value);
      }
    }
    if (valid && state.variables.length > 0) {
      addEvent(values);
    }
  });
}

// =============================================================================
// Init
// =============================================================================

function init() {
  const v = createVariable('continuous');
  state.variables.push(v);
  state.histoVarA = v.id;

  renderVariableList();
  refreshVariableDependentUI();
  initHistogram();
  initCharts();
  initControls();
  updateAll();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
