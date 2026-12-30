// ABNN Million-Synapse Browser Workbench Orchestrator (viewer/app.mjs)
// Connects Sensory Encoders & Closed-Loop Arenas (viewer/tasks.mjs), WebGPU 1M-Synapse WGSL / CPU Worker Fallback
// (viewer/engine.mjs, viewer/worker.mjs), Calibrated 10x8 Phosphor Oscilloscope, 64x64 Cortical Activity Sheet,
// Synaptic Weight/Eligibility Matrix Inspector, URL Hash Sharing, and Accessible ARIA Controls.

import {
  DEFAULT_CONFIG,
  requestWebGpuDevice,
  WebGpuSpikingEngine,
  CpuSpikingEngine,
  serializeModelBnn,
  deserializeModelBnn,
} from './engine.mjs';
import {
  encodePoissonSpikes,
  encodeLatencySpikes,
  OutputRateFilter,
  DrawingPadTask,
  CorticalPongTask,
  ForagingArenaTask,
  MicroMnistTask,
  WaveformTask,
  xorshift32,
} from './tasks.mjs';
import { fitCanvas, drawGraticule10x8, drawPhosphorTrace, INK, FONT } from './plot.mjs';

// ---- DOM Elements ----
const taskSelect = document.querySelector('#taskSelect');
const encoderSelect = document.querySelector('#encoderSelect');
const membraneSelect = document.querySelector('#membraneSelect');
const runToggleBtn = document.querySelector('#runToggleBtn');
const rewardBtn = document.querySelector('#rewardBtn');
const punishBtn = document.querySelector('#punishBtn');
const settingsBtn = document.querySelector('#settingsBtn');
const shareBtn = document.querySelector('#shareBtn');
const ledgerEl = document.querySelector('#ledger');
const adapterBanner = document.querySelector('#adapterBanner');
const adapterBannerText = document.querySelector('#adapterBannerText');
const bannerDismissBtn = document.querySelector('#bannerDismissBtn');

const arenaTitle = document.querySelector('#arenaTitle');
const arenaTelemetry = document.querySelector('#arenaTelemetry');
const taskCanvas = document.querySelector('#taskCanvas');
const taskHint = document.querySelector('#taskHint');
const padControls = document.querySelector('#padControls');
const padSampleMnistBtn = document.querySelector('#padSampleMnistBtn');
const padClearBtn = document.querySelector('#padClearBtn');

const primaryCanvas = document.querySelector('#primaryCanvas');
const primaryReadout = document.querySelector('#primaryReadout');
const topStagePill = document.querySelector('#topStagePill');
const scopeCanvas = document.querySelector('#scopeCanvas');
const scopeReadout = document.querySelector('#scopeReadout');
const scopePill = document.querySelector('#scopePill');
const statusText = document.querySelector('#statusText');
const backendBadge = document.querySelector('#backendBadge');
const ariaLive = document.querySelector('#ariaLive');
const cooldownBadge = document.querySelector('#cooldownBadge');

const slTeacher = document.querySelector('#slTeacher');
const slEtaRew = document.querySelector('#slEtaRew');
const slTauE = document.querySelector('#slTauE');
const slTargetHz = document.querySelector('#slTargetHz');
const slExplore = document.querySelector('#slExplore');

const settingsModal = document.querySelector('#settingsModal');
const backendModeSelect = document.querySelector('#backendModeSelect');
const synCountSelect = document.querySelector('#synCountSelect');
const exportBnnBtn = document.querySelector('#exportBnnBtn');
const importBnnBtn = document.querySelector('#importBnnBtn');
const importBnnInput = document.querySelector('#importBnnInput');
const resetNetBtn = document.querySelector('#resetNetBtn');
const closeSettingsBtn = document.querySelector('#closeSettingsBtn');

// ---- Runtime State ----
const state = {
  running: true,
  backendPreference: 'auto', // 'auto' | 'webgpu' | 'cpu'
  activeBackend: 'initializing',
  adapterName: '',
  webgpuSynapses: 1_000_000,
  explicitSynCount: false,
  taskName: 'pong',
  encoderMode: 'poisson',
  membraneMode: 'lif',
  activeView: 'sheet', // 'sheet' | 'weights' | 'eligibility'
  activeScope: 'raster', // 'raster' | 'dopamine' | 'rates'
  selectedPopulation: 'output',
  selectedSynapseGroup: 'in-out',
  hoveredSheetCell: null,
  cfg: { ...DEFAULT_CONFIG },
  emaLoss: 0.18,
  bestEmaLoss: 0.18,
  inCooldown: false,
  cooldownTicks: 0,
  dopamine: 0.0,
  rNorm: 0.0,
  dwRew: 0.0,
  dwTeach: 0.0,
  fps: 60,
  tick: 0,
  mnistSampleCursor: 0,
};

const HISTORY_LEN = 220;
const histDopamine = new Float32Array(HISTORY_LEN);
const histDwRew = new Float32Array(HISTORY_LEN);
const histLoss = new Float32Array(HISTORY_LEN).fill(0.18);
const histOutRate = new Float32Array(HISTORY_LEN);
const rasterEvents = []; // { tick, row, pop } within rolling window

const rngEnc = xorshift32(20260706);
const afferentBuf = new Uint8Array(DEFAULT_CONFIG.nInput);
const rateFilter = new OutputRateFilter(DEFAULT_CONFIG.nOutput, 0.024, 10);

const tasks = {
  pong: new CorticalPongTask(DEFAULT_CONFIG.nInput, DEFAULT_CONFIG.nOutput),
  pad: new DrawingPadTask(DEFAULT_CONFIG.nInput, DEFAULT_CONFIG.nOutput),
  forage: new ForagingArenaTask(DEFAULT_CONFIG.nInput, DEFAULT_CONFIG.nOutput),
  mnist: new MicroMnistTask(DEFAULT_CONFIG.nInput, DEFAULT_CONFIG.nOutput),
  wave: new WaveformTask(DEFAULT_CONFIG.nInput, DEFAULT_CONFIG.nOutput),
};

// Live telemetry mirrors (populated by WebGPU staging readback or CPU Worker frame messages)
let gpuEngine = null;
let cpuWorker = null;
let cpuInlineFallback = null;
let workerBusy = false;
let backendReady = false;
let hasRenderedLiveReadback = false;
let lastTelemetryDomTs = 0;
let graphMeta = null;
let liveV = new Float32Array(DEFAULT_CONFIG.nInput + DEFAULT_CONFIG.nOutput + DEFAULT_CONFIG.nHidden).fill(-65);
let liveVTh = new Float32Array(liveV.length).fill(-52);
let liveRateHz = new Float32Array(liveV.length);
let liveSpikes = new Uint8Array(liveV.length);
let liveInspector = null;

// Offscreen 64x64 cortical sheet texture for crisp nearest-neighbor phosphor scaling
const sheetOffscreen = document.createElement('canvas');
sheetOffscreen.width = 64;
sheetOffscreen.height = 64;
const sheetOffCtx = sheetOffscreen.getContext('2d');
const sheetImgData = sheetOffCtx.createImageData(64, 64);

// ---- URL Hash State Encoding / Decoding ----
function loadHashState() {
  const raw = location.hash.replace(/^#/, '');
  if (!raw) return;
  const params = new URLSearchParams(raw);
  if (params.get('task') && tasks[params.get('task')]) state.taskName = params.get('task');
  if (params.get('enc') && ['poisson', 'latency'].includes(params.get('enc'))) state.encoderMode = params.get('enc');
  if (params.get('mem') && ['lif', 'izh'].includes(params.get('mem'))) state.membraneMode = params.get('mem');
  if (params.get('view') && ['sheet', 'weights', 'eligibility'].includes(params.get('view'))) state.activeView = params.get('view');
  if (params.get('scope') && ['raster', 'dopamine', 'rates'].includes(params.get('scope'))) state.activeScope = params.get('scope');
  if (params.get('backend') && ['auto', 'webgpu', 'cpu'].includes(params.get('backend'))) state.backendPreference = params.get('backend');
  if (params.get('syn')) {
    const n = Number(params.get('syn'));
    if ([1000000, 262144, 65536].includes(n)) {
      state.webgpuSynapses = n;
      state.explicitSynCount = true;
    }
  }
  if (params.get('pop')) state.selectedPopulation = params.get('pop');
  if (params.get('grp')) state.selectedSynapseGroup = params.get('grp');
  if (params.get('tr')) state.cfg.teacherRate = Math.max(0, Math.min(1, Number(params.get('tr'))));
  if (params.get('eta')) state.cfg.etaRewardOut = Math.max(0, Math.min(0.5, Number(params.get('eta'))));
  if (params.get('hz')) state.cfg.targetHz = Math.max(2, Math.min(40, Number(params.get('hz'))));
}

function encodeHashState() {
  const p = new URLSearchParams();
  p.set('task', state.taskName);
  p.set('enc', state.encoderMode);
  p.set('mem', state.membraneMode);
  p.set('view', state.activeView);
  p.set('scope', state.activeScope);
  p.set('pop', state.selectedPopulation);
  p.set('grp', state.selectedSynapseGroup);
  p.set('tr', state.cfg.teacherRate.toFixed(2));
  p.set('eta', state.cfg.etaRewardOut.toFixed(2));
  p.set('hz', String(Math.round(state.cfg.targetHz)));
  if (state.backendPreference !== 'auto') p.set('backend', state.backendPreference);
  if (state.webgpuSynapses !== 1_000_000) p.set('syn', String(state.webgpuSynapses));
  return `#${p.toString()}`;
}

function syncDomControlsFromState() {
  taskSelect.value = state.taskName;
  encoderSelect.value = state.encoderMode;
  membraneSelect.value = state.membraneMode;
  backendModeSelect.value = state.backendPreference;
  synCountSelect.value = String(state.webgpuSynapses);

  slTeacher.value = String(state.cfg.teacherRate);
  document.querySelector('#valTeacher').textContent = state.cfg.teacherRate.toFixed(2);
  slEtaRew.value = String(state.cfg.etaRewardOut);
  document.querySelector('#valEtaRew').textContent = state.cfg.etaRewardOut.toFixed(2);
  slTauE.value = String(state.cfg.kTauE);
  document.querySelector('#valTauE').textContent = state.cfg.kTauE.toFixed(3);
  slTargetHz.value = String(state.cfg.targetHz);
  document.querySelector('#valTargetHz').textContent = `${Math.round(state.cfg.targetHz)} Hz`;
  slExplore.value = String(state.cfg.exploreScale);
  document.querySelector('#valExplore').textContent = state.cfg.exploreScale.toFixed(2);

  for (const btn of document.querySelectorAll('[data-view]')) {
    btn.setAttribute('aria-selected', String(btn.dataset.view === state.activeView));
  }
  for (const btn of document.querySelectorAll('[data-scope]')) {
    btn.setAttribute('aria-selected', String(btn.dataset.scope === state.activeScope));
  }
  for (const btn of document.querySelectorAll('[data-population]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.population === state.selectedPopulation));
  }
  for (const btn of document.querySelectorAll('[data-synapse-group]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.synapseGroup === state.selectedSynapseGroup));
  }
  updateTaskToolbar();
}

function updateTaskToolbar() {
  const isPad = state.taskName === 'pad';
  padControls.style.display = isPad ? 'flex' : 'none';
  const titles = {
    pong: ['CORTICAL PONG REFLEX ARENA', 'Motor UP/DOWN readout steers right paddle · +REWARD on intercept'],
    pad: ['2D SENSORY DRAWING PAD (16×16)', 'Draw with pointer (Shift+Drag to erase) · click digits or +REWARD'],
    forage: ['EMBODIED FORAGING ARENA', '4-quadrant motor readout steers chemotaxis toward beacons (+REWARD)'],
    mnist: ['MICRO-MNIST STREAM (<64 KB)', 'Streaming 320×16×16 4-bit digits · zero 56 MB binary fetches'],
    wave: ['PHASE-SHIFTED SINUSOID', 'Native macOS FunctionalDataset benchmark · continuous rate matching'],
  };
  const [t, hint] = titles[state.taskName] || titles.pong;
  arenaTitle.textContent = t;
  taskHint.textContent = hint;
}

// ---- Engine Initialization (WebGPU 1M-Synapse -> Web Worker CPU Fallback) ----
async function initSpikingBackend() {
  backendReady = false;
  hasRenderedLiveReadback = false;
  if (gpuEngine) {
    gpuEngine.destroy();
    gpuEngine = null;
  }
  if (cpuWorker) {
    cpuWorker.terminate();
    cpuWorker = null;
    workerBusy = false;
  }
  cpuInlineFallback = null;
  graphMeta = null;

  state.cfg.membraneMode = state.membraneMode;

  if (state.backendPreference !== 'cpu') {
    try {
      const gpu = await requestWebGpuDevice();
      if (gpu) {
        if (gpu.isFallback && state.backendPreference === 'auto' && !state.explicitSynCount) {
          state.webgpuSynapses = state.cfg.cpuFallbackSynapses;
          synCountSelect.value = String(state.webgpuSynapses);
        }
        const gpuCfg = { ...state.cfg, nSynapses: state.webgpuSynapses };
        const eng = new WebGpuSpikingEngine(gpu.device, gpu.label, gpuCfg, 1337);
        await eng.init();
        gpuEngine = eng;
        graphMeta = eng.graph;
        state.activeBackend = 'webgpu';
        state.adapterName = gpu.label;
        eng.onReadback = (rb) => {
          if (gpuEngine !== eng) return;
          liveV = eng.v;
          liveVTh = eng.vTh;
          liveRateHz = eng.rateHz;
          liveSpikes = eng.spikes;
          if (eng.inspectorSlices) liveInspector = eng.inspectorSlices;
          state.dwRew = rb.dwRew;
          state.dwTeach = rb.dwTeach;
          pushHistory(histDwRew, rb.dwRew);
          recordRasterSpikes(rb.clock);
          if (!hasRenderedLiveReadback || performance.now() - lastTelemetryDomTs >= 60) {
            hasRenderedLiveReadback = true;
            updateTelemetryDom();
          }
        };
        // Flush initial packed synapse upload, warm up WGSL pipelines, and populate live readouts before boot signals ready
        for (let w = 0; w < 4; w++) {
          await advanceSimulationStep(w === 3, w === 3);
        }
        hasRenderedLiveReadback = true;
        updateTelemetryDom();
        backendReady = true;
        adapterBanner.style.display = 'none';
        const synBadge = graphMeta.nSynapses >= 1_000_000
          ? `${(graphMeta.nSynapses / 1e6).toFixed(2)}M`
          : `${(graphMeta.nSynapses / 1e3).toFixed(1)}K`;
        statusText.textContent = `WebGPU WGSL active (${gpu.label}) · ${graphMeta.nSynapses.toLocaleString()} packed 16-byte synapses · sel/spiking.sel`;
        backendBadge.textContent = `WEBGPU · ${synBadge} SYN · MIT`;
        return;
      }
    } catch (err) {
      console.warn('WebGPU init fallback to CPU Worker:', err);
      if (gpuEngine) {
        gpuEngine.destroy();
        gpuEngine = null;
      }
      graphMeta = null;
    }
  }

  // Fallback or explicit CPU mode: run deterministic Web Worker flat-buffer stepper at 65,536 synapses
  const cpuCfg = { ...state.cfg, nSynapses: state.cfg.cpuFallbackSynapses };
  const reason = state.backendPreference === 'cpu'
    ? 'Manual CPU Worker mode selected in Settings'
    : 'WebGPU unavailable on this browser/adapter — running deterministic Web-Worker CPU flat-buffer fallback';

  adapterBannerText.innerHTML = `<b>CPU FALLBACK ACTIVE:</b> ${reason} (<b>${cpuCfg.nSynapses.toLocaleString()}</b> packed synapses via <code>viewer/spiking.sel.mjs</code>).`;
  adapterBanner.style.display = 'flex';

  try {
    const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Worker init timeout')), 5000);
      worker.onmessage = (ev) => {
        if (ev.data?.type === 'ready') {
          clearTimeout(timer);
          graphMeta = ev.data.graphMeta;
          liveInspector = ev.data.inspectorSlices;
          resolve();
        }
      };
      worker.onerror = (e) => {
        clearTimeout(timer);
        reject(e);
      };
      worker.postMessage({ type: 'init', cfg: cpuCfg, seed: 1337 });
    });

    worker.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === 'frame') {
        workerBusy = false;
        liveV = msg.v;
        liveVTh = msg.vTh;
        liveRateHz = msg.rateHz;
        liveSpikes = msg.spikes;
        if (msg.inspectorSlices) liveInspector = msg.inspectorSlices;
        ingestStepStats(msg.stats);
        if (!hasRenderedLiveReadback || performance.now() - lastTelemetryDomTs >= 60) {
          hasRenderedLiveReadback = true;
          updateTelemetryDom();
        }
      } else if (msg.type === 'exported_bnn') {
        triggerDownloadBnn(msg.buffer);
      } else if (msg.type === 'imported_bnn') {
        announce(msg.ok ? 'Loaded model.bnn checkpoint into CPU Worker.' : `Checkpoint rejected: ${msg.reason}`);
      }
    };
    cpuWorker = worker;
    state.activeBackend = 'cpu-worker';
    state.adapterName = 'Web Worker Float32Array';
    updateTelemetryDom();
    backendReady = true;
    statusText.textContent = `CPU Web Worker active · ${graphMeta.nSynapses.toLocaleString()} packed synapses · sel/spiking.sel`;
    backendBadge.textContent = `CPU WORKER · ${(graphMeta.nSynapses / 1e3).toFixed(1)}K SYN · MIT`;
  } catch (workerErr) {
    // Synchronous fallback if Worker is restricted
    cpuInlineFallback = new CpuSpikingEngine(cpuCfg, 1337);
    graphMeta = cpuInlineFallback.graph;
    state.activeBackend = 'cpu-inline';
    for (let w = 0; w < 4; w++) {
      await advanceSimulationStep();
    }
    hasRenderedLiveReadback = true;
    updateTelemetryDom();
    backendReady = true;
    statusText.textContent = `CPU Float32Array active · ${graphMeta.nSynapses.toLocaleString()} synapses · sel/spiking.sel`;
    backendBadge.textContent = `CPU · ${(graphMeta.nSynapses / 1e3).toFixed(1)}K SYN · MIT`;
  }
}

function pushHistory(arr, val) {
  arr.copyWithin(0, 1);
  arr[arr.length - 1] = val;
}

function recordRasterSpikes(tick) {
  if (!graphMeta) return;
  const { nInput, nOutput, nHidExc, nNeuron } = graphMeta;
  // Map 64 raster tracks across the 4 populations (16 tracks each) so every population is visible!
  for (let row = 0; row < 64; row++) {
    let idx = 0;
    let pop = 'input';
    if (row < 16) {
      idx = Math.floor((row / 16) * nInput);
      pop = 'input';
    } else if (row < 32) {
      idx = nInput + Math.floor(((row - 16) / 16) * nOutput);
      pop = 'output';
    } else if (row < 52) {
      idx = nInput + nOutput + Math.floor(((row - 32) / 20) * nHidExc);
      pop = 'hid-exc';
    } else {
      const inhStart = nInput + nOutput + nHidExc;
      idx = inhStart + Math.floor(((row - 52) / 12) * Math.max(1, nNeuron - inhStart));
      pop = 'hid-inh';
    }
    if (liveSpikes[idx]) {
      rasterEvents.push({ tick, row, pop });
    }
  }
  const cutoff = tick - 220;
  while (rasterEvents.length > 0 && rasterEvents[0].tick < cutoff) {
    rasterEvents.shift();
  }
}

function ingestStepStats(stats, includeBufferStats = true) {
  state.tick = stats.clock;
  state.dopamine = stats.dopamine;
  state.rNorm = stats.rNorm;
  pushHistory(histDopamine, stats.dopamine);

  if (includeBufferStats) {
    state.dwRew = stats.dwRew;
    state.dwTeach = stats.dwTeach;
    pushHistory(histDwRew, stats.dwRew);
    recordRasterSpikes(stats.clock);
  }
}

// ---- Phasic Dopamine Injection (+REWARD / -PUNISH) ----
export function injectPhasicDopamine(pulse, label) {
  state.dopamine = Math.max(-2.5, Math.min(2.5, state.dopamine + pulse));
  pushHistory(histDopamine, state.dopamine);
  if (gpuEngine) gpuEngine.injectDopamine(pulse);
  if (cpuWorker) cpuWorker.postMessage({ type: 'dopamine', pulse });
  if (cpuInlineFallback) cpuInlineFallback.injectDopamine(pulse);
  announce(`${label} dopamine pulse (${pulse > 0 ? '+' : ''}${pulse.toFixed(2)}) injected into STDP eligibility field.`);
}

function announce(msg) {
  statusText.textContent = msg;
  ariaLive.textContent = msg;
}

// ---- Simulation Stepper ----
let pendingExternalReward = 0.0;

async function advanceSimulationStep(syncReadback = false, wantReadback = true) {
  if (!graphMeta) return;
  const activeTask = tasks[state.taskName];
  const outStart = graphMeta.nInput;
  const outSpikesSlice = liveSpikes.subarray(outStart, outStart + graphMeta.nOutput);

  // Filter readout rates via sel/spiking.sel `readout_filter_step`
  const taskOut = activeTask.step(rateFilter.rescaled);
  const rescaled = rateFilter.process(outSpikesSlice, taskOut.expected, state.cfg.dtMs * 0.001, true);

  // Compute task MSE loss & EMA loss guard-rail (from owl/behaviors/reward-modulated-learning.md)
  let mse = 0;
  let meanOutHz = 0;
  for (let o = 0; o < graphMeta.nOutput; o++) {
    const err = rescaled[o] - taskOut.expected[o];
    mse += err * err;
    meanOutHz += liveRateHz[outStart + o] || 0;
  }
  mse /= Math.max(1, graphMeta.nOutput);
  meanOutHz /= Math.max(1, graphMeta.nOutput);

  state.emaLoss = 0.96 * state.emaLoss + 0.04 * mse;
  if (state.emaLoss < state.bestEmaLoss) state.bestEmaLoss = state.emaLoss;
  if (!state.inCooldown && state.emaLoss > 1.15 * state.bestEmaLoss && state.tick > 120) {
    state.inCooldown = true;
    state.cooldownTicks = 500;
  }
  if (state.inCooldown) {
    state.cooldownTicks--;
    if (state.cooldownTicks <= 0) state.inCooldown = false;
  }
  const gainMult = state.inCooldown ? 0.25 : 1.0;
  if (gpuEngine) gpuEngine.kGain = gainMult;
  if (cpuInlineFallback) cpuInlineFallback.kGain = gainMult;

  pushHistory(histLoss, state.emaLoss);
  pushHistory(histOutRate, meanOutHz);

  // Encode sensory spikes strictly into [0, nInput)
  if (state.encoderMode === 'poisson') {
    encodePoissonSpikes(taskOut.input, graphMeta.nInput, state.cfg.dtMs, 380.0, rngEnc, afferentBuf);
  } else {
    encodeLatencySpikes(taskOut.input, graphMeta.nInput, state.tick, 12, state.cfg.dtMs, afferentBuf);
  }

  const totalReward = (taskOut.rewardPulse || 0) + pendingExternalReward;
  pendingExternalReward = 0.0;

  if (gpuEngine) {
    gpuEngine.gain.set(rateFilter.gain);
    gpuEngine.bias.set(rateFilter.bias);
    const stats = await gpuEngine.step(afferentBuf, taskOut.expected, totalReward, syncReadback, wantReadback);
    liveV = gpuEngine.v;
    liveVTh = gpuEngine.vTh;
    liveRateHz = gpuEngine.rateHz;
    liveSpikes = gpuEngine.spikes;
    if (gpuEngine.inspectorSlices) liveInspector = gpuEngine.inspectorSlices;
    ingestStepStats(stats, false);
  } else if (cpuWorker) {
    if (!workerBusy) {
      workerBusy = true;
      cpuWorker.postMessage({
        type: 'step',
        reqId: state.tick + 1,
        afferentSpikes: afferentBuf,
        expectedOut: taskOut.expected,
        externalReward: totalReward,
      });
    }
  } else if (cpuInlineFallback) {
    cpuInlineFallback.gain.set(rateFilter.gain);
    cpuInlineFallback.bias.set(rateFilter.bias);
    const stats = cpuInlineFallback.step(afferentBuf, taskOut.expected, totalReward);
    liveV = cpuInlineFallback.v;
    liveVTh = cpuInlineFallback.vTh;
    liveRateHz = cpuInlineFallback.rateHz;
    liveSpikes = cpuInlineFallback.spikes;
    ingestStepStats(stats);
  }
}

// ---- Rendering: Task Arena Canvas ----
function renderTaskArena() {
  const { ctx, w, h } = fitCanvas(taskCanvas);
  const t = tasks[state.taskName];

  if (state.taskName === 'pong') {
    // Calibrated monochrome Pong arena
    ctx.strokeStyle = INK.grid;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * 0.5, h);
    ctx.stroke();
    ctx.setLineDash([]);

    // Left reflecting wall
    ctx.fillStyle = '#44444d';
    ctx.fillRect(4, 6, 3, h - 12);

    // Ball trail
    for (let i = 0; i < t.trail.length; i++) {
      const [bx, by] = t.trail[i];
      const alpha = ((i + 1) / t.trail.length) * 0.45;
      ctx.fillStyle = `rgba(245,245,250,${alpha.toFixed(3)})`;
      ctx.fillRect(bx * w - 2, by * h - 2, 4, 4);
    }

    // Ball
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(t.ballX * w, t.ballY * h, 5, 0, Math.PI * 2);
    ctx.fill();

    // Right cortical paddle
    const py = (t.paddleY - t.paddleH * 0.5) * h;
    const ph = t.paddleH * h;
    ctx.fillStyle = '#fafafa';
    ctx.fillRect(w * 0.92 - 3, py, 6, ph);
    ctx.strokeStyle = '#777782';
    ctx.strokeRect(w * 0.92 - 5, py - 2, 10, ph + 4);

    arenaTelemetry.textContent = `HITS ${t.hits} · MISS ${t.misses} · RALLY ${t.rally} (BEST ${t.bestRally})`;
  } else if (state.taskName === 'pad' || state.taskName === 'mnist') {
    const pixels = state.taskName === 'pad' ? t.pixels : t.currentPixels();
    const targetDigit = state.taskName === 'pad' ? t.targetClass : t.currentDigit();
    const pred = t.predictedClass;

    const padSize = Math.min(w * 0.62, h - 16);
    const ox = 10;
    const oy = (h - padSize) * 0.5;
    const cell = padSize / 16;

    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const val = pixels[y * 16 + x];
        const lum = Math.round(14 + val * 241);
        ctx.fillStyle = `rgb(${lum},${lum},${Math.min(255, lum + 3)})`;
        ctx.fillRect(ox + x * cell, oy + y * cell, Math.ceil(cell - 0.5), Math.ceil(cell - 0.5));
      }
    }
    ctx.strokeStyle = INK.axis;
    ctx.strokeRect(ox - 0.5, oy - 0.5, padSize + 1, padSize + 1);

    // 10-class readout bar histogram on right side
    const bx0 = ox + padSize + 14;
    const bw = Math.max(40, w - bx0 - 10);
    ctx.fillStyle = INK.mid;
    ctx.font = FONT;
    ctx.fillText(`TGT:${targetDigit} PRED:${pred}`, bx0, oy + 9);

    for (let c = 0; c < 10; c++) {
      const score = Math.max(0, Math.min(1, t.classScores[c] || 0));
      const ry = oy + 16 + c * ((padSize - 16) / 10);
      const rh = Math.max(5, (padSize - 26) / 10 - 2);
      ctx.fillStyle = c === targetDigit ? '#ffffff' : '#888892';
      ctx.fillText(String(c), bx0, ry + rh - 1);
      ctx.fillStyle = '#18181c';
      ctx.fillRect(bx0 + 12, ry, bw - 14, rh);
      ctx.fillStyle = c === pred ? '#ffffff' : (c === targetDigit ? '#b4b4c0' : '#585862');
      ctx.fillRect(bx0 + 12, ry, (bw - 14) * score, rh);
    }

    if (state.taskName === 'pad') {
      arenaTelemetry.textContent = `TARGET [${targetDigit}] · PRED [${pred}]`;
    } else {
      arenaTelemetry.textContent = `DIGIT #${t.cursor} [${targetDigit}] · ACC ${(t.rollingAccuracy * 100).toFixed(0)}%`;
    }
  } else if (state.taskName === 'forage') {
    // 2D chemotaxis foraging field
    ctx.strokeStyle = INK.grid;
    for (let i = 1; i < 8; i++) {
      ctx.beginPath();
      ctx.moveTo((i * w) / 8, 0);
      ctx.lineTo((i * w) / 8, h);
      ctx.moveTo(0, (i * h) / 8);
      ctx.lineTo(w, (i * h) / 8);
      ctx.stroke();
    }

    // Nutrient beacons (bright concentric phosphor rings)
    for (const [fx, fy] of t.food) {
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.beginPath();
      ctx.arc(fx * w, fy * h, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(fx * w, fy * h, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Hazards (dashed X markers)
    ctx.strokeStyle = '#9696a2';
    for (const [hx, hy] of t.hazards) {
      const px = hx * w, py = hy * h;
      ctx.beginPath();
      ctx.moveTo(px - 6, py - 6);
      ctx.lineTo(px + 6, py + 6);
      ctx.moveTo(px + 6, py - 6);
      ctx.lineTo(px - 6, py + 6);
      ctx.stroke();
    }

    // Agent trail & soma
    ctx.strokeStyle = 'rgba(240,240,248,0.5)';
    ctx.beginPath();
    t.trail.forEach(([tx, ty], i) => (i ? ctx.lineTo(tx * w, ty * h) : ctx.moveTo(tx * w, ty * h)));
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(t.agentX * w, t.agentY * h, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0a0a0a';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    arenaTelemetry.textContent = `BEACONS ${t.collected} · HAZARDS ${t.hazardsHit}`;
  } else if (state.taskName === 'wave') {
    const box = { x: 12, y: 14, w: w - 24, h: h - 28 };
    drawGraticule10x8(ctx, box);
    drawPhosphorTrace(ctx, box, t.expectedBuf, 0, 1, { color: '#8e8e98', width: 1.3, dash: [5, 4] });
    drawPhosphorTrace(ctx, box, rateFilter.rescaled, 0, 1, { color: '#ffffff', width: 1.8, glow: true });
    arenaTelemetry.textContent = `PHASE ${(t.phase / Math.PI).toFixed(2)}π · MSE ${state.emaLoss.toFixed(4)}`;
  }
}

// ---- Rendering: Primary Cortical Sheet / Synaptic Weight Matrix / Eligibility Field ----
function renderPrimaryStage() {
  const { ctx, w, h } = fitCanvas(primaryCanvas);
  if (!graphMeta) return;

  if (state.activeView === 'sheet') {
    const hidStart = graphMeta.nInput + graphMeta.nOutput;
    const data = sheetImgData.data;
    const isIzh = state.membraneMode === 'izh';
    const vLo = -70.0;
    const vHi = isIzh ? 25.0 : -46.0;

    let activeSpikes = 0;
    let meanTh = 0;
    for (let i = 0; i < 4096; i++) {
      const n = hidStart + (i % graphMeta.nHidden);
      const spk = liveSpikes[n];
      const v = liveV[n];
      const th = liveVTh[n];
      meanTh += th;
      let lum = 12;
      if (spk) {
        lum = 255;
        activeSpikes++;
      } else {
        const norm = Math.max(0, Math.min(1, (v - vLo) / (vHi - vLo)));
        lum = Math.round(12 + Math.pow(norm, 1.25) * 198);
      }
      const p = i * 4;
      data[p] = lum;
      data[p + 1] = lum;
      data[p + 2] = Math.min(255, lum + (spk ? 0 : 4));
      data[p + 3] = 255;
    }
    meanTh /= 4096;
    sheetOffCtx.putImageData(sheetImgData, 0, 0);

    // Layout: Left 16x16 Afferent Input Mini-Sheet, Center 64x64 Cortical Activity Sheet, Right 8x8 Output Motor/Class Sheet
    const sheetSize = Math.min(w * 0.56, h - 28);
    const sx = Math.round((w - sheetSize) * 0.5);
    const sy = Math.round((h - sheetSize) * 0.5 + 4);

    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(sheetOffscreen, sx, sy, sheetSize, sheetSize);
    ctx.restore();

    // Subtle 8x8 cortical macro-column grid overlay
    ctx.strokeStyle = 'rgba(255,255,255,0.09)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 8; g++) {
      const gx = Math.round(sx + (g * sheetSize) / 8) + 0.5;
      const gy = Math.round(sy + (g * sheetSize) / 8) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, sy);
      ctx.lineTo(gx, sy + sheetSize);
      ctx.moveTo(sx, gy);
      ctx.lineTo(sx + sheetSize, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = state.selectedPopulation.startsWith('hid') ? '#ffffff' : INK.axis;
    ctx.strokeRect(sx - 0.5, sy - 0.5, sheetSize + 1, sheetSize + 1);

    ctx.fillStyle = INK.mid;
    ctx.fillText('CORTICAL SHEET 64×64 (EXC/INH)', sx, sy - 6);

    // Left mini-map: 16x16 Afferent Input Slice
    const miniIn = Math.min(sx - 28, sheetSize * 0.44);
    if (miniIn >= 48) {
      const ix0 = Math.round((sx - miniIn) * 0.5);
      const iy0 = Math.round(sy + (sheetSize - miniIn) * 0.5);
      const cell = miniIn / 16;
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          const idx = r * 16 + c;
          const spk = liveSpikes[idx];
          const hz = Math.min(1, (liveRateHz[idx] || 0) / 140);
          const lum = spk ? 255 : Math.round(14 + hz * 185);
          ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
          ctx.fillRect(ix0 + c * cell, iy0 + r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
      ctx.strokeStyle = state.selectedPopulation === 'input' ? '#ffffff' : INK.axis;
      ctx.strokeRect(ix0 - 0.5, iy0 - 0.5, miniIn + 1, miniIn + 1);
      ctx.fillStyle = INK.low;
      ctx.fillText('IN 16×16', ix0, iy0 - 5);
    }

    // Right mini-map: 8x8 Readout Output Slice
    const rightSpace = w - (sx + sheetSize);
    const miniOut = Math.min(rightSpace - 28, sheetSize * 0.44);
    if (miniOut >= 48) {
      const ox0 = Math.round(sx + sheetSize + (rightSpace - miniOut) * 0.5);
      const oy0 = Math.round(sy + (sheetSize - miniOut) * 0.5);
      const cell = miniOut / 8;
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const o = r * 8 + c;
          const n = graphMeta.nInput + o;
          const spk = liveSpikes[n];
          const rate = rateFilter.rescaled[o] || 0;
          const lum = spk ? 255 : Math.round(14 + rate * 200);
          ctx.fillStyle = `rgb(${lum},${lum},${lum})`;
          ctx.fillRect(ox0 + c * cell, oy0 + r * cell, Math.ceil(cell - 0.5), Math.ceil(cell - 0.5));
        }
      }
      ctx.strokeStyle = state.selectedPopulation === 'output' ? '#ffffff' : INK.axis;
      ctx.strokeRect(ox0 - 0.5, oy0 - 0.5, miniOut + 1, miniOut + 1);
      ctx.fillStyle = INK.low;
      ctx.fillText('OUT 8×8', ox0, oy0 - 5);
    }

    let hoverLine = '';
    if (state.hoveredSheetCell) {
      const [cx, cy] = state.hoveredSheetCell;
      const hIdx = hidStart + cy * 64 + cx;
      if (hIdx < liveV.length) {
        hoverLine = `\nPROBE (${cx},${cy}) V=${liveV[hIdx].toFixed(1)}mV θ=${liveVTh[hIdx].toFixed(1)}mV ${liveRateHz[hIdx].toFixed(1)}Hz`;
      }
    }

    primaryReadout.textContent =
      `SYNAPSES ${graphMeta.nSynapses.toLocaleString()} · SPIKES ${activeSpikes}/tick\n` +
      `MEAN θ_homeo ${meanTh.toFixed(2)} mV · MODE ${state.membraneMode.toUpperCase()}${hoverLine}`;
    topStagePill.innerHTML = `V_m sheet · <b>${graphMeta.nSynapses.toLocaleString()}</b> packed synapses`;
  } else {
    // WEIGHT MATRIX or ELIGIBILITY & DOPAMINE FIELD inspector for the selected synapse group
    const groupOrder = ['in-out', 'in-hid', 'exc-hid', 'inh-hid', 'hid-out'];
    const gIdx = Math.max(0, groupOrder.indexOf(state.selectedSynapseGroup));
    const showTrace = state.activeView === 'eligibility';

    const side = 16; // 16x16 = 256 inspected synapses in selected projection slice
    const matSize = Math.min(w * 0.48, h - 34);
    const mx = 22;
    const my = Math.round((h - matSize) * 0.5 + 6);
    const cell = matSize / side;

    const vals = new Float32Array(256);
    let sumW = 0;
    let sumAbsE = 0;

    if (liveInspector) {
      const sLen = liveInspector.sliceLen;
      for (let i = 0; i < 256; i++) {
        const k = gIdx * sLen + (i % sLen);
        const wVal = liveInspector.synF32[k * 4 + 2] || 0;
        const eVal = liveInspector.traces[k] || 0;
        sumW += wVal;
        sumAbsE += Math.abs(eVal);
        vals[i] = showTrace ? eVal : wVal;
      }
    } else if (cpuInlineFallback) {
      const grp = cpuInlineFallback.graph.groups[gIdx];
      for (let i = 0; i < 256; i++) {
        const s = grp.start + (i % Math.max(1, grp.end - grp.start));
        const wVal = cpuInlineFallback.synF32[s * 4 + 2];
        const eVal = cpuInlineFallback.eTrace[s];
        sumW += wVal;
        sumAbsE += Math.abs(eVal);
        vals[i] = showTrace ? eVal : wVal;
      }
    }

    for (let r = 0; r < side; r++) {
      for (let c = 0; c < side; c++) {
        const v = vals[r * side + c];
        let lum = 18;
        if (!showTrace) {
          lum = Math.round(14 + Math.max(0, Math.min(1, v)) * 238);
        } else {
          // Signed eligibility trace centered at mid-gray 95, bright white for +LTP tag, dark for -LTD tag
          const norm = Math.max(-1, Math.min(1, v * 2.5));
          lum = Math.round(96 + norm * 155);
        }
        ctx.fillStyle = `rgb(${lum},${lum},${Math.min(255, lum + 3)})`;
        ctx.fillRect(mx + c * cell, my + r * cell, Math.ceil(cell - 0.8), Math.ceil(cell - 0.8));
      }
    }
    ctx.strokeStyle = '#ffffff';
    ctx.strokeRect(mx - 0.5, my - 0.5, matSize + 1, matSize + 1);
    ctx.fillStyle = INK.mid;
    ctx.fillText(
      showTrace
        ? `ELIGIBILITY TRACE FIELD eTrace [${state.selectedSynapseGroup.toUpperCase()}]`
        : `SYNAPTIC WEIGHT MATRIX w∈[0.001,1.0] [${state.selectedSynapseGroup.toUpperCase()}]`,
      mx,
      my - 6
    );

    // Right side: Live 16-bin distribution histogram on calibrated graticule
    const hx = mx + matSize + 36;
    const hw = Math.max(90, w - hx - 18);
    const hBox = { x: hx, y: my, w: hw, h: matSize };
    drawGraticule10x8(
      ctx,
      hBox,
      showTrace ? [[0, '-0.5'], [0.5, '0'], [1, '+0.5']] : [[0, '0.0'], [0.5, '0.5'], [1, '1.0']],
      null,
      showTrace ? 'eTrace HISTOGRAM' : 'WEIGHT HISTOGRAM',
      '256 SAMPLED'
    );

    const bins = new Uint32Array(16);
    let maxBin = 1;
    for (let i = 0; i < 256; i++) {
      const norm = showTrace ? (vals[i] + 0.5) : vals[i];
      const b = Math.max(0, Math.min(15, Math.floor(norm * 16)));
      bins[b]++;
      if (bins[b] > maxBin) maxBin = bins[b];
    }
    const barW = hw / 16;
    ctx.fillStyle = '#e5e5ec';
    for (let b = 0; b < 16; b++) {
      const bh = (bins[b] / maxBin) * (matSize - 8);
      ctx.fillRect(hx + b * barW + 1.5, my + matSize - bh, Math.max(2, barW - 3), bh);
    }

    primaryReadout.textContent =
      `GROUP ${state.selectedSynapseGroup.toUpperCase()}\n` +
      `mean w = ${(sumW / 256).toFixed(4)} · mean |eTrace| = ${(sumAbsE / 256).toFixed(4)}\n` +
      `d_reward × eTrace = ${((sumAbsE / 256) * state.dopamine).toFixed(5)}`;
    topStagePill.innerHTML = showTrace
      ? `Eligibility × Dopamine · R = <b>${state.dopamine >= 0 ? '+' : ''}${state.dopamine.toFixed(3)}</b>`
      : `Packed 16-byte weights · clamped <b>[${state.cfg.wMin}, ${state.cfg.wMax}]</b>`;
  }
}

// ---- Rendering: 10x8 Division Phosphor Spike-Raster & Dopamine Scope ----
function renderScopeStage() {
  const { ctx, w, h } = fitCanvas(scopeCanvas);
  const box = { x: 46, y: 18, w: Math.max(60, w - 62), h: Math.max(48, h - 38) };

  if (state.activeScope === 'raster') {
    drawGraticule10x8(
      ctx,
      box,
      [[0, '-220ms'], [0.5, '-110ms'], [1, 'NOW']],
      [[0.12, 'IN'], [0.38, 'OUT'], [0.68, 'EXC'], [0.92, 'INH']],
      'PHOSPHOR SPIKE RASTER (64 CHANNELS)',
      'DOPAMINE OVERLAY (DASHED)'
    );

    const tMin = state.tick - 220;
    for (let i = 0; i < rasterEvents.length; i++) {
      const ev = rasterEvents[i];
      const fx = (ev.tick - tMin) / 220;
      if (fx < 0 || fx > 1) continue;
      const px = box.x + fx * box.w;
      const py = box.y + box.h - ((ev.row + 0.5) / 64) * box.h;
      const isSel = ev.pop === state.selectedPopulation;
      ctx.fillStyle = isSel ? '#ffffff' : 'rgba(205,205,216,0.68)';
      ctx.fillRect(px, py - 1, isSel ? 2.2 : 1.5, isSel ? 2.6 : 1.8);
    }

    // Superimpose decaying phasic dopamine trace across center axis
    drawPhosphorTrace(ctx, box, histDopamine, -1.6, 1.6, {
      color: 'rgba(255,255,255,0.82)',
      width: 1.4,
      dash: [5, 3],
    });

    scopeReadout.textContent =
      `SELECTED [${state.selectedPopulation.toUpperCase()}]\n` +
      `SPIKE EVENTS ${rasterEvents.length} · R = ${state.dopamine >= 0 ? '+' : ''}${state.dopamine.toFixed(3)}`;
  } else if (state.activeScope === 'dopamine') {
    drawGraticule10x8(
      ctx,
      box,
      [[0, '-220'], [0.5, '-110'], [1, '0 ticks']],
      [[0, '-1.5'], [0.5, '0.0'], [1, '+1.5']],
      'PHASIC DOPAMINE R(t) [SOLID] & THREE-FACTOR |Δw_rew| [DASHED]',
      'Δw = η · R_norm · eTrace'
    );

    drawPhosphorTrace(ctx, box, histDopamine, -1.5, 1.5, { color: '#ffffff', width: 1.9, glow: true });
    // Auto-scale dwRew trace
    let maxDw = 0.01;
    for (let i = 0; i < histDwRew.length; i++) if (histDwRew[i] > maxDw) maxDw = histDwRew[i];
    drawPhosphorTrace(ctx, box, histDwRew, 0, maxDw * 1.15, { color: '#b4b4c0', width: 1.4, dash: [4, 3] });

    scopeReadout.textContent =
      `DOPAMINE R = ${state.dopamine >= 0 ? '+' : ''}${state.dopamine.toFixed(3)} (R_norm ${state.rNorm.toFixed(2)})\n` +
      `Σ|Δw_rew| = ${state.dwRew.toFixed(4)} · Σ|Δw_stdp| = ${state.dwTeach.toFixed(4)}`;
  } else {
    drawGraticule10x8(
      ctx,
      box,
      [[0, '-220'], [0.5, '-110'], [1, '0 ticks']],
      [[0, '0.0'], [0.5, '0.25'], [1, '0.50']],
      'EMA TASK LOSS [SOLID] & MEAN OUTPUT FIRING RATE [DASHED]',
      `TEACHER ${state.cfg.teacherRate.toFixed(2)}`
    );

    drawPhosphorTrace(ctx, box, histLoss, 0, 0.5, { color: '#ffffff', width: 1.8, glow: true });
    drawPhosphorTrace(ctx, box, histOutRate, 0, Math.max(25, state.cfg.targetHz * 2.2), {
      color: '#a8a8b4',
      width: 1.4,
      dash: [6, 3],
    });

    scopeReadout.textContent =
      `EMA LOSS = ${state.emaLoss.toFixed(4)} (BEST ${state.bestEmaLoss.toFixed(4)})\n` +
      `OUT MEAN = ${histOutRate[histOutRate.length - 1].toFixed(1)} Hz · TARGET ${state.cfg.targetHz.toFixed(0)} Hz`;
  }

  scopePill.innerHTML = `10×8 GRATICULE · R = <b>${state.dopamine >= 0 ? '+' : ''}${state.dopamine.toFixed(3)}</b>`;
}

// ---- ARIA Telemetry Readouts for Populations & Projection Groups ----
function updateTelemetryDom() {
  if (!graphMeta) return;
  lastTelemetryDomTs = performance.now();

  for (const pop of graphMeta.populations) {
    let sum = 0;
    let sum2 = 0;
    const n = Math.max(1, pop.end - pop.start);
    for (let i = pop.start; i < pop.end; i++) {
      const r = liveRateHz[i] || 0;
      sum += r;
      sum2 += r * r;
    }
    const mean = sum / n;
    const variance = Math.max(0, sum2 / n - mean * mean);
    const cv = mean > 0.2 ? Math.sqrt(variance) / mean : 0.0;
    const el = document.querySelector(`#popMeta-${pop.id}`);
    if (el) el.textContent = `${mean.toFixed(1)} Hz · CV ${cv.toFixed(2)}`;
  }

  if (liveInspector) {
    const ids = ['in-out', 'in-hid', 'exc-hid', 'inh-hid', 'hid-out'];
    const sLen = liveInspector.sliceLen;
    for (let g = 0; g < 5; g++) {
      let sw = 0;
      let se = 0;
      for (let i = 0; i < sLen; i++) {
        const k = g * sLen + i;
        sw += liveInspector.synF32[k * 4 + 2] || 0;
        se += Math.abs(liveInspector.traces[k] || 0);
      }
      const el = document.querySelector(`#synMeta-${ids[g]}`);
      if (el) el.textContent = `w ${(sw / sLen).toFixed(2)} · |e| ${(se / sLen).toFixed(3)}`;
    }
  }

  cooldownBadge.textContent = state.inCooldown ? `GUARD 25% (${state.cooldownTicks})` : 'GAIN 100%';
  ledgerEl.innerHTML =
    `<b>${graphMeta.nSynapses.toLocaleString()}</b> syn · ` +
    `<b>${Math.round(state.fps)}</b> FPS · ` +
    `R = <b>${state.dopamine >= 0 ? '+' : ''}${state.dopamine.toFixed(2)}</b> · ` +
    `EMA = <b>${state.emaLoss.toFixed(3)}</b>`;
}

// ----Checkpoint Save/Load (`model.bnn`) ----
function triggerDownloadBnn(arrayBuffer) {
  const blob = new Blob([arrayBuffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'model.bnn';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  announce(`Saved binary flat-buffer checkpoint model.bnn (${(arrayBuffer.byteLength / 1024).toFixed(1)} KB).`);
}

// ---- Event Listeners ----
taskSelect.addEventListener('change', () => {
  state.taskName = taskSelect.value;
  rateFilter.reset();
  updateTaskToolbar();
});

encoderSelect.addEventListener('change', () => {
  state.encoderMode = encoderSelect.value;
  announce(`Afferent spike encoder set to ${state.encoderMode}.`);
});

membraneSelect.addEventListener('change', () => {
  state.membraneMode = membraneSelect.value;
  state.cfg.membraneMode = state.membraneMode;
  if (gpuEngine) gpuEngine.cfg.membraneMode = state.membraneMode;
  if (cpuWorker) cpuWorker.postMessage({ type: 'config', patch: { membraneMode: state.membraneMode } });
  if (cpuInlineFallback) cpuInlineFallback.cfg.membraneMode = state.membraneMode;
  announce(`Membrane dynamics switched to ${state.membraneMode.toUpperCase()} (sel/spiking.sel).`);
});

runToggleBtn.addEventListener('click', () => {
  state.running = !state.running;
  runToggleBtn.setAttribute('aria-pressed', String(state.running));
  runToggleBtn.textContent = state.running ? 'RUNNING' : 'PAUSED';
  runToggleBtn.classList.toggle('primary', state.running);
});

rewardBtn.addEventListener('click', () => {
  pendingExternalReward += 1.0;
  injectPhasicDopamine(1.0, '+REWARD');
});

punishBtn.addEventListener('click', () => {
  pendingExternalReward -= 0.85;
  injectPhasicDopamine(-0.85, '−PUNISH');
});

bannerDismissBtn.addEventListener('click', () => {
  adapterBanner.style.display = 'none';
});

// Tablists (Views & Scope Channels) with Left/Right Arrow keyboard support
function wireTabStrip(selector, stateKey) {
  const buttons = [...document.querySelectorAll(selector)];
  buttons.forEach((btn, idx) => {
    btn.addEventListener('click', () => {
      state[stateKey] = btn.dataset.view || btn.dataset.scope;
      buttons.forEach((b) => b.setAttribute('aria-selected', String(b === btn)));
    });
    btn.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const next = buttons[(idx + (e.key === 'ArrowRight' ? 1 : buttons.length - 1)) % buttons.length];
        next.focus();
        next.click();
      }
    });
  });
}
wireTabStrip('[data-view]', 'activeView');
wireTabStrip('[data-scope]', 'activeScope');

// ARIA `[data-population]` & `[data-synapse-group]` buttons
for (const btn of document.querySelectorAll('[data-population]')) {
  btn.addEventListener('click', () => {
    state.selectedPopulation = btn.dataset.population;
    for (const b of document.querySelectorAll('[data-population]')) {
      b.setAttribute('aria-pressed', String(b === btn));
    }
    announce(`Focused neuron population ${state.selectedPopulation}.`);
  });
}

for (const btn of document.querySelectorAll('[data-synapse-group]')) {
  btn.addEventListener('click', () => {
    state.selectedSynapseGroup = btn.dataset.synapseGroup;
    for (const b of document.querySelectorAll('[data-synapse-group]')) {
      b.setAttribute('aria-pressed', String(b === btn));
    }
    announce(`Focused synapse projection group ${state.selectedSynapseGroup}.`);
  });
}

// Plasticity Sliders
function wireSlider(el, valEl, key, fmt) {
  el.addEventListener('input', () => {
    const v = Number(el.value);
    state.cfg[key] = v;
    valEl.textContent = fmt(v);
    if (gpuEngine) gpuEngine.cfg[key] = v;
    if (cpuWorker) cpuWorker.postMessage({ type: 'config', patch: { [key]: v } });
    if (cpuInlineFallback) cpuInlineFallback.cfg[key] = v;
  });
}
wireSlider(slTeacher, document.querySelector('#valTeacher'), 'teacherRate', (v) => v.toFixed(2));
wireSlider(slEtaRew, document.querySelector('#valEtaRew'), 'etaRewardOut', (v) => v.toFixed(2));
wireSlider(slTauE, document.querySelector('#valTauE'), 'kTauE', (v) => v.toFixed(3));
wireSlider(slTargetHz, document.querySelector('#valTargetHz'), 'targetHz', (v) => `${Math.round(v)} Hz`);
wireSlider(slExplore, document.querySelector('#valExplore'), 'exploreScale', (v) => v.toFixed(2));

// 2D Sensory Drawing Pad Pointer Events
let drawingPadActive = false;
function handlePadPointer(e) {
  if (state.taskName !== 'pad') return;
  const rect = taskCanvas.getBoundingClientRect();
  const padSize = Math.min(rect.width * 0.62, rect.height - 16);
  const ox = 10;
  const oy = (rect.height - padSize) * 0.5;
  const nx = (e.clientX - rect.left - ox) / Math.max(1, padSize);
  const ny = (e.clientY - rect.top - oy) / Math.max(1, padSize);
  if (nx >= -0.05 && nx <= 1.05 && ny >= -0.05 && ny <= 1.05) {
    tasks.pad.paintNormalized(
      Math.max(0, Math.min(1, nx)),
      Math.max(0, Math.min(1, ny)),
      0.085,
      e.shiftKey || e.buttons === 2
    );
  }
}
taskCanvas.addEventListener('pointerdown', (e) => {
  if (state.taskName !== 'pad') return;
  drawingPadActive = true;
  taskCanvas.setPointerCapture(e.pointerId);
  handlePadPointer(e);
});
taskCanvas.addEventListener('pointermove', (e) => {
  if (drawingPadActive) handlePadPointer(e);
});
taskCanvas.addEventListener('pointerup', () => {
  drawingPadActive = false;
});
taskCanvas.addEventListener('contextmenu', (e) => {
  if (state.taskName === 'pad') e.preventDefault();
});

for (const btn of padControls.querySelectorAll('[data-glyph]')) {
  btn.addEventListener('click', () => {
    tasks.pad.loadPresetGlyph(Number(btn.dataset.glyph));
  });
}
padSampleMnistBtn.addEventListener('click', () => {
  tasks.pad.loadFromMicroMnist(state.mnistSampleCursor++);
});
padClearBtn.addEventListener('click', () => {
  tasks.pad.clear();
});

// Cortical Sheet Hover Probe
primaryCanvas.addEventListener('pointermove', (e) => {
  if (state.activeView !== 'sheet') {
    state.hoveredSheetCell = null;
    return;
  }
  const rect = primaryCanvas.getBoundingClientRect();
  const sheetSize = Math.min(rect.width * 0.56, rect.height - 28);
  const sx = (rect.width - sheetSize) * 0.5;
  const sy = (rect.height - sheetSize) * 0.5 + 4;
  const gx = Math.floor(((e.clientX - rect.left - sx) / sheetSize) * 64);
  const gy = Math.floor(((e.clientY - rect.top - sy) / sheetSize) * 64);
  if (gx >= 0 && gx < 64 && gy >= 0 && gy < 64) {
    state.hoveredSheetCell = [gx, gy];
  } else {
    state.hoveredSheetCell = null;
  }
});
primaryCanvas.addEventListener('pointerleave', () => {
  state.hoveredSheetCell = null;
});

// Settings Modal & Checkpoints
settingsBtn.addEventListener('click', () => {
  settingsModal.classList.add('open');
});
closeSettingsBtn.addEventListener('click', () => {
  settingsModal.classList.remove('open');
});
settingsModal.addEventListener('click', (e) => {
  if (e.target === settingsModal) settingsModal.classList.remove('open');
});

backendModeSelect.addEventListener('change', async () => {
  state.backendPreference = backendModeSelect.value;
  await initSpikingBackend();
});
synCountSelect.addEventListener('change', async () => {
  state.webgpuSynapses = Number(synCountSelect.value);
  state.explicitSynCount = true;
  if (state.activeBackend === 'webgpu') {
    await initSpikingBackend();
  }
});
resetNetBtn.addEventListener('click', async () => {
  rateFilter.reset();
  await initSpikingBackend();
  settingsModal.classList.remove('open');
});

exportBnnBtn.addEventListener('click', async () => {
  if (gpuEngine) {
    const synBuf = await gpuEngine.readFullSynapseBuffer();
    triggerDownloadBnn(serializeModelBnn(gpuEngine.graph.nSynapses, gpuEngine.graph.nNeuron, synBuf));
  } else if (cpuWorker) {
    cpuWorker.postMessage({ type: 'export_bnn' });
  } else if (cpuInlineFallback) {
    triggerDownloadBnn(serializeModelBnn(cpuInlineFallback.graph.nSynapses, cpuInlineFallback.graph.nNeuron, cpuInlineFallback.synBuffer));
  }
});

importBnnBtn.addEventListener('click', () => importBnnInput.click());
importBnnInput.addEventListener('change', async () => {
  const file = importBnnInput.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  if (gpuEngine) {
    const parsed = deserializeModelBnn(buf);
    if (parsed.nSyn === gpuEngine.graph.nSynapses && parsed.nNeuron === gpuEngine.graph.nNeuron) {
      gpuEngine.device.queue.writeBuffer(gpuEngine.bSyn, 0, parsed.synBuffer);
      announce('Loaded model.bnn checkpoint into WebGPU storage buffer.');
    } else {
      announce(`Checkpoint size (${parsed.nSyn} syn) differs from active WebGPU graph (${gpuEngine.graph.nSynapses}).`);
    }
  } else if (cpuWorker) {
    cpuWorker.postMessage({ type: 'import_bnn', buffer: buf }, [buf]);
  }
});

// Shareable Hash Link
shareBtn.addEventListener('click', async () => {
  const hash = encodeHashState();
  history.replaceState(null, '', hash);
  const fullUrl = location.href;
  try {
    await navigator.clipboard?.writeText(fullUrl);
    announce('Copied shareable cortical arena URL to clipboard.');
  } catch {
    announce(`Updated URL hash: ${hash}`);
  }
});

// Global Keyboard Shortcuts (R = +REWARD, P = -PUNISH, Space = Run/Pause)
window.addEventListener('keydown', (e) => {
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (e.key === 'r' || e.key === 'R') {
    e.preventDefault();
    rewardBtn.click();
  } else if (e.key === 'p' || e.key === 'P') {
    e.preventDefault();
    punishBtn.click();
  } else if (e.key === ' ' && tag !== 'BUTTON') {
    e.preventDefault();
    runToggleBtn.click();
  } else if (e.key === 'Escape' && settingsModal.classList.contains('open')) {
    settingsModal.classList.remove('open');
  }
});

window.addEventListener('hashchange', () => {
  loadHashState();
  syncDomControlsFromState();
});

// Expose clean programmatic hook for headless verification tests
globalThis.__ABNN__ = {
  state,
  tasks,
  histDopamine,
  histDwRew,
  histLoss,
  rasterEvents,
  getGraphMeta: () => (backendReady ? graphMeta : null),
  injectPhasicDopamine,
  advanceSimulationStep,
};

// ---- Main 60 FPS Render & Simulation Loop ----
let lastFrameTs = performance.now();
let domFrameCounter = 0;
let stepBatchBusy = false;

async function stepSimulationBatch() {
  if (stepBatchBusy || !state.running || !backendReady || !graphMeta) return;
  stepBatchBusy = true;
  try {
    if (state.activeBackend === 'webgpu') {
      // Run 2 sub-steps per frame when caught up, or pipeline up to 4 bounded steps while a slow/software readback is in flight
      if (gpuEngine && !gpuEngine.isReadbackInFlight()) {
        await advanceSimulationStep(false, false);
        await advanceSimulationStep(false, true);
      } else if (gpuEngine && gpuEngine.canPipelineStep()) {
        await advanceSimulationStep(false, false);
      }
    } else {
      await advanceSimulationStep();
    }
  } finally {
    stepBatchBusy = false;
  }
}

async function mainLoop(nowTs) {
  const dtFrame = Math.max(1, nowTs - lastFrameTs);
  lastFrameTs = nowTs;
  state.fps = 0.92 * state.fps + 0.08 * Math.min(120, 1000 / dtFrame);

  await stepSimulationBatch();

  renderTaskArena();
  renderPrimaryStage();
  renderScopeStage();
  if ((domFrameCounter++ & 3) === 0) updateTelemetryDom();

  requestAnimationFrame(mainLoop);
}

// Boot
loadHashState();
syncDomControlsFromState();
initSpikingBackend().then(() => {
  requestAnimationFrame(mainLoop);
});
