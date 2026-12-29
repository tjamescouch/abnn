// Web Worker CPU flat-buffer fallback stepper (`65,536` packed synapses by default, zero UI blocking).
// Runs the exact `.sel`-compiled membrane, STDP eligibility, and three-factor dopamine laws off the main thread.

import { CpuSpikingEngine, serializeModelBnn, deserializeModelBnn } from './engine.mjs';

let engine = null;

function snapshotInspector() {
  if (!engine) return null;
  const { groups } = engine.graph;
  const sliceLen = 256;
  const synF32 = new Float32Array(5 * sliceLen * 4);
  const traces = new Float32Array(5 * sliceLen);
  for (let g = 0; g < 5; g++) {
    const grp = groups[g];
    const count = Math.min(sliceLen, Math.max(0, grp.end - grp.start));
    for (let i = 0; i < count; i++) {
      const s = grp.start + i;
      const dstOff = (g * sliceLen + i) * 4;
      synF32[dstOff] = engine.synF32[s * 4];
      synF32[dstOff + 1] = engine.synF32[s * 4 + 1];
      synF32[dstOff + 2] = engine.synF32[s * 4 + 2];
      synF32[dstOff + 3] = engine.synF32[s * 4 + 3];
      traces[g * sliceLen + i] = engine.eTrace[s];
    }
  }
  return { sliceLen, synF32, traces };
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    engine = new CpuSpikingEngine(msg.cfg, msg.seed ?? 1337);
    self.postMessage({
      type: 'ready',
      graphMeta: {
        nNeuron: engine.graph.nNeuron,
        nInput: engine.graph.nInput,
        nOutput: engine.graph.nOutput,
        nHidden: engine.graph.nHidden,
        nHidExc: engine.graph.nHidExc,
        nHidInh: engine.graph.nHidInh,
        nSynapses: engine.graph.nSynapses,
        sideHid: engine.graph.sideHid,
        groups: engine.graph.groups,
        populations: engine.graph.populations,
      },
      inspectorSlices: snapshotInspector(),
    });
    return;
  }

  if (!engine) return;

  if (msg.type === 'config') {
    Object.assign(engine.cfg, msg.patch || {});
    return;
  }

  if (msg.type === 'dopamine') {
    engine.injectDopamine(msg.pulse || 0);
    return;
  }

  if (msg.type === 'gain_bias') {
    if (msg.gain) engine.gain.set(msg.gain);
    if (msg.bias) engine.bias.set(msg.bias);
    return;
  }

  if (msg.type === 'export_bnn') {
    const buf = serializeModelBnn(engine.graph.nSynapses, engine.graph.nNeuron, engine.synBuffer);
    self.postMessage({ type: 'exported_bnn', buffer: buf }, [buf]);
    return;
  }

  if (msg.type === 'import_bnn') {
    const { nSyn, nNeuron, synBuffer } = deserializeModelBnn(msg.buffer);
    if (nSyn === engine.graph.nSynapses && nNeuron === engine.graph.nNeuron) {
      new Uint8Array(engine.synBuffer).set(new Uint8Array(synBuffer));
      self.postMessage({ type: 'imported_bnn', ok: true });
    } else {
      self.postMessage({ type: 'imported_bnn', ok: false, reason: `Checkpoint shape (${nSyn} syn, ${nNeuron} nrn) != active engine (${engine.graph.nSynapses}, ${engine.graph.nNeuron})` });
    }
    return;
  }

  if (msg.type === 'step') {
    const stats = engine.step(msg.afferentSpikes, msg.expectedOut, msg.externalReward || 0);
    const vCopy = new Float32Array(engine.v);
    const vThCopy = new Float32Array(engine.vTh);
    const rateCopy = new Float32Array(engine.rateHz);
    const spkCopy = new Uint8Array(engine.spikes);
    const includeSlices = (engine.passCount % 4) === 0;
    const slices = includeSlices ? snapshotInspector() : null;
    const transfers = [vCopy.buffer, vThCopy.buffer, rateCopy.buffer, spkCopy.buffer];
    if (slices) transfers.push(slices.synF32.buffer, slices.traces.buffer);
    self.postMessage(
      {
        type: 'frame',
        reqId: msg.reqId,
        stats,
        rBar: engine.rBar,
        rVar: engine.rVar,
        v: vCopy,
        vTh: vThCopy,
        rateHz: rateCopy,
        spikes: spkCopy,
        inspectorSlices: slices,
      },
      transfers
    );
  }
};
