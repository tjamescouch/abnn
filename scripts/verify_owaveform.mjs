// Dual-Oracle owaveform verifier (invoked via owaveform's tsx runner):
//   1. Parses Icarus Verilog's .vcd dump via @owaveform/vcd (parseVcd) and returns
//      signal inventory, transition counts, done-pulse count, and final values.
//   2. Simulates the exact same RTL + testbench in @owaveform/grammar + @owaveform/kernel
//      (simulate(elaborate(parse(src)))) and returns its $display transcript lines.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [owaveRoot, vcdPath, simVerilogPath] = process.argv.slice(2);
if (!owaveRoot || !vcdPath || !simVerilogPath) {
  throw new Error('Usage: tsx verify_owaveform.mjs <owaveformRoot> <vcdPath> <simVerilogPath>');
}

const grammarMod = await import(pathToFileURL(path.join(owaveRoot, 'packages/grammar/src/index.ts')).href);
const kernelMod = await import(pathToFileURL(path.join(owaveRoot, 'packages/kernel/src/index.ts')).href);
const vcdMod = await import(pathToFileURL(path.join(owaveRoot, 'packages/vcd/src/index.ts')).href);

// 1. Inspect Icarus Verilog VCD waveform with @owaveform/vcd
const vcdText = fs.readFileSync(vcdPath, 'utf8');
const doc = vcdMod.parseVcd(vcdText);

function lastValue(sigPath) {
  const ch = doc.changes.get(sigPath);
  if (!ch || ch.length === 0) return null;
  const last = ch[ch.length - 1];
  return {
    time: last[0],
    value: last[1],
    xmask: last[2] ?? 0,
    wideVal: last[3] !== undefined ? String(last[3]) : null,
    transitions: ch.length,
  };
}

const doneChanges = doc.changes.get('tb_vcd.dut.done') || [];
let doneRisingPulses = 0;
let prevDone = 0;
for (const [, val, xm] of doneChanges) {
  const cur = (xm ?? 0) === 0 ? val : 0;
  if (prevDone === 0 && cur === 1) doneRisingPulses++;
  prevDone = cur;
}

const watchedSignals = [
  'tb_vcd.dut.clk',
  'tb_vcd.dut.busy',
  'tb_vcd.dut.done',
  'tb_vcd.dut.spike_mask',
  'tb_vcd.dut.out_count0',
  'tb_vcd.dut.out_count1',
  'tb_vcd.dut.alert_anomaly',
  'tb_vcd.dut.L0_credit_q14',
  'tb_vcd.dut.L1_credit_q14',
  'tb_vcd.dut.dbg_v_q14',
  'tb_vcd.dut.dbg_psi_q14',
  'tb_vcd.dut.dbg_eps_q14',
  'tb_vcd.dut.dbg_act_q14',
  'tb_vcd.dut.dbg_apical_q14',
  'tb_vcd.dut.cfg_rdata',
];

const signalSummary = {};
for (const s of watchedSignals) {
  signalSummary[s] = lastValue(s);
}

// 2. Simulate the exact same RTL + testbench in @owaveform/kernel
const verilogSrc = fs.readFileSync(simVerilogPath, 'utf8');
const sim = kernelMod.simulate(kernelMod.elaborate(grammarMod.parse(verilogSrc)), {
  maxTime: 50_000_000,
});

const out = {
  vcd: {
    varCount: doc.vars.length,
    endTime: doc.endTime,
    warnings: doc.warnings,
    doneRisingPulses,
    signals: signalSummary,
  },
  kernel: {
    finished: sim.finished,
    endTime: sim.endTime,
    warnings: sim.warnings,
    output: sim.output,
  },
};

process.stdout.write(JSON.stringify(out));
