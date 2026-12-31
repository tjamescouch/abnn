#!/usr/bin/env node
// Lower sel/spiking.sel through sel2metal's C++20 SSA symbolic autodiff IR (`sel2metal ir` + `sel2metal emit --target wgsl`).
// Zero Python runtime dependencies: runs directly under Node.js.
//
// Usage:
//   SEL2METAL=/Users/jamescouch/dev/sel2metal/build/sel2metal node scripts/lower_sel.mjs
//
// Emits:
//   viewer/spiking.sel.mjs  — standalone ES module with CSE-optimized float64/float32 membrane & plasticity laws + symbolic derivatives
//   viewer/spiking.wgsl.mjs — standalone WebGPU WGSL f32 kernel library lowered from sel/spiking.sel

import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync } from 'node:zlib';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function findSel2Metal() {
  const candidates = [
    process.env.SEL2METAL,
    '/Users/jamescouch/dev/sel2metal/build/sel2metal',
    resolve(ROOT, '../sel2metal/build/sel2metal'),
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  throw new Error('Set SEL2METAL=/path/to/sel2metal');
}

// Minimal NPY v1.0 + ZIP (.npz) writer for 1D float64 arrays so `sel2metal ir --data` runs with zero Python!
function makeNpyFloat64(arr) {
  const descr = `{'descr': '<f8', 'fortran_order': False, 'shape': (${arr.length},), }`;
  const padLen = 64 - ((10 + descr.length + 1) % 64);
  const headerStr = descr + ' '.repeat(padLen) + '\n';
  const headerBuf = Buffer.from(headerStr, 'ascii');
  const out = Buffer.alloc(10 + headerBuf.length + arr.length * 8);
  out[0] = 0x93;
  out.write('NUMPY', 1, 'ascii');
  out[6] = 1;
  out[7] = 0;
  out.writeUInt16LE(headerBuf.length, 8);
  headerBuf.copy(out, 10);
  for (let i = 0; i < arr.length; i++) {
    out.writeDoubleLE(arr[i], 10 + headerBuf.length + i * 8);
  }
  return out;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeSingleNpz(filePath, varName, values) {
  const nameBuf = Buffer.from(`${varName}.npy`, 'ascii');
  const data = makeNpyFloat64(values);
  const crc = crc32(data);
  const comp = deflateRawSync(data);
  const local = Buffer.alloc(30 + nameBuf.length);
  local.writeUInt32LE(0x04034b50, 0);
  local.writeUInt16LE(20, 4);
  local.writeUInt16LE(0, 6);
  local.writeUInt16LE(8, 8); // deflate
  local.writeUInt32LE(0, 10);
  local.writeUInt32LE(crc, 14);
  local.writeUInt32LE(comp.length, 18);
  local.writeUInt32LE(data.length, 22);
  local.writeUInt16LE(nameBuf.length, 26);
  local.writeUInt16LE(0, 28);
  nameBuf.copy(local, 30);

  const central = Buffer.alloc(46 + nameBuf.length);
  central.writeUInt32LE(0x02014b50, 0);
  central.writeUInt16LE(20, 4);
  central.writeUInt16LE(20, 6);
  central.writeUInt16LE(0, 8);
  central.writeUInt16LE(8, 10);
  central.writeUInt32LE(0, 12);
  central.writeUInt32LE(crc, 16);
  central.writeUInt32LE(comp.length, 20);
  central.writeUInt32LE(data.length, 24);
  central.writeUInt16LE(nameBuf.length, 28);
  central.writeUInt16LE(0, 30);
  central.writeUInt16LE(0, 32);
  central.writeUInt16LE(0, 34);
  central.writeUInt16LE(0, 36);
  central.writeUInt32LE(0, 38);
  central.writeUInt32LE(0, 42);
  nameBuf.copy(central, 46);

  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(1, 8);
  eocd.writeUInt16LE(1, 10);
  eocd.writeUInt32LE(central.length, 12);
  eocd.writeUInt32LE(local.length + comp.length, 16);
  eocd.writeUInt16LE(0, 20);

  writeFileSync(filePath, Buffer.concat([local, comp, central, eocd]));
}

// Kernel bundles lowered from sel/spiking.sel:
// [bundleName, paramList, [[lawName, lawParams, derivVars], ...]]
const BUNDLES = [
  [
    'lif_step',
    ['v', 'i_ext', 'refrac_rem', 'v_th', 'dt', 'v_rest', 'v_reset', 'r_m', 'tau_m', 'tau_ref'],
    [
      ['lif_step_v', ['v', 'i_ext', 'refrac_rem', 'v_th', 'dt', 'v_rest', 'v_reset', 'r_m', 'tau_m'], ['']],
      ['lif_step_spike', ['v', 'i_ext', 'refrac_rem', 'v_th', 'dt', 'v_rest', 'r_m', 'tau_m'], ['']],
      ['lif_step_refrac', ['v', 'i_ext', 'refrac_rem', 'v_th', 'dt', 'v_rest', 'r_m', 'tau_m', 'tau_ref'], ['']],
      ['lif_v_sub', ['v', 'i_ext', 'dt', 'v_rest', 'r_m', 'tau_m'], ['', 'i_ext']],
    ],
  ],
  [
    'lif_latency',
    ['v0', 'i_ext', 'v_rest', 'v_th', 'r_m', 'tau_m'],
    [
      ['lif_spike_latency', ['v0', 'i_ext', 'v_rest', 'v_th', 'r_m', 'tau_m'], ['', 'i_ext']],
    ],
  ],
  [
    'izh_step',
    ['v', 'u', 'i_ext', 'v_peak', 'dt', 'a', 'b', 'c', 'd'],
    [
      ['izh_step_v', ['v', 'u', 'i_ext', 'v_peak', 'dt', 'a', 'b', 'c'], ['']],
      ['izh_step_u', ['v', 'u', 'i_ext', 'v_peak', 'dt', 'a', 'b', 'd'], ['']],
      ['izh_step_spike', ['v', 'u', 'i_ext', 'v_peak', 'dt', 'a', 'b'], ['']],
      ['izh_sub_v', ['v', 'u', 'i_ext', 'dt', 'a', 'b'], ['']],
      ['izh_sub_u', ['v', 'u', 'i_ext', 'dt', 'a', 'b'], ['']],
    ],
  ],
  [
    'homeo_step',
    ['v_th', 'r_hat', 'spike', 'dt', 'tau_rate', 'target_hz', 'eta_th', 'th_jump', 'v_th_min', 'v_th_max'],
    [
      ['homeo_rate_step', ['r_hat', 'spike', 'dt', 'tau_rate'], ['']],
      ['homeo_th_step', ['v_th', 'r_hat', 'spike', 'dt', 'target_hz', 'eta_th', 'th_jump', 'v_th_min', 'v_th_max'], ['']],
    ],
  ],
  [
    'stdp_pair',
    ['delta_t', 'w', 'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis', 'w_min', 'w_max'],
    [
      ['stdp_pair_dw', ['delta_t', 'w', 'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis', 'w_min', 'w_max'], ['', 'delta_t', 'w']],
    ],
  ],
  [
    'etrace_update',
    ['trace', 'k_tau_e', 'delta_t', 'w', 'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis', 'w_min', 'w_max', 'co_spike', 'trace_max'],
    [
      ['etrace_step', ['trace', 'k_tau_e', 'delta_t', 'w', 'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis', 'w_min', 'w_max', 'co_spike', 'trace_max'], ['']],
      ['etrace_decay', ['trace', 'k_tau_e'], ['']],
    ],
  ],
  [
    'reward_stats_step',
    ['reward', 'r_bar', 'r_var', 'alpha_rbar', 'alpha_rvar'],
    [
      ['reward_norm', ['reward', 'r_bar', 'r_var'], ['']],
      ['reward_bar_step', ['reward', 'r_bar', 'alpha_rbar'], ['']],
      ['reward_var_step', ['reward', 'r_bar', 'r_var', 'alpha_rvar'], ['']],
    ],
  ],
  [
    'three_factor_step',
    [
      'w', 'trace', 'delta_t', 'reward', 'r_bar', 'r_var',
      'pre_rate', 'post_rate', 'target_rate',
      'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis',
      'eta_rew', 'eta_home', 'eta_l2', 'is_out',
      'w_min', 'w_max',
    ],
    [
      [
        'synapse_three_factor_w',
        [
          'w', 'trace', 'delta_t', 'reward', 'r_bar', 'r_var',
          'pre_rate', 'post_rate', 'target_rate',
          'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis',
          'eta_rew', 'eta_home', 'eta_l2', 'is_out',
          'w_min', 'w_max',
        ],
        [''],
      ],
      [
        'synapse_three_factor_dw',
        [
          'w', 'trace', 'delta_t', 'reward', 'r_bar', 'r_var',
          'pre_rate', 'post_rate', 'target_rate',
          'a_ltp', 'a_ltd', 'tau_pre', 'tau_vis',
          'eta_rew', 'eta_home', 'eta_l2', 'is_out',
          'w_min', 'w_max',
        ],
        ['', 'reward', 'trace'],
      ],
    ],
  ],
  [
    'readout_filter_step',
    ['r_prev', 'raw', 'dt_sec', 'tau_sec', 'mu', 'sigma2', 'expected_max', 'gain', 'bias', 'expected', 'lr_gain', 'lr_bias'],
    [
      ['rate_iir_step', ['r_prev', 'raw', 'dt_sec', 'tau_sec'], ['']],
      ['zscore_tanh_map', ['r_prev', 'mu', 'sigma2', 'expected_max'], ['']],
      ['affine_gain_step', ['gain', 'expected', 'r_prev', 'lr_gain'], ['']],
      ['affine_bias_step', ['bias', 'expected', 'r_prev', 'lr_bias'], ['']],
    ],
  ],
  [
    'eprop_neuron_step',
    ['eps_prev', 'fast_prev', 'spike', 'v_sub', 'v_th', 'alpha_pre', 'alpha_fast', 'psi_max', 'dv_surr'],
    [
      ['pre_trace_step', ['eps_prev', 'spike', 'alpha_pre'], ['']],
      ['pre_trace_step', ['fast_prev', 'spike', 'alpha_fast'], ['']],
      ['eprop_surrogate', ['v_sub', 'v_th', 'spike', 'psi_max', 'dv_surr'], ['', 'v_sub']],
    ],
  ],
  [
    'readout_credit_step',
    [
      'act_prev', 'k_tau_e', 'spike', 'inst_out_mean',
      'choice_dir', 'reward_eff', 'fast_rate', 'target_prob',
      'teacher_rate', 'eta_rew', 'eta_teach', 'trace_max',
    ],
    [
      ['out_act_trace_step', ['act_prev', 'k_tau_e', 'spike', 'inst_out_mean', 'trace_max'], ['']],
      ['readout_rl_signal_next', ['act_prev', 'k_tau_e', 'spike', 'inst_out_mean', 'choice_dir', 'reward_eff', 'eta_rew', 'trace_max'], ['']],
      ['readout_teach_signal', ['fast_rate', 'target_prob', 'teacher_rate', 'eta_teach'], ['']],
      ['agrel_surprise', ['act_prev', 'reward_eff'], ['']],
    ],
  ],
  [
    'apical_synapse_step',
    [
      'w', 'trace', 'k_tau_e', 'psi_post', 'eps_pre',
      'credit_rl', 'credit_teach', 'w_bal', 'sign', 'use_blanket',
      'eta_l2', 'is_out', 'trace_max', 'w_min', 'w_max',
    ],
    [
      ['blanket_effective_w', ['w', 'w_bal', 'sign', 'use_blanket'], ['']],
      ['eprop_etrace_step', ['trace', 'k_tau_e', 'psi_post', 'eps_pre', 'trace_max'], ['']],
      [
        'apical_synapse_w_step',
        ['w', 'trace', 'k_tau_e', 'psi_post', 'eps_pre', 'credit_rl', 'credit_teach', 'w_bal', 'eta_l2', 'is_out', 'trace_max', 'w_min', 'w_max'],
        [''],
      ],
      [
        'apical_synapse_dw_step',
        ['w', 'trace', 'k_tau_e', 'psi_post', 'eps_pre', 'credit_rl', 'credit_teach', 'w_bal', 'eta_l2', 'is_out', 'trace_max'],
        ['', 'credit_rl'],
      ],
    ],
  ],
];
function parseForwardSsa(irText, paramNames) {
  const insns = [];
  const aliases = new Map();
  let inFwd = false;
  let outReg = '';
  for (const raw of irText.split(/\r?\n/)) {
    const s = raw.trim();
    if (s.startsWith('; target ') && s.includes('(forward)')) {
      inFwd = true;
      continue;
    }
    if (!inFwd) continue;
    if (s.startsWith('; target ')) break;
    if (s.startsWith('outputs:')) {
      const m = s.match(/%(\d+)/);
      if (!m) throw new Error(`Malformed outputs line: ${s}`);
      outReg = aliases.get(m[1]) ?? `_ssa${m[1]}`;
      break;
    }
    const m = s.match(/^%(\d+)\s*:\s*[^=]+=\s*([A-Za-z0-9_]+)(.*)$/);
    if (!m) continue;
    const [, rid, op, restRaw] = m;
    const rest = restRaw.trim();
    if (op === 'Param' || op === 'Input') {
      aliases.set(rid, '__input__');
      continue;
    }
    if (op === 'Slice') {
      const sm = rest.match(/axis=0,\s*(\d+)\.\.(\d+)/);
      if (!sm) throw new Error(`Unexpected Slice in sel2metal IR: ${s}`);
      aliases.set(rid, paramNames[Number(sm[1])]);
      continue;
    }
    if (op === 'Reshape' || op === 'Broadcast') {
      const am = rest.match(/%(\d+)/);
      const src = am[1];
      aliases.set(rid, aliases.get(src) === '__input__' ? paramNames[0] : (aliases.get(src) ?? `_ssa${src}`));
      continue;
    }
    if (op === 'Const') {
      const cm = rest.match(/\[([^\]]+)\]/);
      insns.push([`_ssa${rid}`, 'Const', [cm[1].trim()]]);
      continue;
    }
    const args = [...rest.matchAll(/%(\d+)/g)].map((x) => aliases.get(x[1]) ?? `_ssa${x[1]}`);
    insns.push([`_ssa${rid}`, op, args]);
  }
  if (!outReg) {
    throw new Error(`No forward graph found in sel2metal IR:\n${irText.slice(0, 600)}`);
  }
  return [insns, outReg];
}

function cseAndDce(insns, outs) {
  const first = new Map();
  const same = new Map();
  const value = new Map();
  const unique = [];

  for (let [dst, op, args] of insns) {
    if (op !== 'Const') {
      args = args.map((a) => same.get(a) ?? a);
    }
    if ((op === 'Mul' || op === 'Add') && args[1] < args[0]) {
      args = [args[1], args[0]];
    }
    const c = op !== 'Const' ? args.map((a) => value.get(a)) : [];
    let alias = null;
    if (op === 'Mul' && c.includes(1.0)) {
      alias = args[1 - c.indexOf(1.0)];
    } else if ((op === 'Add' || op === 'Sub') && c[1] === 0.0) {
      alias = args[0];
    } else if (op === 'Add' && c[0] === 0.0) {
      alias = args[1];
    } else if (op === 'Sub' && c[0] === 0.0) {
      op = 'Neg';
      args = [args[1]];
    } else if (op === 'Mul' && c.includes(0.0)) {
      alias = args[c.indexOf(0.0)];
    }
    const key = `${op}:${args.join(',')}`;
    const target = alias ?? (first.get(key) ?? (first.set(key, dst), dst));
    same.set(dst, target);
    if (target === dst) {
      unique.push([dst, op, args]);
      if (op === 'Const') value.set(dst, Number(args[0]));
    }
  }

  const finalOuts = outs.map((r) => same.get(r) ?? r);
  const needed = new Set(finalOuts);
  const kept = [];
  for (let i = unique.length - 1; i >= 0; i--) {
    const [dst, op, args] = unique[i];
    if (needed.has(dst)) {
      if (op !== 'Const') for (const a of args) needed.add(a);
      kept.push([dst, op, args]);
    }
  }
  kept.reverse();
  return [kept, finalOuts, value];
}

const JS_OPS = {
  Add: '({0} + {1})',
  Sub: '({0} - {1})',
  Mul: '({0} * {1})',
  Div: '({0} / {1})',
  Neg: '(-{0})',
  Exp: 'Math.exp({0})',
  Log: 'Math.log({0})',
  Sqrt: 'Math.sqrt({0})',
  Sin: 'Math.sin({0})',
  Cos: 'Math.cos({0})',
  Atan2: 'Math.atan2({0}, {1})',
  Abs: 'Math.abs({0})',
  MinElem: 'Math.min({0}, {1})',
  MaxElem: 'Math.max({0}, {1})',
  Pow: 'Math.pow({0}, {1})',
  Sign: 'Math.sign({0})',
  CmpLt: '({0} < {1} ? 1.0 : 0.0)',
  CmpLe: '({0} <= {1} ? 1.0 : 0.0)',
  CmpGt: '({0} > {1} ? 1.0 : 0.0)',
  CmpGe: '({0} >= {1} ? 1.0 : 0.0)',
  CmpEq: '({0} === {1} ? 1.0 : 0.0)',
  Where: '({0} !== 0.0 ? {1} : {2})',
  Select: '({0} !== 0.0 ? {1} : {2})',
};

const WGSL_OPS = {
  Add: '({0} + {1})',
  Sub: '({0} - {1})',
  Mul: '({0} * {1})',
  Div: '({0} / {1})',
  Neg: '(-{0})',
  Exp: 'exp({0})',
  Log: 'log({0})',
  Sqrt: 'sqrt({0})',
  Sin: 'sin({0})',
  Cos: 'cos({0})',
  Atan2: 'atan2({0}, {1})',
  Abs: 'abs({0})',
  MinElem: 'min({0}, {1})',
  MaxElem: 'max({0}, {1})',
  Pow: 'pow({0}, {1})',
  Sign: 'sign({0})',
  CmpLt: 'f32({0} < {1})',
  CmpLe: 'f32({0} <= {1})',
  CmpGt: 'f32({0} > {1})',
  CmpGe: 'f32({0} >= {1})',
  CmpEq: 'f32({0} == {1})',
  Where: 'select({2}, {1}, {0} != 0.0)',
  Select: 'select({2}, {1}, {0} != 0.0)',
};

function fmtJsNum(v) {
  const s = String(v);
  return v < 0 ? `(${s})` : s;
}

function fmtWgslF32(v) {
  const f = Math.fround(v);
  let s = String(f);
  if (!/[.eE]/.test(s)) s += '.0';
  return f < 0 ? `(${s})` : s;
}

function fmtTemplate(tpl, args) {
  return tpl.replace(/\{(\d+)\}/g, (_, idx) => args[Number(idx)]);
}

function main() {
  const s2m = findSel2Metal();
  const selPath = join(ROOT, 'sel', 'spiking.sel');
  const selSrc = readFileSync(selPath, 'utf8');

  // Verify native parse round-trip first
  execFileSync(s2m, ['parse', selPath], { stdio: 'pipe' });

  const tmp = mkdtempSync(join(tmpdir(), 'abnn-sel-'));
  const note = 'Generated from sel/spiking.sel by scripts/lower_sel.mjs via sel2metal (C++20 symbolic autodiff IR). Do not edit by hand.';
  const jsFns = [];
  const wgslFns = [];

  try {
    const neededSizes = new Set(BUNDLES.map(([, params]) => params.length));
    for (const n of neededSizes) {
      const vals = Array.from({ length: n }, (_, i) => 0.31 + (0.52 * i) / Math.max(1, n - 1));
      writeSingleNpz(join(tmp, `in_${n}.npz`), 'p_in', vals);
    }

    for (const [bname, params, members] of BUNDLES) {
      let allInsns = [];
      const allOuts = [];
      let memberIdx = 0;

      for (const [law, lawParams, derivs] of members) {
        for (const d of derivs) {
          let text = selSrc;
          let fn = law;
          for (const v of d.split(/\s+/).filter(Boolean)) {
            text += `\n${fn}__${v}(${lawParams.join(', ')}) = '[${v}] ${fn}(${lawParams.join(', ')})`;
            fn += `__${v}`;
          }
          const callArgs = lawParams.map((p) => {
            const idx = params.indexOf(p);
            if (idx < 0) throw new Error(`Param ${p} missing in bundle ${bname}`);
            return `p_in[${idx}]`;
          });
          text += `\nprobe_out = ${fn}(${callArgs.join(', ')})\n`;
          const probeSel = join(tmp, 'probe.sel');
          writeFileSync(probeSel, text);

          // Verify sel2metal WGSL backend also compiles this probe cleanly
          execFileSync(
            s2m,
            ['emit', probeSel, 'probe_out', '--target', 'wgsl', '--precision', 'f32', '--data', join(tmp, `in_${params.length}.npz`), '-o', join(tmp, 'probe.wgsl')],
            { stdio: 'pipe' }
          );

          const irText = execFileSync(
            s2m,
            ['ir', probeSel, 'probe_out', '--data', join(tmp, `in_${params.length}.npz`)],
            { encoding: 'utf8' }
          );
          const [body, outReg] = parseForwardSsa(irText, params);
          const k = memberIdx++;
          const tag = (r) => r.replace(/^_ssa(\d+)$/, `s${k}_$1`);
          for (const [dst, op, args] of body) {
            allInsns.push([tag(dst), op, op === 'Const' ? args : args.map(tag)]);
          }
          allOuts.push(tag(outReg));
        }
      }

      const [kept, outs, constMap] = cseAndDce(allInsns, allOuts);
      const regMap = new Map();
      let regIdx = 0;
      for (const [dst, op] of kept) {
        if (op !== 'Const') regMap.set(dst, `t${regIdx++}`);
      }

      const refJs = (a) => (constMap.has(a) ? fmtJsNum(constMap.get(a)) : (regMap.get(a) ?? a));
      const refWgsl = (a) => (constMap.has(a) ? fmtWgslF32(constMap.get(a)) : (regMap.get(a) ?? a));

      const jsLines = [`export function ${bname}(${params.join(', ')}) {`];
      const wgslRet = `array<f32, ${outs.length}>`;
      const wgslLines = [`fn ${bname}(${params.map((p) => `${p}: f32`).join(', ')}) -> ${wgslRet} {`];

      for (const [dst, op, args] of kept) {
        if (op === 'Const') continue;
        if (!JS_OPS[op] || !WGSL_OPS[op]) {
          throw new Error(`Unsupported SSA op '${op}' in bundle ${bname}`);
        }
        const r = regMap.get(dst);
        jsLines.push(`  const ${r} = ${fmtTemplate(JS_OPS[op], args.map(refJs))};`);
        wgslLines.push(`  let ${r}: f32 = ${fmtTemplate(WGSL_OPS[op], args.map(refWgsl))};`);
      }

      jsLines.push(`  return [${outs.map(refJs).join(', ')}];`);
      jsLines.push('}');
      jsFns.push(jsLines.join('\n'));

      wgslLines.push(`  return ${wgslRet}(${outs.map(refWgsl).join(', ')});`);
      wgslLines.push('}');
      wgslFns.push(wgslLines.join('\n'));

      console.log(`  lowered ${bname.padEnd(20)} (${String(outs.length).padStart(2)} outputs, ${String(regIdx).padStart(3)} CSE SSA ops)`);
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  const viewerDir = join(ROOT, 'viewer');
  mkdirSync(viewerDir, { recursive: true });
  writeFileSync(join(viewerDir, 'spiking.sel.mjs'), `// ${note}\n\n${jsFns.join('\n\n')}\n`);
  writeFileSync(
    join(viewerDir, 'spiking.wgsl.mjs'),
    `// ${note}\nexport const SPIKING_SEL_WGSL = /* wgsl */ \`\n${wgslFns.join('\n\n')}\n\`;\nexport default SPIKING_SEL_WGSL;\n`
  );
  console.log('Emitted viewer/spiking.sel.mjs and viewer/spiking.wgsl.mjs.');
}

main();
