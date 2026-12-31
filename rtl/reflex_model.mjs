// Exact Q2.14 (i16) + i32 hardware-equivalent reference model & Verilog testbench
// generator for sel/spiking_fixed.sel -> sel2rtl -> rtl/abnn_reflex_core.v.
//
// Matches sel2rtl.slice.reference_run, Icarus Verilog (iverilog/vvp), owaveform,
// and ologic bit-for-bit (0 LSB tolerance across membrane voltage, spikes,
// surrogate sensitivity, apical broadcast feedback, eligibility traces, and weights).

export const Q14_SHIFT = 14;
export const Q14_ONE = 1 << Q14_SHIFT; // 16384

export function mask16(v) {
  const u = v & 0xffff;
  return (u & 0x8000) !== 0 ? u - 0x10000 : u;
}

export function u16Hex(v) {
  return (v & 0xffff).toString(16).padStart(4, '0');
}

export function q14(x) {
  return mask16(Math.round(x * Q14_ONE));
}

export function add16(a, b) {
  return mask16(a + b);
}

export function sub16(a, b) {
  return mask16(a - b);
}

export function neg16(a) {
  return mask16(-a);
}

export function relu16(a) {
  return a > 0 ? a : 0;
}

export function mul16(a, b) {
  // Exact signed Q2.14 product with +0.5 LSB round-to-nearest matching sel2rtl:
  //   p_r = a * b + (1 << 13); p_s = p_r >>> 14
  const prod = Math.imul(a, b) + (1 << (Q14_SHIFT - 1));
  return mask16(prod >> Q14_SHIFT);
}

const C_0125  = q14(0.125);  // 2048
const C_025   = q14(0.25);   // 4096
const C_05    = q14(0.5);    // 8192
const C_0625  = q14(0.625);  // 10240
const C_075   = q14(0.75);   // 12288
const C_1125  = q14(1.125);  // 18432
const C_10    = q14(1.0);    // 16384
const C_00625 = q14(0.0625); // 1024
const C_0025  = q14(0.025);  // 410
const C_0015  = q14(0.015);  // 246
const C_0001  = q14(0.001);  // 16

export function clampPosQ14(x, hi) {
  return sub16(hi, relu16(sub16(hi, relu16(x))));
}

export function clampSymQ14(x, lim) {
  return sub16(clampPosQ14(x, lim), clampPosQ14(neg16(x), lim));
}

export function clampNegPosQ14(x, negMag, posMag) {
  return sub16(clampPosQ14(x, posMag), clampPosQ14(neg16(x), negMag));
}

export function lifEpropStepQ14(v, iSyn, refrac, epsPrev, actPrev, vTh, instMean) {
  const isRef = refrac > 0;
  const vSub = clampNegPosQ14(
    add16(sub16(v, mul16(C_0125, v)), mul16(C_05, iSyn)),
    C_075,
    C_1125
  );
  const geTh = !(sub16(vTh, vSub) > 0);
  const fired = isRef ? 0 : (geTh ? C_10 : 0);
  const vNext = isRef ? 0 : (fired > 0 ? 0 : vSub);
  const refracNext = isRef ? relu16(sub16(refrac, C_025)) : (fired > 0 ? C_025 : 0);
  const gap = clampPosQ14(sub16(vTh, vSub), C_05);
  const tent = sub16(C_10, add16(gap, gap));
  const psiNext = fired > 0 ? C_10 : (isRef ? 0 : tent);
  const epsNext = add16(sub16(epsPrev, mul16(C_025, epsPrev)), mul16(C_025, fired));
  const actNext = clampSymQ14(
    add16(sub16(actPrev, mul16(C_0125, actPrev)), mul16(C_05, sub16(fired, instMean))),
    C_10
  );
  return [vNext, fired, refracNext, psiNext, epsNext, actNext];
}

export function synapseEpropStepQ14(
  w, etrace, wBal, signInh, spikePre, epsPre, psiPost, creditPost, learnEn, isOut
) {
  const wEff = signInh > 0 ? neg16(w) : sub16(w, wBal);
  const iContrib = spikePre > 0 ? wEff : 0;
  const apicalFb = isOut > 0 ? mul16(wEff, creditPost) : 0;
  const eUpd = clampSymQ14(
    add16(sub16(etrace, mul16(C_00625, etrace)), mul16(C_05, mul16(psiPost, epsPre))),
    C_10
  );
  const eNext = learnEn > 0 ? etrace : eUpd;
  const cap = isOut > 0 ? C_0025 : C_0015;
  const dw = learnEn > 0 ? clampSymQ14(mul16(creditPost, etrace), cap) : 0;
  const wRaw = clampPosQ14(add16(w, dw), C_10);
  const wNext = add16(C_0001, relu16(sub16(wRaw, C_0001)));
  return [iContrib, apicalFb, eNext, wNext];
}

export function readoutCreditStepQ14(actTrace, choiceDir, rewardScaled, errTeach, etaTeach) {
  const absAct = add16(relu16(actTrace), relu16(neg16(actTrace)));
  const surp = rewardScaled > 0
    ? add16(C_0125, clampPosQ14(sub16(C_0625, mul16(C_05, absAct)), C_0625))
    : C_10;
  const rlMag = mul16(rewardScaled, surp);
  const rlSigned = choiceDir > 0 ? rlMag : neg16(rlMag);
  return clampSymQ14(add16(rlSigned, mul16(etaTeach, errTeach)), C_10);
}

export function xorshift32(seed) {
  let s = ((seed >>> 0) ^ 0x9e3779b9) >>> 0 || 1;
  const step = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296.0;
  };
  for (let k = 0; k < 8; k++) step();
  return step;
}

export function packSynapseWord48(syn) {
  const flags = ((syn.signInh ? 1 : 0) << 1) | (syn.isOut ? 1 : 0);
  const meta16 = ((flags & 0x3) << 12) | ((syn.dst & 0xf) << 4) | (syn.src & 0xf);
  const wU16 = syn.w & 0xffff;
  const eU16 = syn.etrace & 0xffff;
  return (
    (BigInt(meta16) << 32n) |
    (BigInt(wU16) << 16n) |
    BigInt(eU16)
  );
}

export function unpackSynapseWord48(wordBigInt) {
  const meta16 = Number((wordBigInt >> 32n) & 0xffffn);
  const w = mask16(Number((wordBigInt >> 16n) & 0xffffn));
  const etrace = mask16(Number(wordBigInt & 0xffffn));
  return {
    src: meta16 & 0xf,
    dst: (meta16 >> 4) & 0xf,
    isOut: ((meta16 >> 12) & 1) !== 0,
    signInh: ((meta16 >> 13) & 1) !== 0,
    w,
    etrace,
  };
}

export class ReflexCoreReference {
  constructor(opts = {}) {
    this.nIn = opts.nIn ?? 4;
    this.nHid = opts.nHid ?? 10;
    this.nOut = opts.nOut ?? 2;
    this.nNeurons = 16;
    this.vTh = opts.vTh ?? q14(0.45);
    this.wBal = opts.wBal ?? q14(0.50);
    this.biasHid = opts.biasHid ?? q14(0.08);
    this.biasOut = opts.biasOut ?? q14(0.24);
    this.etaRew = opts.etaRew ?? q14(0.875);
    this.scalarMode = Boolean(opts.scalarMode ?? false);

    const rng = xorshift32(opts.seed ?? 11);
    this.syns = [];
    for (let i = 0; i < this.nIn; i++) {
      for (let h = 0; h < this.nHid; h++) {
        this.syns.push({
          src: i,
          dst: this.nIn + h,
          isOut: false,
          signInh: false,
          w: q14(0.15 + 0.70 * rng()),
          etrace: 0,
        });
      }
    }
    this.nHidSyn = this.syns.length;
    for (let h = 0; h < this.nHid; h++) {
      for (let o = 0; o < this.nOut; o++) {
        this.syns.push({
          src: this.nIn + h,
          dst: this.nIn + this.nHid + o,
          isOut: true,
          signInh: false,
          w: q14(0.15 + 0.70 * rng()),
          etrace: 0,
        });
      }
    }

    this.v = new Int16Array(16);
    this.refrac = new Int16Array(16);
    this.psi = new Int16Array(16);
    this.eps = new Int16Array(16);
    this.act = new Int16Array(16);
    this.apical = new Int16Array(16);
    this.spikeMask = 0;
    this.outCount0 = 0;
    this.outCount1 = 0;
    this.L0Credit = 0;
    this.L1Credit = 0;
  }

  resetEpisode(clearEtrace = true) {
    this.v.fill(0);
    this.refrac.fill(0);
    this.psi.fill(0);
    this.eps.fill(0);
    this.act.fill(0);
    this.apical.fill(0);
    this.spikeMask = 0;
    this.outCount0 = 0;
    this.outCount1 = 0;
    this.L0Credit = 0;
    this.L1Credit = 0;
    if (clearEtrace) {
      for (const s of this.syns) s.etrace = 0;
    }
  }

  _clampDrive32(drive32) {
    if (drive32 < -20480) return -20480;
    if (drive32 > 20480) return 20480;
    return drive32;
  }

  _clampApical32(acc32) {
    const sh = acc32 * 4;
    if (sh < -C_10) return -C_10;
    if (sh > C_10) return C_10;
    return sh;
  }

  tick(affMask, expOut0 = 0, expOut1 = 0) {
    const out0Idx = this.nIn + this.nHid;
    const out1Idx = out0Idx + 1;
    const prevOutMean =
      (((this.spikeMask >> out0Idx) & 1) ? 8192 : 0) +
      (((this.spikeMask >> out1Idx) & 1) ? 8192 : 0);

    const accI = new Int32Array(16);
    for (let i = 0; i < this.nIn; i++) {
      const bit = (affMask >> i) & 1;
      if (bit) this.spikeMask |= (1 << i);
      else this.spikeMask &= ~(1 << i);
      const dec = (Math.imul(4096, this.eps[i]) + 8192) >> 14;
      this.eps[i] = add16(sub16(this.eps[i], dec), bit ? 4096 : 0);
    }

    // 1. IN -> HID forward sweep
    for (let idx = 0; idx < this.nHidSyn; idx++) {
      const s = this.syns[idx];
      const spkPre = ((this.spikeMask >> s.src) & 1) ? C_10 : 0;
      const [iContrib] = synapseEpropStepQ14(
        s.w, s.etrace, this.wBal, s.signInh ? C_10 : 0,
        spkPre, this.eps[s.src], this.psi[s.dst], 0, 0, s.isOut ? C_10 : 0
      );
      accI[s.dst] += iContrib;
    }

    // 2. Hidden LIF + surrogate step
    for (let h = 0; h < this.nHid; h++) {
      const n = this.nIn + h;
      const iSyn = this._clampDrive32((accI[n] << 1) + this.biasHid);
      const [vn, fired, rn, pn, en] = lifEpropStepQ14(
        this.v[n], iSyn, this.refrac[n], this.eps[n], 0, this.vTh, 0
      );
      this.v[n] = vn;
      this.refrac[n] = rn;
      this.psi[n] = pn;
      this.eps[n] = en;
      if (fired > 0) this.spikeMask |= (1 << n);
      else this.spikeMask &= ~(1 << n);
    }

    // 3. HID -> OUT forward sweep
    for (let idx = this.nHidSyn; idx < this.syns.length; idx++) {
      const s = this.syns[idx];
      const spkPre = ((this.spikeMask >> s.src) & 1) ? C_10 : 0;
      const [iContrib] = synapseEpropStepQ14(
        s.w, s.etrace, this.wBal, s.signInh ? C_10 : 0,
        spkPre, this.eps[s.src], this.psi[s.dst], 0, 0, s.isOut ? C_10 : 0
      );
      accI[s.dst] += iContrib;
    }

    // 4. Readout LIF + action-trace step
    for (let o = 0; o < this.nOut; o++) {
      const n = out0Idx + o;
      const eb = o === 0 ? expOut0 : expOut1;
      const iSyn = this._clampDrive32((accI[n] << 1) + this.biasOut + eb);
      const [vn, fired, rn, pn, en, an] = lifEpropStepQ14(
        this.v[n], iSyn, this.refrac[n], this.eps[n], this.act[n], this.vTh, prevOutMean
      );
      this.v[n] = vn;
      this.refrac[n] = rn;
      this.psi[n] = pn;
      this.eps[n] = en;
      this.act[n] = an;
      if (fired > 0) {
        this.spikeMask |= (1 << n);
        if (o === 0) this.outCount0 = (this.outCount0 + 1) & 0xff;
        else this.outCount1 = (this.outCount1 + 1) & 0xff;
      } else {
        this.spikeMask &= ~(1 << n);
      }
    }

    // 5. Eligibility trace tagging sweep
    for (let idx = 0; idx < this.syns.length; idx++) {
      const s = this.syns[idx];
      const spkPre = ((this.spikeMask >> s.src) & 1) ? C_10 : 0;
      const [, , eNext] = synapseEpropStepQ14(
        s.w, s.etrace, this.wBal, s.signInh ? C_10 : 0,
        spkPre, this.eps[s.src], this.psi[s.dst], 0, 0, s.isOut ? C_10 : 0
      );
      s.etrace = eNext;
    }
  }

  learn(choiceBit, rewardQ14, err0Q14 = 0, err1Q14 = 0, etaTeachQ14 = 0) {
    const out0Idx = this.nIn + this.nHid;
    const out1Idx = out0Idx + 1;
    const dir0 = choiceBit ? -C_10 : C_10;
    const dir1 = choiceBit ? C_10 : -C_10;

    const rewScaled = mul16(rewardQ14, this.etaRew);
    this.L0Credit = readoutCreditStepQ14(
      this.act[out0Idx], dir0, rewScaled, err0Q14, etaTeachQ14
    );
    this.L1Credit = readoutCreditStepQ14(
      this.act[out1Idx], dir1, rewScaled, err1Q14, etaTeachQ14
    );

    const accApical = new Int32Array(16);
    for (let idx = this.nHidSyn; idx < this.syns.length; idx++) {
      const s = this.syns[idx];
      const credOut = s.dst === out0Idx ? this.L0Credit : this.L1Credit;
      const spkPre = ((this.spikeMask >> s.src) & 1) ? C_10 : 0;
      const [, apicalFb, eNext, wNext] = synapseEpropStepQ14(
        s.w, s.etrace, this.wBal, s.signInh ? C_10 : 0,
        spkPre, this.eps[s.src], this.psi[s.dst], credOut, C_10, C_10
      );
      accApical[s.src] += apicalFb;
      s.w = wNext;
      s.etrace = eNext;
    }

    for (let k = 0; k < 16; k++) {
      this.apical[k] = this.scalarMode ? rewardQ14 : this._clampApical32(accApical[k]);
    }

    for (let idx = 0; idx < this.nHidSyn; idx++) {
      const s = this.syns[idx];
      const spkPre = ((this.spikeMask >> s.src) & 1) ? C_10 : 0;
      const [, , eNext, wNext] = synapseEpropStepQ14(
        s.w, s.etrace, this.wBal, s.signInh ? C_10 : 0,
        spkPre, this.eps[s.src], this.psi[s.dst], this.apical[s.dst], C_10, 0
      );
      s.w = wNext;
      s.etrace = eNext;
    }
  }
}
