#!/usr/bin/env python3
"""Lower sel/spiking_fixed.sel through sel2rtl into fixed-point Q2.14 Verilog RTL,
proving yosys+z3 emitter equivalence and z3 no-overflow across every kernel.

Usage:
    SEL2RTL=/Users/jamescouch/dev/sel2rtl python3 scripts/lower_sel_rtl.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEL_PATH = ROOT / "sel" / "spiking_fixed.sel"
RTL_DIR = ROOT / "rtl"


def _find_sel2rtl() -> pathlib.Path:
    candidates = [
        os.environ.get("SEL2RTL"),
        "/Users/jamescouch/dev/sel2rtl",
        str(ROOT.parent / "sel2rtl"),
        str(ROOT.parent.parent / "sel2rtl"),
    ]
    for c in candidates:
        if c and (pathlib.Path(c) / "src" / "sel2rtl" / "slice.py").exists():
            return pathlib.Path(c)
    raise SystemExit("Set SEL2RTL=/path/to/sel2rtl checkout")


S2R = _find_sel2rtl()
sys.path.insert(0, str(S2R / "src"))
if (S2R / "sel" / "src").exists():
    sys.path.insert(0, str(S2R / "sel" / "src"))

from sel2rtl import equiv, formal  # noqa: E402
from sel2rtl import slice as sl    # noqa: E402

KERNELS = [
    {
        "name": "abnn_lif_eprop_q14",
        "eval": {
            "expr": "lif_eprop_step_q14(v, i_syn, refrac, eps_prev, act_prev, v_th, inst_mean)",
            "output": "y",
        },
        "streams": ["v", "i_syn", "refrac", "eps_prev", "act_prev", "v_th", "inst_mean"],
        "format": {"width": 16, "fraction": 14},
        "formal": {
            "bounds": {
                "v": [-0.75, 1.125],
                "i_syn": [-1.25, 1.25],
                "refrac": [0.0, 0.5],
                "eps_prev": [0.0, 1.0],
                "act_prev": [-1.0, 1.0],
                "v_th": [0.25, 0.75],
                "inst_mean": [0.0, 1.0],
            }
        },
    },
    {
        "name": "abnn_synapse_eprop_q14",
        "eval": {
            "expr": "synapse_eprop_step_q14(w, etrace, w_bal, sign_inh, spike_pre, eps_pre, psi_post, credit_post, learn_en, is_out)",
            "output": "y",
        },
        "streams": [
            "w",
            "etrace",
            "w_bal",
            "sign_inh",
            "spike_pre",
            "eps_pre",
            "psi_post",
            "credit_post",
            "learn_en",
            "is_out",
        ],
        "format": {"width": 16, "fraction": 14},
        "formal": {
            "bounds": {
                "w": [0.0, 1.0],
                "etrace": [-1.0, 1.0],
                "w_bal": [0.0, 0.5],
                "sign_inh": [0.0, 1.0],
                "spike_pre": [0.0, 1.0],
                "eps_pre": [0.0, 1.0],
                "psi_post": [0.0, 1.0],
                "credit_post": [-1.0, 1.0],
                "learn_en": [0.0, 1.0],
                "is_out": [0.0, 1.0],
            }
        },
    },
    {
        "name": "abnn_readout_credit_q14",
        "eval": {
            "expr": "readout_credit_step_q14(act_trace, choice_dir, reward_scaled, err_teach, eta_teach)",
            "output": "y",
        },
        "streams": ["act_trace", "choice_dir", "reward_scaled", "err_teach", "eta_teach"],
        "format": {"width": 16, "fraction": 14},
        "formal": {
            "bounds": {
                "act_trace": [-1.0, 1.0],
                "choice_dir": [-1.0, 1.0],
                "reward_scaled": [-0.875, 0.875],
                "err_teach": [-1.0, 1.0],
                "eta_teach": [0.0, 0.875],
            }
        },
    },
]


def main() -> None:
    RTL_DIR.mkdir(parents=True, exist_ok=True)
    src = SEL_PATH.read_text()
    manifest = {"source": "sel/spiking_fixed.sel", "format": "Q2.14", "kernels": []}

    for sc in KERNELS:
        name = sc["name"]
        design = sl.read_design(src, sc)
        verilog = sl.emit_verilog(design)
        out_v = RTL_DIR / f"{name}.v"
        out_v.write_text(verilog)

        eq = equiv.prove_emitter(name, verilog, design)
        if eq["status"] != "proved":
            raise SystemExit(f"[equiv] {name} FAILED: {eq}")

        fm = formal.prove(SEL_PATH, sc, {})
        if fm["status"] != "proved":
            raise SystemExit(f"[formal] {name} FAILED: {fm}")

        entry = {
            "name": name,
            "file": f"rtl/{name}.v",
            "inputs": list(design.streams),
            "outputs": [r for r, _, _ in design.regs],
            "equiv_yosys_z3": eq["status"],
            "formal_no_overflow_z3": fm["status"],
        }
        manifest["kernels"].append(entry)
        print(
            f"  lowered {name:26s} -> rtl/{name}.v "
            f"(equiv={eq['status']}, z3_no_overflow={fm['status']})"
        )

    (RTL_DIR / "sel2rtl_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Emitted rtl/abnn_*_q14.v and rtl/sel2rtl_manifest.json.")


if __name__ == "__main__":
    main()
