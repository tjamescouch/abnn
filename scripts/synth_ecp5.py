#!/usr/bin/env python3
"""Offline Lattice ECP5 synthesis, place-and-route, and static timing (Fmax)
for rtl/abnn_reflex_core.v (targeting iCESugar-Pro LFE5U-25F CABGA256 and
Cynthion LFE5U-12F CABGA256). Never touches serial/USB hardware ports.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import statistics
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
RTL_DIR = ROOT / "rtl"
RTL_FILES = [
    RTL_DIR / "abnn_lif_eprop_q14.v",
    RTL_DIR / "abnn_synapse_eprop_q14.v",
    RTL_DIR / "abnn_readout_credit_q14.v",
    RTL_DIR / "abnn_reflex_core.v",
]

# Register-to-register shift-chain harness (prevents constant folding while
# keeping top-level pin count to 4 pins so nextpnr measures true core Fmax
# on CABGA256 without I/O pad bottlenecks).
HARNESS_V = """
module abnn_reflex_ecp5_top (
  input  wire clk,
  input  wire rst_pin,
  input  wire din,
  output reg  dout
);
  reg rst_r;
  reg [223:0] sr;
  always @(posedge clk) begin
    rst_r <= rst_pin;
    sr    <= {sr[222:0], din};
  end

  wire        busy, done, alert_anomaly;
  wire [47:0] cfg_rdata;
  wire [15:0] spike_mask;
  wire [7:0]  out_count0, out_count1;
  wire signed [15:0] L0_credit_q14, L1_credit_q14;
  wire signed [15:0] dbg_v_q14, dbg_psi_q14, dbg_eps_q14, dbg_act_q14, dbg_apical_q14;

  abnn_reflex_core dut (
    .clk               (clk),
    .rst               (rst_r),
    .cfg_n_in          (sr[4:0]),
    .cfg_n_hid         (sr[9:5]),
    .cfg_n_out         (sr[14:10]),
    .cfg_n_hid_syn     (sr[24:15]),
    .cfg_n_syn         (sr[34:25]),
    .cfg_v_th          ($signed(sr[50:35])),
    .cfg_w_bal         ($signed(sr[66:51])),
    .cfg_bias_hid      ($signed(sr[82:67])),
    .cfg_bias_out      ($signed(sr[98:83])),
    .cfg_eta_rew       ($signed(sr[114:99])),
    .cfg_scalar_mode   (sr[115]),
    .cfg_we            (sr[116]),
    .cfg_re            (sr[117]),
    .cfg_addr          (sr[126:118]),
    .cfg_wdata         (sr[174:127]),
    .cfg_rdata         (cfg_rdata),
    .cmd_valid         (sr[175]),
    .cmd_kind          (sr[177:176]),
    .cmd_clear_etrace  (sr[178]),
    .cmd_aff_spikes    (sr[194:179]),
    .cmd_exp_out0      ($signed(sr[210:195])),
    .cmd_exp_out1      ($signed({sr[223:211], sr[2:0]})),
    .cmd_choice_bit    (sr[211]),
    .cmd_reward_q14    ($signed(sr[15:0])),
    .cmd_err0_q14      ($signed(sr[31:16])),
    .cmd_err1_q14      ($signed(sr[47:32])),
    .cmd_eta_teach_q14 ($signed(sr[63:48])),
    .busy              (busy),
    .done              (done),
    .spike_mask        (spike_mask),
    .out_count0        (out_count0),
    .out_count1        (out_count1),
    .alert_anomaly     (alert_anomaly),
    .L0_credit_q14     (L0_credit_q14),
    .L1_credit_q14     (L1_credit_q14),
    .dbg_nrn_sel       (sr[215:212]),
    .dbg_v_q14         (dbg_v_q14),
    .dbg_psi_q14       (dbg_psi_q14),
    .dbg_eps_q14       (dbg_eps_q14),
    .dbg_act_q14       (dbg_act_q14),
    .dbg_apical_q14    (dbg_apical_q14)
  );

  wire xor_red = ^{
    busy, done, alert_anomaly, cfg_rdata, spike_mask, out_count0, out_count1,
    L0_credit_q14, L1_credit_q14, dbg_v_q14, dbg_psi_q14, dbg_eps_q14,
    dbg_act_q14, dbg_apical_q14
  };

  always @(posedge clk) begin
    dout <= xor_red;
  end
endmodule
"""


def find_tool(name: str, fallbacks: list[str] = ()) -> str:
    found = shutil.which(name)
    if found:
        return found
    for fb in fallbacks:
        if pathlib.Path(fb).exists():
            return fb
    raise SystemExit(f"Required tool not found: {name}")


def parse_yosys_stat(text: str) -> dict[str, int]:
    # Parse final statistics block
    blocks = text.split("Printing statistics.")
    last = blocks[-1]
    counts: dict[str, int] = {}
    for cell in ("LUT4", "TRELLIS_FF", "DP16KD", "MULT18X18D", "CCU2C", "PFUMX", "L6MUX21"):
        m = re.findall(rf"(\d+)\s+{cell}\b", last)
        counts[cell] = int(m[-1]) if m else 0
    return counts


def parse_nextpnr_util(log: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for cell in ("TRELLIS_COMB", "TRELLIS_FF", "DP16KD", "MULT18X18D", "TRELLIS_IO"):
        m = re.search(rf"{cell}:\s+(\d+)/\s*(\d+)", log)
        if m:
            out[cell] = {"used": int(m.group(1)), "available": int(m.group(2))}
    return out


def main() -> None:
    yosys = find_tool("yosys", ["/opt/homebrew/bin/yosys"])
    nextpnr = find_tool(
        "yowasp-nextpnr-ecp5",
        [
            "/Users/jamescouch/ocompute-video/venv/bin/yowasp-nextpnr-ecp5",
            "/opt/homebrew/bin/nextpnr-ecp5",
        ],
    )

    files_str = " ".join(str(f) for f in RTL_FILES)
    r_core = subprocess.run(
        [yosys, "-p", f"read_verilog {files_str}; synth_ecp5 -top abnn_reflex_core; stat"],
        capture_output=True,
        text=True,
        check=True,
    )
    core_cells = parse_yosys_stat(r_core.stdout)
    print("[yosys bare core]", core_cells)

    sub_cells = {}
    for sub_mod, sub_f in [
        ("abnn_lif_eprop_q14", RTL_DIR / "abnn_lif_eprop_q14.v"),
        ("abnn_synapse_eprop_q14", RTL_DIR / "abnn_synapse_eprop_q14.v"),
        ("abnn_readout_credit_q14", RTL_DIR / "abnn_readout_credit_q14.v"),
    ]:
        rs = subprocess.run(
            [yosys, "-p", f"read_verilog {sub_f}; synth_ecp5 -top {sub_mod}; stat"],
            capture_output=True,
            text=True,
            check=True,
        )
        sub_cells[sub_mod] = parse_yosys_stat(rs.stdout)
        print(f"[yosys {sub_mod}]", sub_cells[sub_mod])

    pnr_parts = {}
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        combined = "\n".join(f.read_text() for f in RTL_FILES) + "\n" + HARNESS_V
        (tdp / "top.v").write_text(combined)
        subprocess.run(
            [
                yosys,
                "-q",
                "-p",
                "read_verilog top.v; synth_ecp5 -top abnn_reflex_ecp5_top -json top.json",
            ],
            cwd=td,
            check=True,
        )

        targets = [
            ("LFE5U-25F-6_CABGA256", ["--25k", "--package", "CABGA256", "--speed", "6"], [1, 2, 3]),
            ("LFE5U-12F-8_CABGA256", ["--12k", "--package", "CABGA256", "--speed", "8"], [1]),
        ]
        for label, args, seeds in targets:
            mhz_list = []
            util_info = {}
            for seed in seeds:
                rp = subprocess.run(
                    [
                        nextpnr,
                        *args,
                        "--json",
                        "top.json",
                        "--seed",
                        str(seed),
                        "--freq",
                        "60",
                        "--timing-allow-fail",
                    ],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                log = rp.stderr + "\n" + rp.stdout
                util_info = parse_nextpnr_util(log) or util_info
                m = re.findall(r"Max frequency for clock\s+'\S*clk\S*': ([\d.]+) MHz", log)
                if not m:
                    raise SystemExit(f"Failed to parse Fmax on {label} seed {seed}:\n{log[-1500:]}")
                fmax = float(m[-1])
                mhz_list.append(round(fmax, 2))
                print(f"[nextpnr {label} seed={seed}] Fmax={fmax:.2f} MHz | util={util_info}")

            pnr_parts[label] = {
                "seeds": seeds,
                "fmax_mhz_per_seed": mhz_list,
                "median_fmax_mhz": round(statistics.median(mhz_list), 2),
                "utilization": util_info,
            }

    # Exact deterministic cycle formula for 4->10->2 reflex topology (40 IN->HID + 20 HID->OUT = 60 synapses):
    #   1 CMD_TICK = 1 (IDLE->FWD_HID) + (40+3) + (10+2) + (20+3) + (2+2) + (60+3) + 1 (DONE) = 152 clocks
    #   5-tick burst inference = 5 * 147 = 735 clocks
    #   1 CMD_LEARN = 1 (IDLE->CRED) + 3 (CRED) + (20+3) + 1 (LATCH_APICAL) + (40+3) + 1 (DONE) = 75 clocks
    fmax_25f = pnr_parts["LFE5U-25F-6_CABGA256"]["median_fmax_mhz"]
    fmax_spd8 = pnr_parts["LFE5U-12F-8_CABGA256"]["median_fmax_mhz"]

    tick_clks = 152
    burst5_clks = 5 * tick_clks
    learn_clks = 75
    combined_1tick_learn_clks = tick_clks + learn_clks
    combined_5tick_learn_clks = burst5_clks + learn_clks

    def _lat(mhz: float) -> dict:
        ns = 1000.0 / mhz
        return {
            "clock_mhz": mhz,
            "tick_ns": round(tick_clks * ns, 1),
            "tick_us": round(tick_clks * ns / 1000.0, 3),
            "burst5_inference_us": round(burst5_clks * ns / 1000.0, 3),
            "apical_learn_ns": round(learn_clks * ns, 1),
            "apical_learn_us": round(learn_clks * ns / 1000.0, 3),
            "combined_1tick_plus_learn_us": round(combined_1tick_learn_clks * ns / 1000.0, 3),
            "combined_5tick_plus_learn_us": round(combined_5tick_learn_clks * ns / 1000.0, 3),
        }

    report = {
        "core": "abnn_reflex_core",
        "format": "Q2.14 (i16 datapath, i32 somatic/apical accumulators, 48-bit packed DP16KD synapse BRAM)",
        "yosys_bare_core_cells": core_cells,
        "yosys_submodules": sub_cells,
        "nextpnr_ecp5": pnr_parts,
        "deterministic_timing_4x10x2_60syn": {
            "clocks_per_tick": tick_clks,
            "clocks_per_5tick_burst_inference": burst5_clks,
            "clocks_per_apical_eprop_learn": learn_clks,
            "clocks_per_1tick_plus_learn": combined_1tick_learn_clks,
            "clocks_per_5tick_plus_learn": combined_5tick_learn_clks,
            "at_lfe5u_25f_speed6_fmax": _lat(fmax_25f),
            "at_ecp5_speed8_fmax": _lat(fmax_spd8),
            "at_20mhz_board_pll": _lat(20.0),
        },
    }
    out_json = RTL_DIR / "ecp5_pnr_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
