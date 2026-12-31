// Streaming DP16KD Block-RAM Spiking Reflex & Online Apical e-prop Core
// Instantiates sel2rtl-compiled Q2.14 (signed 16-bit, 1 LSB = 2^-14) kernels:
//   - abnn_lif_eprop_q14      (0 MULT18X18D DSPs: shift-decay LIF + shift-clamp surrogate)
//   - abnn_synapse_eprop_q14  (feedforward PV blanket inhibition + e-prop + apical 3-factor update)
//   - abnn_readout_credit_q14 (piecewise-linear Schultz/AGREL surprise-modulated readout credit)
//
// Pipelined BRAM -> Mux-Register -> DSP/Datapath -> Register -> Accum/Writeback
// architecture eliminates combinational BRAM-to-DSP paths for high ECP5 Fmax.

module abnn_reflex_core #(
  parameter ADDR_BITS    = 9,
  parameter MAX_SYNAPSES = 512
) (
  input  wire               clk,
  input  wire               rst,

  // Topology & Q2.14 biophysical configuration
  input  wire [4:0]         cfg_n_in,
  input  wire [4:0]         cfg_n_hid,
  input  wire [4:0]         cfg_n_out,
  input  wire [ADDR_BITS:0] cfg_n_hid_syn,
  input  wire [ADDR_BITS:0] cfg_n_syn,
  input  wire signed [15:0] cfg_v_th,
  input  wire signed [15:0] cfg_w_bal,
  input  wire signed [15:0] cfg_bias_hid,
  input  wire signed [15:0] cfg_bias_out,
  input  wire signed [15:0] cfg_eta_rew,
  input  wire               cfg_scalar_mode,

  // Host DP16KD synapse BRAM port (active when idle)
  input  wire               cfg_we,
  input  wire               cfg_re,
  input  wire [ADDR_BITS-1:0] cfg_addr,
  input  wire [47:0]        cfg_wdata,
  output wire [47:0]        cfg_rdata,

  // Synchronous command interface
  // cmd_kind: 2'd0 = RESET_EPISODE, 2'd1 = TICK, 2'd2 = LEARN
  input  wire               cmd_valid,
  input  wire [1:0]         cmd_kind,
  input  wire               cmd_clear_etrace,
  input  wire [15:0]        cmd_aff_spikes,
  input  wire signed [15:0] cmd_exp_out0,
  input  wire signed [15:0] cmd_exp_out1,
  input  wire               cmd_choice_bit,
  input  wire signed [15:0] cmd_reward_q14,
  input  wire signed [15:0] cmd_err0_q14,
  input  wire signed [15:0] cmd_err1_q14,
  input  wire signed [15:0] cmd_eta_teach_q14,

  // Reflex & telemetry outputs
  output reg                busy,
  output reg                done,
  output wire [15:0]        spike_mask,
  output reg  [7:0]         out_count0,
  output reg  [7:0]         out_count1,
  output wire               alert_anomaly,
  output reg  signed [15:0] L0_credit_q14,
  output reg  signed [15:0] L1_credit_q14,

  // Live neuron state probe port (for VCD / logic analyzer / USB-HS telemetry)
  input  wire [3:0]         dbg_nrn_sel,
  output wire signed [15:0] dbg_v_q14,
  output wire signed [15:0] dbg_psi_q14,
  output wire signed [15:0] dbg_eps_q14,
  output wire signed [15:0] dbg_act_q14,
  output wire signed [15:0] dbg_apical_q14
);

  localparam [3:0] ST_IDLE            = 4'd0;
  localparam [3:0] ST_SWEEP_FWD_HID   = 4'd1;
  localparam [3:0] ST_LIF_HID         = 4'd2;
  localparam [3:0] ST_SWEEP_FWD_OUT   = 4'd3;
  localparam [3:0] ST_LIF_OUT         = 4'd4;
  localparam [3:0] ST_SWEEP_ETRACE    = 4'd5;
  localparam [3:0] ST_CRED            = 4'd6;
  localparam [3:0] ST_SWEEP_LEARN_OUT = 4'd7;
  localparam [3:0] ST_LATCH_APICAL    = 4'd8;
  localparam [3:0] ST_SWEEP_LEARN_HID = 4'd9;
  localparam [3:0] ST_SWEEP_CLEAR     = 4'd10;
  localparam [3:0] ST_DONE            = 4'd11;

  (* fsm_encoding = "none" *) reg [3:0] state;

  // Canonical single-write / synchronous-read DP16KD Block RAM (512 x 48 -> 2 DP16KD)
  reg [47:0] syn_mem [0:MAX_SYNAPSES-1];
  reg [47:0] syn_rdata;

  // Per-neuron Q2.14 state & associative i32 somatic/apical accumulators (16 neurons)
  reg signed [15:0] v_arr      [0:15];
  reg signed [15:0] refrac_arr [0:15];
  reg signed [15:0] psi_arr    [0:15];
  reg signed [15:0] eps_arr    [0:15];
  reg signed [15:0] act_arr    [0:15];
  reg signed [15:0] apical_arr [0:15];
  reg signed [31:0] acc_i      [0:15];
  reg signed [31:0] acc_apical [0:15];
  reg [15:0]        spike_vec;

  // Latched command parameters
  reg signed [15:0] lat_exp0;
  reg signed [15:0] lat_exp1;
  reg               lat_choice;
  reg signed [15:0] lat_reward;
  reg signed [15:0] lat_reward_scaled;
  reg signed [15:0] lat_err0;
  reg signed [15:0] lat_err1;
  reg signed [15:0] lat_eta_teach;
  reg signed [15:0] prev_out_mean;

  // 4-stage BRAM -> MuxReg -> DSP/SEL -> Writeback sweep pipeline
  reg [ADDR_BITS:0]   sweep_idx;
  reg [ADDR_BITS:0]   sweep_end;
  reg                 pipe_v1;
  reg [ADDR_BITS-1:0] pipe_addr1;
  reg                 pipe_v1b;
  reg [ADDR_BITS-1:0] pipe_addr1b;
  reg [15:0]          pipe_meta1b;
  reg [15:0]          pipe_w1b;
  reg                 pipe_v2;
  reg [ADDR_BITS-1:0] pipe_addr2;
  reg [15:0]          pipe_meta2;
  reg [15:0]          pipe_w2;

  // Registered Stage-1b inputs to u_syn_eprop (isolates DP16KD & 16:1 muxes from MULT18X18D)
  reg signed [15:0] s1b_w;
  reg signed [15:0] s1b_etrace;
  reg signed [15:0] s1b_sign_inh;
  reg signed [15:0] s1b_is_out;
  reg signed [15:0] s1b_spike_q14;
  reg signed [15:0] s1b_eps_q14;
  reg signed [15:0] s1b_psi_q14;
  reg signed [15:0] s1b_cred_q14;
  reg signed [15:0] s1b_learn_q14;

  // 3-stage MuxReg -> LIF/SEL -> Writeback neuron pipeline
  reg [4:0]         nrn_idx;
  reg [4:0]         nrn_end;
  reg               nrn_st1_valid;
  reg [3:0]         nrn_st1_idx;
  reg               nrn_wb_valid;
  reg [3:0]         nrn_wb_idx;
  reg signed [15:0] lif_in_v_r;
  reg signed [15:0] lif_in_isyn_r;
  reg signed [15:0] lif_in_ref_r;
  reg signed [15:0] lif_in_eps_r;
  reg signed [15:0] lif_in_act_r;
  reg signed [15:0] lif_in_mean_r;

  // Registered inputs to u_readout_credit
  reg [1:0]         cred_step;
  reg signed [15:0] crd_in_act_r;
  reg signed [15:0] crd_in_dir_r;
  reg signed [15:0] crd_in_err_r;

  wire [4:0] out0_full = cfg_n_in + cfg_n_hid;
  wire [3:0] out0_idx  = out0_full[3:0];
  wire [3:0] out1_idx  = out0_idx + 4'd1;

  assign spike_mask     = spike_vec;
  assign alert_anomaly  = (out_count1 > out_count0);
  assign cfg_rdata      = syn_rdata;
  assign dbg_v_q14      = v_arr[dbg_nrn_sel];
  assign dbg_psi_q14    = psi_arr[dbg_nrn_sel];
  assign dbg_eps_q14    = eps_arr[dbg_nrn_sel];
  assign dbg_act_q14    = act_arr[dbg_nrn_sel];
  assign dbg_apical_q14 = apical_arr[dbg_nrn_sel];

  wire in_sweep_state = (state == ST_SWEEP_FWD_HID)   ||
                        (state == ST_SWEEP_FWD_OUT)   ||
                        (state == ST_SWEEP_ETRACE)    ||
                        (state == ST_SWEEP_LEARN_OUT) ||
                        (state == ST_SWEEP_LEARN_HID) ||
                        (state == ST_SWEEP_CLEAR);

  wire sweep_has_more = in_sweep_state && (sweep_idx < sweep_end);
  wire is_learn_sweep = (state == ST_SWEEP_LEARN_OUT) || (state == ST_SWEEP_LEARN_HID);
  wire is_wb_sweep    = (state == ST_SWEEP_ETRACE)    ||
                        (state == ST_SWEEP_LEARN_OUT) ||
                        (state == ST_SWEEP_LEARN_HID) ||
                        (state == ST_SWEEP_CLEAR);

  wire signed [15:0] syn_r_i_contrib;
  wire signed [15:0] syn_r_apical_fb;
  wire signed [15:0] syn_r_e_next;
  wire signed [15:0] syn_r_w_next;

  wire                 host_we    = (state == ST_IDLE) && cfg_we;
  wire                 core_we    = is_wb_sweep && pipe_v2;
  wire                 mem_we     = host_we || core_we;
  wire [ADDR_BITS-1:0] mem_waddr  = host_we ? cfg_addr : pipe_addr2;
  wire [47:0]          core_wdata = (state == ST_SWEEP_CLEAR)  ? {pipe_meta2, pipe_w2, 16'd0} :
                                    (state == ST_SWEEP_ETRACE) ? {pipe_meta2, pipe_w2, syn_r_e_next[15:0]} :
                                                                 {pipe_meta2, syn_r_w_next[15:0], syn_r_e_next[15:0]};
  wire [47:0]          mem_wdata  = host_we ? cfg_wdata : core_wdata;
  wire [ADDR_BITS-1:0] mem_raddr  = ((state == ST_IDLE) && cfg_re) ? cfg_addr : sweep_idx[ADDR_BITS-1:0];

  always @(posedge clk) begin
    if (mem_we) begin
      syn_mem[mem_waddr] <= mem_wdata;
    end
    syn_rdata <= syn_mem[mem_raddr];
  end

  // Stage-1 combinational decode (registered into s1b_* before entering u_syn_eprop)
  wire [3:0]         s1_src       = syn_rdata[35:32];
  wire [3:0]         s1_dst       = syn_rdata[39:36];
  wire               s1_is_out    = syn_rdata[44];
  wire               s1_sign_inh  = syn_rdata[45];
  wire signed [15:0] s1_w         = $signed(syn_rdata[31:16]);
  wire signed [15:0] s1_etrace    = $signed(syn_rdata[15:0]);
  wire signed [15:0] s1_spike_q14 = spike_vec[s1_src] ? 16'sd16384 : 16'sd0;
  wire signed [15:0] s1_eps_q14   = eps_arr[s1_src];
  wire signed [15:0] s1_psi_q14   = psi_arr[s1_dst];
  wire signed [15:0] s1_cred_out  = (s1_dst == out0_idx) ? L0_credit_q14 : L1_credit_q14;
  wire signed [15:0] s1_cred_q14  = (state == ST_SWEEP_LEARN_OUT) ? s1_cred_out :
                                    (state == ST_SWEEP_LEARN_HID) ? apical_arr[s1_dst] :
                                    16'sd0;

  abnn_synapse_eprop_q14 u_syn_eprop (
    .clk            (clk),
    .rst            (rst),
    .in_w           (s1b_w),
    .in_etrace      (s1b_etrace),
    .in_w_bal       (cfg_w_bal),
    .in_sign_inh    (s1b_sign_inh),
    .in_spike_pre   (s1b_spike_q14),
    .in_eps_pre     (s1b_eps_q14),
    .in_psi_post    (s1b_psi_q14),
    .in_credit_post (s1b_cred_q14),
    .in_learn_en    (s1b_learn_q14),
    .in_is_out      (s1b_is_out),
    .r_y__0         (syn_r_i_contrib),
    .r_y__1         (syn_r_apical_fb),
    .r_y__2         (syn_r_e_next),
    .r_y__3         (syn_r_w_next)
  );

  wire [3:0] s2_src = pipe_meta2[3:0];
  wire [3:0] s2_dst = pipe_meta2[7:4];

  // Neuron Stage-1 mux + clamp (registered into lif_in_*_r before entering u_lif_eprop)
  wire [3:0]         cur_nrn      = nrn_idx[3:0];
  wire               is_out_lif   = (state == ST_LIF_OUT);
  wire signed [15:0] cur_out_exp  = (cur_nrn == out0_idx) ? lat_exp0 : lat_exp1;
  wire signed [31:0] cur_bias_32  = is_out_lif ?
    ({{16{cfg_bias_out[15]}}, cfg_bias_out} + {{16{cur_out_exp[15]}}, cur_out_exp}) :
    {{16{cfg_bias_hid[15]}}, cfg_bias_hid};
  wire signed [31:0] cur_drive_32 = (acc_i[cur_nrn] <<< 1) + cur_bias_32;
  wire signed [15:0] cur_isyn_q14 = (cur_drive_32 < -32'sd20480) ? -16'sd20480 :
                                    (cur_drive_32 >  32'sd20480) ?  16'sd20480 :
                                    cur_drive_32[15:0];

  wire signed [15:0] lif_r_v;
  wire signed [15:0] lif_r_fired;
  wire signed [15:0] lif_r_refrac;
  wire signed [15:0] lif_r_psi;
  wire signed [15:0] lif_r_eps;
  wire signed [15:0] lif_r_act;

  abnn_lif_eprop_q14 u_lif_eprop (
    .clk          (clk),
    .rst          (rst),
    .in_v         (lif_in_v_r),
    .in_i_syn     (lif_in_isyn_r),
    .in_refrac    (lif_in_ref_r),
    .in_eps_prev  (lif_in_eps_r),
    .in_act_prev  (lif_in_act_r),
    .in_v_th      (cfg_v_th),
    .in_inst_mean (lif_in_mean_r),
    .r_y__0       (lif_r_v),
    .r_y__1       (lif_r_fired),
    .r_y__2       (lif_r_refrac),
    .r_y__3       (lif_r_psi),
    .r_y__4       (lif_r_eps),
    .r_y__5       (lif_r_act)
  );

  // Scaled reward product (1 MULT18X18D, registered before u_readout_credit)
  wire signed [31:0] rew_prod_32 = $signed(lat_reward) * $signed(cfg_eta_rew);
  wire signed [31:0] rew_rnd_32  = rew_prod_32 + 32'sd8192;
  wire signed [15:0] rew_scaled_w = rew_rnd_32 >>> 14;
  wire signed [15:0] crd_r_y;

  abnn_readout_credit_q14 u_readout_credit (
    .clk              (clk),
    .rst              (rst),
    .in_act_trace     (crd_in_act_r),
    .in_choice_dir    (crd_in_dir_r),
    .in_reward_scaled (lat_reward_scaled),
    .in_err_teach     (crd_in_err_r),
    .in_eta_teach     (lat_eta_teach),
    .r_y              (crd_r_y)
  );

  // Precomputed afferent shift-decay EPSP & clamped apical feedback wires (0 DSPs)
  wire signed [15:0] aff_eps_next [0:15];
  wire signed [15:0] apical_clamped [0:15];
  genvar g;
  generate
    for (g = 0; g < 16; g = g + 1) begin : gen_vec_helpers
      wire signed [15:0] ep_dec = (eps_arr[g] + 16'sd2) >>> 2;
      assign aff_eps_next[g] = (eps_arr[g] - ep_dec) + (cmd_aff_spikes[g] ? 16'sd4096 : 16'sd0);

      wire signed [31:0] ap_sh = acc_apical[g] <<< 2;
      assign apical_clamped[g] = (ap_sh < -32'sd16384) ? -16'sd16384 :
                                 (ap_sh >  32'sd16384) ?  16'sd16384 :
                                 ap_sh[15:0];
    end
  endgenerate

  wire nrn_has_more = ((state == ST_LIF_HID) || (state == ST_LIF_OUT)) && (nrn_idx < nrn_end);

  integer k;
  always @(posedge clk) begin
    if (rst) begin
      state             <= ST_IDLE;
      busy              <= 1'b0;
      done              <= 1'b0;
      spike_vec         <= 16'd0;
      out_count0        <= 8'd0;
      out_count1        <= 8'd0;
      L0_credit_q14     <= 16'sd0;
      L1_credit_q14     <= 16'sd0;
      lat_exp0          <= 16'sd0;
      lat_exp1          <= 16'sd0;
      lat_choice        <= 1'b0;
      lat_reward        <= 16'sd0;
      lat_reward_scaled <= 16'sd0;
      lat_err0          <= 16'sd0;
      lat_err1          <= 16'sd0;
      lat_eta_teach     <= 16'sd0;
      prev_out_mean     <= 16'sd0;
      sweep_idx         <= {(ADDR_BITS+1){1'b0}};
      sweep_end         <= {(ADDR_BITS+1){1'b0}};
      pipe_v1           <= 1'b0;
      pipe_addr1        <= {ADDR_BITS{1'b0}};
      pipe_v1b          <= 1'b0;
      pipe_addr1b       <= {ADDR_BITS{1'b0}};
      pipe_meta1b       <= 16'd0;
      pipe_w1b          <= 16'd0;
      pipe_v2           <= 1'b0;
      pipe_addr2        <= {ADDR_BITS{1'b0}};
      pipe_meta2        <= 16'd0;
      pipe_w2           <= 16'd0;
      s1b_w             <= 16'sd0;
      s1b_etrace        <= 16'sd0;
      s1b_sign_inh      <= 16'sd0;
      s1b_is_out        <= 16'sd0;
      s1b_spike_q14     <= 16'sd0;
      s1b_eps_q14       <= 16'sd0;
      s1b_psi_q14       <= 16'sd0;
      s1b_cred_q14      <= 16'sd0;
      s1b_learn_q14     <= 16'sd0;
      nrn_idx           <= 5'd0;
      nrn_end           <= 5'd0;
      nrn_st1_valid     <= 1'b0;
      nrn_st1_idx       <= 4'd0;
      nrn_wb_valid      <= 1'b0;
      nrn_wb_idx        <= 4'd0;
      lif_in_v_r        <= 16'sd0;
      lif_in_isyn_r     <= 16'sd0;
      lif_in_ref_r      <= 16'sd0;
      lif_in_eps_r      <= 16'sd0;
      lif_in_act_r      <= 16'sd0;
      lif_in_mean_r     <= 16'sd0;
      cred_step         <= 2'd0;
      crd_in_act_r      <= 16'sd0;
      crd_in_dir_r      <= 16'sd0;
      crd_in_err_r      <= 16'sd0;
      for (k = 0; k < 16; k = k + 1) begin
        v_arr[k]      <= 16'sd0;
        refrac_arr[k] <= 16'sd0;
        psi_arr[k]    <= 16'sd0;
        eps_arr[k]    <= 16'sd0;
        act_arr[k]    <= 16'sd0;
        apical_arr[k] <= 16'sd0;
        acc_i[k]      <= 32'sd0;
        acc_apical[k] <= 32'sd0;
      end
    end else begin
      done <= 1'b0;

      case (state)
        ST_IDLE: begin
          pipe_v1       <= 1'b0;
          pipe_v1b      <= 1'b0;
          pipe_v2       <= 1'b0;
          nrn_st1_valid <= 1'b0;
          nrn_wb_valid  <= 1'b0;
          if (cmd_valid) begin
            busy          <= 1'b1;
            lat_exp0      <= cmd_exp_out0;
            lat_exp1      <= cmd_exp_out1;
            lat_choice    <= cmd_choice_bit;
            lat_reward    <= cmd_reward_q14;
            lat_err0      <= cmd_err0_q14;
            lat_err1      <= cmd_err1_q14;
            lat_eta_teach <= cmd_eta_teach_q14;

            if (cmd_kind == 2'd0) begin
              spike_vec     <= 16'd0;
              out_count0    <= 8'd0;
              out_count1    <= 8'd0;
              L0_credit_q14 <= 16'sd0;
              L1_credit_q14 <= 16'sd0;
              for (k = 0; k < 16; k = k + 1) begin
                v_arr[k]      <= 16'sd0;
                refrac_arr[k] <= 16'sd0;
                psi_arr[k]    <= 16'sd0;
                eps_arr[k]    <= 16'sd0;
                act_arr[k]    <= 16'sd0;
                apical_arr[k] <= 16'sd0;
                acc_i[k]      <= 32'sd0;
                acc_apical[k] <= 32'sd0;
              end
              if (cmd_clear_etrace && (cfg_n_syn > 0)) begin
                sweep_idx <= {(ADDR_BITS+1){1'b0}};
                sweep_end <= cfg_n_syn;
                state     <= ST_SWEEP_CLEAR;
              end else begin
                state <= ST_DONE;
              end
            end else if (cmd_kind == 2'd1) begin
              prev_out_mean <= (spike_vec[out0_idx] ? 16'sd8192 : 16'sd0) +
                               (spike_vec[out1_idx] ? 16'sd8192 : 16'sd0);
              for (k = 0; k < 16; k = k + 1) begin
                acc_i[k] <= 32'sd0;
                if (k < cfg_n_in) begin
                  spike_vec[k] <= cmd_aff_spikes[k];
                  eps_arr[k]   <= aff_eps_next[k];
                end
              end
              sweep_idx <= {(ADDR_BITS+1){1'b0}};
              sweep_end <= cfg_n_hid_syn;
              state     <= ST_SWEEP_FWD_HID;
            end else if (cmd_kind == 2'd2) begin
              for (k = 0; k < 16; k = k + 1) begin
                acc_apical[k] <= 32'sd0;
              end
              cred_step <= 2'd0;
              state     <= ST_CRED;
            end else begin
              state <= ST_DONE;
            end
          end
        end

        ST_SWEEP_FWD_HID,
        ST_SWEEP_FWD_OUT,
        ST_SWEEP_ETRACE,
        ST_SWEEP_LEARN_OUT,
        ST_SWEEP_LEARN_HID,
        ST_SWEEP_CLEAR: begin
          if (sweep_has_more) begin
            pipe_v1    <= 1'b1;
            pipe_addr1 <= sweep_idx[ADDR_BITS-1:0];
            sweep_idx  <= sweep_idx + 1'b1;
          end else begin
            pipe_v1 <= 1'b0;
          end

          pipe_v1b      <= pipe_v1;
          pipe_addr1b   <= pipe_addr1;
          pipe_meta1b   <= syn_rdata[47:32];
          pipe_w1b      <= syn_rdata[31:16];
          s1b_w         <= s1_w;
          s1b_etrace    <= s1_etrace;
          s1b_sign_inh  <= s1_sign_inh ? 16'sd16384 : 16'sd0;
          s1b_is_out    <= s1_is_out ? 16'sd16384 : 16'sd0;
          s1b_spike_q14 <= s1_spike_q14;
          s1b_eps_q14   <= s1_eps_q14;
          s1b_psi_q14   <= s1_psi_q14;
          s1b_cred_q14  <= s1_cred_q14;
          s1b_learn_q14 <= is_learn_sweep ? 16'sd16384 : 16'sd0;

          pipe_v2    <= pipe_v1b;
          pipe_addr2 <= pipe_addr1b;
          pipe_meta2 <= pipe_meta1b;
          pipe_w2    <= pipe_w1b;

          if (pipe_v2) begin
            if ((state == ST_SWEEP_FWD_HID) || (state == ST_SWEEP_FWD_OUT)) begin
              acc_i[s2_dst] <= acc_i[s2_dst] + {{16{syn_r_i_contrib[15]}}, syn_r_i_contrib};
            end else if (state == ST_SWEEP_LEARN_OUT) begin
              acc_apical[s2_src] <= acc_apical[s2_src] + {{16{syn_r_apical_fb[15]}}, syn_r_apical_fb};
            end
          end

          if (!sweep_has_more && !pipe_v1 && !pipe_v1b && !pipe_v2) begin
            if (state == ST_SWEEP_FWD_HID) begin
              nrn_idx       <= cfg_n_in;
              nrn_end       <= cfg_n_in + cfg_n_hid;
              nrn_st1_valid <= 1'b0;
              nrn_wb_valid  <= 1'b0;
              state         <= ST_LIF_HID;
            end else if (state == ST_SWEEP_FWD_OUT) begin
              nrn_idx       <= cfg_n_in + cfg_n_hid;
              nrn_end       <= cfg_n_in + cfg_n_hid + cfg_n_out;
              nrn_st1_valid <= 1'b0;
              nrn_wb_valid  <= 1'b0;
              state         <= ST_LIF_OUT;
            end else if (state == ST_SWEEP_LEARN_OUT) begin
              state <= ST_LATCH_APICAL;
            end else begin
              state <= ST_DONE;
            end
          end
        end

        ST_LIF_HID,
        ST_LIF_OUT: begin
          if (nrn_has_more) begin
            nrn_st1_valid <= 1'b1;
            nrn_st1_idx   <= nrn_idx[3:0];
            nrn_idx       <= nrn_idx + 5'd1;
            lif_in_v_r    <= v_arr[cur_nrn];
            lif_in_isyn_r <= cur_isyn_q14;
            lif_in_ref_r  <= refrac_arr[cur_nrn];
            lif_in_eps_r  <= eps_arr[cur_nrn];
            lif_in_act_r  <= is_out_lif ? act_arr[cur_nrn] : 16'sd0;
            lif_in_mean_r <= is_out_lif ? prev_out_mean : 16'sd0;
          end else begin
            nrn_st1_valid <= 1'b0;
          end

          nrn_wb_valid <= nrn_st1_valid;
          nrn_wb_idx   <= nrn_st1_idx;

          if (nrn_wb_valid) begin
            v_arr[nrn_wb_idx]      <= lif_r_v;
            spike_vec[nrn_wb_idx]  <= (lif_r_fired > 16'sd0);
            refrac_arr[nrn_wb_idx] <= lif_r_refrac;
            psi_arr[nrn_wb_idx]    <= lif_r_psi;
            eps_arr[nrn_wb_idx]    <= lif_r_eps;
            if (state == ST_LIF_OUT) begin
              act_arr[nrn_wb_idx] <= lif_r_act;
              if (lif_r_fired > 16'sd0) begin
                if (nrn_wb_idx == out0_idx) out_count0 <= out_count0 + 8'd1;
                if (nrn_wb_idx == out1_idx) out_count1 <= out_count1 + 8'd1;
              end
            end
          end

          if (!nrn_has_more && !nrn_st1_valid && !nrn_wb_valid) begin
            if (state == ST_LIF_HID) begin
              sweep_idx <= cfg_n_hid_syn;
              sweep_end <= cfg_n_syn;
              pipe_v1   <= 1'b0;
              pipe_v1b  <= 1'b0;
              pipe_v2   <= 1'b0;
              state     <= ST_SWEEP_FWD_OUT;
            end else begin
              sweep_idx <= {(ADDR_BITS+1){1'b0}};
              sweep_end <= cfg_n_syn;
              pipe_v1   <= 1'b0;
              pipe_v1b  <= 1'b0;
              pipe_v2   <= 1'b0;
              state     <= ST_SWEEP_ETRACE;
            end
          end
        end

        ST_CRED: begin
          if (cred_step == 2'd0) begin
            lat_reward_scaled <= rew_scaled_w;
            crd_in_act_r      <= act_arr[out0_idx];
            crd_in_dir_r      <= lat_choice ? -16'sd16384 : 16'sd16384;
            crd_in_err_r      <= lat_err0;
            cred_step         <= 2'd1;
          end else if (cred_step == 2'd1) begin
            crd_in_act_r <= act_arr[out1_idx];
            crd_in_dir_r <= lat_choice ? 16'sd16384 : -16'sd16384;
            crd_in_err_r <= lat_err1;
            cred_step    <= 2'd2;
          end else if (cred_step == 2'd2) begin
            L0_credit_q14 <= crd_r_y;
            cred_step     <= 2'd3;
          end else begin
            L1_credit_q14 <= crd_r_y;
            sweep_idx     <= cfg_n_hid_syn;
            sweep_end     <= cfg_n_syn;
            pipe_v1       <= 1'b0;
            pipe_v1b      <= 1'b0;
            pipe_v2       <= 1'b0;
            state         <= ST_SWEEP_LEARN_OUT;
          end
        end

        ST_LATCH_APICAL: begin
          for (k = 0; k < 16; k = k + 1) begin
            apical_arr[k] <= cfg_scalar_mode ? lat_reward : apical_clamped[k];
          end
          sweep_idx <= {(ADDR_BITS+1){1'b0}};
          sweep_end <= cfg_n_hid_syn;
          pipe_v1   <= 1'b0;
          pipe_v1b  <= 1'b0;
          pipe_v2   <= 1'b0;
          state     <= ST_SWEEP_LEARN_HID;
        end

        ST_DONE: begin
          busy  <= 1'b0;
          done  <= 1'b1;
          state <= ST_IDLE;
        end

        default: begin
          state <= ST_IDLE;
        end
      endcase
    end
  end
endmodule
