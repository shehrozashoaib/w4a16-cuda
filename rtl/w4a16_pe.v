//============================================================================
// w4a16_pe.v -- W4A16 dequantise + multiply-accumulate processing element.
//
// This is the inner loop of the CUDA kernel, in hardware. It exists to answer
// the question the GPU study raised: the measured result was that a GPU cannot
// escape the memory roofline on W4A16 decode -- the binding constraint just
// migrates through DRAM, then the L1 pipe, then shared memory, then occupancy.
// So what does a datapath built for this workload look like instead?
//
// THE KEY ARCHITECTURAL POINT
// ---------------------------
// The CUDA kernel computes, per weight:
//
//     acc += (float(q) - z) * s * x
//
// That is a floating-point multiply by the scale `s` on EVERY weight. But `s`
// is constant across a quantisation group (G=128 weights), so:
//
//     SUM_k (q_k - z) * s * x_k   ==   s * SUM_k (q_k - z) * x_k
//
// Hardware can hoist `s` out of the inner loop entirely. What remains inside
// is small-signed-integer multiply-accumulate: (q - z) is 5-bit signed
// (range -15..+15), activations are 16-bit. One scale multiply per GROUP
// replaces one per WEIGHT -- a 128x reduction in scale multiplies.
//
// The GPU cannot easily do this: its loop structure and register budget push
// toward converting to float immediately. This is a genuine substrate
// advantage, not a coding trick.
//
// FORMAT NOTE
// -----------
// Activations are 16-bit fixed point rather than IEEE fp16. This is standard
// practice in inference accelerators -- the dynamic range within a layer is
// bounded, so a fixed-point representation costs no useful accuracy and avoids
// carrying an fp16 multiplier array. The "A16" precision is preserved.
//
// THROUGHPUT
// ----------
// One 32-bit packed word per cycle = 8 weights/cycle, fully pipelined.
// For comparison, the measured v2 CUDA kernel achieves ~5.9 weights/cycle/SM
// (45.1M weights in 68.7 us across 60 SMs at 1.85 GHz).
//============================================================================

`default_nettype none

module w4a16_pe #(
    parameter integer ACT_W  = 16,   // activation width (fixed point)
    parameter integer ACC_W  = 32,   // accumulator width
    parameter integer LANES  = 8     // weights unpacked per 32-bit word
)(
    input  wire                        clk,
    input  wire                        rst_n,

    input  wire                        in_valid,
    input  wire [31:0]                 in_packed,   // 8 x 4-bit weights
    input  wire [3:0]                  in_zero,     // group zero-point
    input  wire [LANES*ACT_W-1:0]      in_act,      // 8 activations
    input  wire                        in_clear,    // start a new accumulation

    output reg                         out_valid,
    output reg  signed [ACC_W-1:0]     out_acc      // s * out_acc = the result
);

    localparam integer Q_W    = 5;                    // signed (q - z): -15..15
    localparam integer PROD_W = Q_W + ACT_W;          // 21 bits
    localparam integer TREE_W = PROD_W + 3;           // + log2(8) headroom

    integer i;

    //------------------------------------------------------------------
    // Stage 1: unpack 8 nibbles and subtract the zero-point.
    // Unpacking is pure wiring -- it costs no logic at all, which is one of
    // the reasons 4-bit weights suit hardware. On the GPU the same operation
    // costs a shift and a mask per weight.
    //------------------------------------------------------------------
    reg signed [Q_W-1:0]   s1_q     [0:LANES-1];
    reg        [ACT_W-1:0] s1_act   [0:LANES-1];
    reg                    s1_valid, s1_clear;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_clear <= 1'b0;
            for (i = 0; i < LANES; i = i + 1) begin
                s1_q[i]   <= {Q_W{1'b0}};
                s1_act[i] <= {ACT_W{1'b0}};
            end
        end else begin
            s1_valid <= in_valid;
            s1_clear <= in_clear;
            for (i = 0; i < LANES; i = i + 1) begin
                // $signed({1'b0, nibble}) - $signed({1'b0, zero}) in 5 bits
                s1_q[i]   <= $signed({1'b0, in_packed[4*i +: 4]})
                           - $signed({1'b0, in_zero});
                s1_act[i] <= in_act[ACT_W*i +: ACT_W];
            end
        end
    end

    //------------------------------------------------------------------
    // Stage 2: 8 parallel multiplies. Each is 5-bit signed x 16-bit signed --
    // tiny compared with an fp16 multiplier, which is the whole point of
    // hoisting the scale out.
    //------------------------------------------------------------------
    reg signed [PROD_W-1:0] s2_prod [0:LANES-1];
    reg                     s2_valid, s2_clear;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0;
            s2_clear <= 1'b0;
            for (i = 0; i < LANES; i = i + 1)
                s2_prod[i] <= {PROD_W{1'b0}};
        end else begin
            s2_valid <= s1_valid;
            s2_clear <= s1_clear;
            for (i = 0; i < LANES; i = i + 1)
                s2_prod[i] <= s1_q[i] * $signed(s1_act[i]);
        end
    end

    //------------------------------------------------------------------
    // Stage 3: adder tree, 8 -> 1. Three levels, all in one pipeline stage;
    // if timing closure fails this is the first place to add a register.
    //------------------------------------------------------------------
    reg signed [TREE_W-1:0] s3_sum;
    reg                     s3_valid, s3_clear;

    // Built with a generate block rather than a loop inside always @(*).
    // Sharing the module-level loop variable `i` between a combinational block
    // and the sequential blocks makes synthesis infer a dependency cycle --
    // Yosys reported combinational loops through the ALU macrocells. Simulation
    // does not catch this, because a simulator evaluates the block in order.
    wire signed [TREE_W-1:0] tree_l1 [0:3];
    wire signed [TREE_W-1:0] tree_l2 [0:1];

    genvar gi;
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : g_tree_l1
            assign tree_l1[gi] = s2_prod[2*gi] + s2_prod[2*gi+1];
        end
        for (gi = 0; gi < 2; gi = gi + 1) begin : g_tree_l2
            assign tree_l2[gi] = tree_l1[2*gi] + tree_l1[2*gi+1];
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_sum   <= {TREE_W{1'b0}};
            s3_valid <= 1'b0;
            s3_clear <= 1'b0;
        end else begin
            s3_sum   <= tree_l2[0] + tree_l2[1];
            s3_valid <= s2_valid;
            s3_clear <= s2_clear;
        end
    end

    //------------------------------------------------------------------
    // Stage 4: accumulate across words. The host multiplies out_acc by the
    // group scale once, at the end -- not once per weight.
    //------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_acc   <= {ACC_W{1'b0}};
            out_valid <= 1'b0;
        end else begin
            out_valid <= s3_valid;
            if (s3_valid)
                out_acc <= (s3_clear ? {ACC_W{1'b0}} : out_acc)
                         + {{(ACC_W-TREE_W){s3_sum[TREE_W-1]}}, s3_sum};
        end
    end

endmodule

`default_nettype wire
