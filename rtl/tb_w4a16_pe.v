//============================================================================
// tb_w4a16_pe.v -- testbench for the W4A16 processing element.
//
// Drives vectors generated from the project's own quantiser (gen_vectors.py)
// and checks the accumulator against the expected integer result. Validating
// against the same packing the CUDA kernels consume means a format mismatch
// between hardware and software cannot hide.
//
//   iverilog -g2012 -o tb.vvp rtl/tb_w4a16_pe.v rtl/w4a16_pe.v && vvp tb.vvp
//============================================================================

`timescale 1ns/1ps
`default_nettype none

module tb_w4a16_pe;

    localparam integer ACT_W  = 16;
    localparam integer ACC_W  = 32;
    localparam integer LANES  = 8;
    localparam integer NVEC   = 64;
    localparam integer LATENCY = 4;   // pipeline depth

    reg clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;             // 100 MHz testbench clock

    reg                     in_valid = 1'b0, in_clear = 1'b0;
    reg  [31:0]             in_packed = 32'd0;
    reg  [3:0]              in_zero   = 4'd0;
    reg  [LANES*ACT_W-1:0]  in_act    = {LANES*ACT_W{1'b0}};

    wire                    out_valid;
    wire signed [ACC_W-1:0] out_acc;

    w4a16_pe #(.ACT_W(ACT_W), .ACC_W(ACC_W), .LANES(LANES)) dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_packed(in_packed), .in_zero(in_zero),
        .in_act(in_act), .in_clear(in_clear),
        .out_valid(out_valid), .out_acc(out_acc)
    );

    // Stimulus, parsed from vectors.hex
    reg [31:0] v_packed   [0:NVEC-1];
    reg [3:0]  v_zero     [0:NVEC-1];
    reg [15:0] v_act      [0:NVEC*LANES-1];
    reg        v_clear    [0:NVEC-1];
    reg [31:0] v_expected [0:NVEC-1];

    integer fd, rc, i, j, errors, checked;
    reg [31:0] tmp_packed, tmp_exp;
    reg [3:0]  tmp_zero;
    reg [15:0] tmp_act;
    integer    tmp_clear;

    initial begin
        errors  = 0;
        checked = 0;

        fd = $fopen("rtl/vectors.hex", "r");
        if (fd == 0) begin
            $display("FATAL: cannot open rtl/vectors.hex -- run gen_vectors.py first");
            $finish;
        end
        for (i = 0; i < NVEC; i = i + 1) begin
            rc = $fscanf(fd, "%h %h", tmp_packed, tmp_zero);
            v_packed[i] = tmp_packed;
            v_zero[i]   = tmp_zero;
            for (j = 0; j < LANES; j = j + 1) begin
                rc = $fscanf(fd, "%h", tmp_act);
                v_act[i*LANES + j] = tmp_act;
            end
            rc = $fscanf(fd, "%d %h", tmp_clear, tmp_exp);
            v_clear[i]    = tmp_clear[0];
            v_expected[i] = tmp_exp;
        end
        $fclose(fd);
        $display("loaded %0d vectors", NVEC);

        // reset
        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // stream one word per cycle, fully pipelined -- no bubbles
        for (i = 0; i < NVEC; i = i + 1) begin
            @(negedge clk);
            in_valid  = 1'b1;
            in_packed = v_packed[i];
            in_zero   = v_zero[i];
            in_clear  = v_clear[i];
            for (j = 0; j < LANES; j = j + 1)
                in_act[ACT_W*j +: ACT_W] = v_act[i*LANES + j];
        end
        @(negedge clk);
        in_valid = 1'b0;

        repeat (LATENCY + 4) @(posedge clk);

        if (checked != NVEC)
            $display("WARNING: checked %0d of %0d outputs", checked, NVEC);
        if (errors == 0)
            $display("PASS  %0d/%0d cycles match the software quantiser exactly",
                     checked, NVEC);
        else
            $display("FAIL  %0d mismatches", errors);
        $finish;
    end

    // Check every valid output against the expected accumulator.
    integer out_idx = 0;
    always @(posedge clk) begin
        if (rst_n && out_valid) begin
            if (out_idx < NVEC) begin
                checked = checked + 1;
                if (out_acc !== $signed(v_expected[out_idx])) begin
                    errors = errors + 1;
                    if (errors <= 5)
                        $display("  MISMATCH cycle %0d: got %0d expected %0d",
                                 out_idx, out_acc, $signed(v_expected[out_idx]));
                end
                out_idx = out_idx + 1;
            end
        end
    end

    initial begin
        $dumpfile("rtl/tb_w4a16_pe.vcd");
        $dumpvars(0, tb_w4a16_pe);
        #100000 $display("TIMEOUT"); $finish;
    end

endmodule

`default_nettype wire
