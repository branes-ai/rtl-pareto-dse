`timescale 1ns/1ps

module tb_multiplier16;
    reg         clk;
    reg         rst_n;
    reg         valid_in;
    reg  [15:0] a;
    reg  [15:0] b;
    wire [31:0] product;
    wire        valid_out;

    multiplier_16x16 dut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),
        .a(a),
        .b(b),
        .product(product),
        .valid_out(valid_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer idx;
    integer errors;
    reg [31:0] expected;

    task automatic run_vec(input [15:0] va, input [15:0] vb);
        begin
            @(negedge clk);
            a = va;
            b = vb;
            valid_in = 1'b1;
            expected = va * vb;
            @(posedge clk);
            #1;
            if (valid_out !== 1'b1 || product !== expected) begin
                $display("FAIL a=%0d b=%0d got=%0d valid=%b expected=%0d", va, vb, product, valid_out, expected);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        errors = 0;
        rst_n = 1'b0;
        valid_in = 1'b0;
        a = 16'd0;
        b = 16'd0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        run_vec(16'd0, 16'd0);
        run_vec(16'd1, 16'd65535);
        run_vec(16'd65535, 16'd65535);
        run_vec(16'd1234, 16'd4321);
        run_vec(16'hAAAA, 16'h5555);

        for (idx = 0; idx < 32; idx = idx + 1) begin
            run_vec($urandom_range(0, 65535), $urandom_range(0, 65535));
        end

        @(negedge clk);
        valid_in = 1'b0;
        @(posedge clk);

        if (errors == 0) begin
            $display("PASS: all 37 multiplier_16x16 vectors verified.");
            $finish;
        end else begin
            $display("FAIL: %0d mismatches.", errors);
            $fatal(1);
        end
    end
endmodule
