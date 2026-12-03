`timescale 1ns/1ps

module tb_fir4;
    reg                clk;
    reg                rst_n;
    reg                valid_in;
    reg  signed [15:0] x_in;
    wire signed [31:0] y_out;

    fir_filter_4tap dut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),
        .x_in(x_in),
        .y_out(y_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    reg signed [15:0] d0, d1, d2, d3;
    reg signed [31:0] exp_y;
    integer i, errors;

    initial begin
        errors = 0;
        rst_n = 1'b0;
        valid_in = 1'b0;
        x_in = 16'sd0;
        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        for (i = 0; i < 20; i = i + 1) begin
            @(negedge clk);
            valid_in = 1'b1;
            x_in = (i * 17) - 50;
            exp_y = (d0 * 3) + (d1 * 5) + (d2 * 5) + (d3 * 3);
            @(posedge clk);
            #1;
            if (y_out !== exp_y) begin
                $display("FAIL step %0d got=%0d exp=%0d", i, y_out, exp_y);
                errors = errors + 1;
            end
            d3 = d2; d2 = d1; d1 = d0; d0 = x_in;
        end

        if (errors == 0) begin
            $display("PASS: fir_filter_4tap verified.");
            $finish;
        end else begin
            $fatal(1);
        end
    end
endmodule
