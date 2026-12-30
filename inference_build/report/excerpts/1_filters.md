# Code excerpts: FIR and IIR filters

Both filters use one multiplier for all six channels, so each clock computes one product.

## FIR: multiply-accumulate, rounding and clipping

One product per clock. The result is rounded, shifted back by the coefficient fraction bits and limited to int16.

Source: [`rtl/fir_filter.vhd`, lines 146-180](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/rtl/fir_filter.vhd#L146-L180)

```vhdl
when S_MAC =>
    -- One signed multiplication per clock. ACC_W was calculated
    -- from the sum of absolute coefficients plus the rounding bias.
    product := delay_line(ch, tap) * to_signed(COEFS(tap), COEF_W);
    acc <= acc + resize(product, ACC_W);
    if tap = N_TAPS-1 then
        tap <= 0;
        state <= S_STORE;
    else
        tap <= tap + 1;
    end if;

when S_STORE =>
    -- The last MAC is now in acc. Match the Python arithmetic:
    -- add half an LSB, shift right with sign extension, then clip.
    rounded := shift_right(acc + ROUND_BIAS, COEF_FRAC);
    if rounded > 32767 then
        y := to_signed(32767, 16);
        clip <= '1';
    elsif rounded < -32768 then
        y := to_signed(-32768, 16);
        clip <= '1';
    else
        y := resize(rounded, 16);
    end if;

    -- After six stores, gx is in bits 15..0 and az in bits 95..80.
    out_reg <= std_logic_vector(y) & out_reg(95 downto 16);
    acc <= (others => '0');
    if ch = 5 then
        state <= S_PUBLISH;
    else
        ch <= ch + 1;
        state <= S_MAC;
    end if;
```

## IIR: start in steady state

The first sample after a reset fills the whole filter state, so gravity does not cause a step at start-up.

Source: [`rtl/iir_filter.vhd`, lines 128-144](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/rtl/iir_filter.vhd#L128-L144)

```vhdl
when S_LOAD =>
    -- first sample after reset: start in steady state (no gravity step)
    if first = '1' then
        for c in 0 to 5 loop
            for s in 0 to N_SECTIONS-1 loop
                x1(c*N_SECTIONS+s) <= channel(in_reg, c);
                x2(c*N_SECTIONS+s) <= channel(in_reg, c);
                y1(c*N_SECTIONS+s) <= channel(in_reg, c);
                y2(c*N_SECTIONS+s) <= channel(in_reg, c);
            end loop;
        end loop;
        first <= '0';
    end if;
    ch <= 0; sec <= 0; term <= 0;
    cur <= channel(in_reg, 0);
    acc <= (others => '0');
    state <= S_MAC;
```

## IIR: biquad computation and state update

Five products per biquad. The internal format has 8 fraction bits and saturates instead of overflowing.

Source: [`rtl/iir_filter.vhd`, lines 146-177](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/rtl/iir_filter.vhd#L146-L177)

```vhdl
when S_MAC =>
    case term is
        when 0 => operand := cur;
        when 1 => operand := x1(idx);
        when 2 => operand := x2(idx);
        when 3 => operand := y1(idx);
        when 4 => operand := y2(idx);
    end case;
    acc <= acc + resize(to_signed(COEFS(sec)(term), COEF_W) * operand, ACC_W);
    if term = 4 then
        term <= 0;
        state <= S_STORE;
    else
        term <= term + 1;
    end if;

when S_STORE =>
    -- round, then saturate to SIG_W bits
    rounded := shift_right(acc + to_signed(2**(COEF_FRAC-1), ACC_W), COEF_FRAC);
    if rounded > 2**(SIG_W-1) - 1 then
        y := to_signed(2**(SIG_W-1) - 1, SIG_W);
        clip <= '1';
    elsif rounded < -(2**(SIG_W-1)) then
        y := to_signed(-(2**(SIG_W-1)), SIG_W);
        clip <= '1';
    else
        y := resize(rounded, SIG_W);
    end if;

    x2(idx) <= x1(idx);  x1(idx) <= cur;
    y2(idx) <= y1(idx);  y1(idx) <= y;
    acc <= (others => '0');
```
