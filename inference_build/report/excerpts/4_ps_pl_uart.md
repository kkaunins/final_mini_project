# Code excerpts: PS program, PS-PL transfers and UART

C program on the ARM core.

## Reading one sample from the PL

The flag word is read before and after the data. If it changed, the sample is read again.

Source: [`firmware/inference_main.c`, lines 383-395](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/firmware/inference_main.c#L383-L395)

```c
uint32_t info = Xil_In32(REG_INFO);
if ((info & 1u) == last_flag) continue;
uint32_t w[3], ts, i1, i2;
do {
    i1 = Xil_In32(REG_INFO);
    w[0] = Xil_In32(REG_W0); w[1] = Xil_In32(REG_W1); w[2] = Xil_In32(REG_W2);
    ts = Xil_In32(REG_TS);
    i2 = Xil_In32(REG_INFO);
} while (i1 != i2);
last_flag = i1 & 1u;
if (i1 == 0u && ts == 0u) { count = 0; continue; }       /* PL reset */
const uint32_t tag = (i1 >> 2) & 3u;
if (tag != set) continue;                                /* mux still switching */
```

## Window normalisation

Subtracts the window mean and scales to int8 with a fixed-point factor.

Source: [`firmware/inference_main.c`, lines 149-161](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/firmware/inference_main.c#L149-L161)

```c
static void normalise(const int16_t w[WIN][NCH], int set, int8_t q[WIN][NCH])
{
    for (int c = 0; c < NCH; c++) {
        int32_t sum = 0;
        for (int t = 0; t < WIN; t++) sum += w[t][c];
        const int32_t mean = (sum + WIN / 2) >> WIN_LOG2;
        const int32_t k = NORM_MULT[set][c];
        for (int t = 0; t < WIN; t++) {
            int32_t v = ((w[t][c] - mean) * k + 32768) >> 16;
            q[t][c] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
        }
    }
}
```

## Writing a window and running an accelerator

AXI4-Lite: write 384 words and the weight set, set the start bit, poll the done bit.

Source: [`firmware/inference_main.c`, lines 247-258](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/firmware/inference_main.c#L247-L258)

```c
static void accel_load(uint32_t base, const int8_t q[WIN][NCH], uint32_t set)
{
    const uint32_t *w = (const uint32_t *)(const void *)q;
    for (int i = 0; i < NWORDS; i++) Xil_Out32(base + A_X + 4 * i, w[i]);
    Xil_Out32(base + A_WSEL, set);
}

static void accel_run(uint32_t base)
{
    Xil_Out32(base + AP_CTRL, 1);
    while (!(Xil_In32(base + AP_CTRL) & 0x2)) { }
}
```

## Packet checksum

Sum of all bytes after the two header bytes, modulo 256.

Source: [`firmware/inference_main.c`, lines 140-146](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/firmware/inference_main.c#L140-L146)

```c
static void finish_and_send(uint8_t *p, int n)
{
    uint8_t s = 0;
    for (int i = 2; i < n - 1; i++) s += p[i];
    p[n - 1] = s;
    send(p, n);
}
```

## Rejecting a damaged replay frame

A timeout, an invalid weight set or a wrong checksum gives an error packet instead of a result.

Source: [`firmware/inference_main.c`, lines 324-341](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/firmware/inference_main.c#L324-L341)

```c
int ok = set >= 0 && set <= 2 && lo >= 0 && hi >= 0;
for (int i = 0; ok && i < WIN * NCH * 2; i++) {
    int c = rx_byte_timeout(tmo);
    if (c < 0) ok = 0;
    b[i] = (uint8_t)c;
    sum += (uint8_t)c;
}
if (ok) {
    int c = rx_byte_timeout(tmo);
    ok = c >= 0 && (uint8_t)c == sum;
}
if (!ok) {
    uint8_t e[6] = {0xA5, 0x5A, 0x12, 0, 0, 0};
    put16(e + 3, id);
    finish_and_send(e, 6);
    return;
}
classify(0x11, id, set);
```
