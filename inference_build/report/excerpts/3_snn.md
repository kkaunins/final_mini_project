# Code excerpts: SNN accelerator

Written in Vitis HLS; gives the same integers as the Python reference `snn_int_ref()`.

## Delta encoder

Each channel has one positive and one negative spike line.

Source: [`hls/snn/snn.cpp`, lines 84-92](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/hls/snn/snn.cpp#L84-L92)

```cpp
        // 1. delta encoder
        int na = 0;
        for (int ch = 0; ch < 6; ch++) {
#pragma HLS UNROLL
            const int d = (int)xd[ch][st] - ref[ch];
            if (d >= SNN_THETA) { ref[ch] += SNN_THETA; act[na++] = ch; }
            else if (d <= -SNN_THETA) { ref[ch] -= SNN_THETA; act[na++] = ch + 6; }
        }
        cnt_in += na;
```

## Leak, input spikes and recurrent spikes

One spike per clock updates all 64 membrane potentials, so the time grows with the number of spikes.

Source: [`hls/snn/snn.cpp`, lines 94-117](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/hls/snn/snn.cpp#L94-L117)

```cpp
        // 2. leak
        for (int h = 0; h < H; h++) {
#pragma HLS UNROLL
            v[h] -= v[h] >> SNN_L1;
        }
        // 3. input and recurrent spikes, one per clock
IN:     for (int a = 0; a < na; a++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=12
            const int i = act[a];
            for (int h = 0; h < H; h++) {
#pragma HLS UNROLL
                v[h] += (int)SW1[set][h][i];
            }
        }
REC:    for (int a = 0; a < nprev; a++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=64
            const int j = prev[a];
            for (int h = 0; h < H; h++) {
#pragma HLS UNROLL
                v[h] += (int)SWR[set][h][j];
            }
        }
```

## Threshold, reset by subtraction and spike list

Only neurons that spiked are put in the list for the next step.

Source: [`hls/snn/snn.cpp`, lines 118-131](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/hls/snn/snn.cpp#L118-L131)

```cpp
        // 4. threshold, reset by subtraction, spike list
        bool s[H];
#pragma HLS ARRAY_PARTITION variable=s complete
        for (int h = 0; h < H; h++) {
#pragma HLS UNROLL
            s[h] = v[h] >= th;
            if (s[h]) v[h] -= th;
        }
        int ns = 0;
LIST:   for (int h = 0; h < H; h++) {
#pragma HLS PIPELINE II=1
            if (s[h]) cur[ns++] = h;
        }
        cnt_hid += ns;
```

## Surrogate gradient used in training

The forward pass is a hard threshold; the backward pass uses a smooth replacement.

Source: [`python/models.py`, lines 133-145](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/python/models.py#L133-L145)

```python
class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + 10 * v.abs()) ** 2            # fast-sigmoid surrogate, slope 10


spike = SpikeFn.apply
```
