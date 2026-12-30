# Code excerpts: CNN accelerator

Written in Vitis HLS; gives the same integers as the Python reference `cnn_int_ref()`.

## Convolution layer

Reads one input value per clock and multiplies it with the weights of all output channels in parallel. Rounding, shift and ReLU clipping to 0..127 follow.

Source: [`hls/cnn/cnn.cpp`, lines 21-52](https://github.com/kkaunins/final_project/blob/bd970902969d5d07d855cf62e5fc8ba33da20fe2/inference_build/hls/cnn/cnn.cpp#L21-L52)

```cpp
template <int CIN, int COUT, int K, int S, int P, int TIN, int TOUT>
static void conv(const i8 in[CIN][TIN], i8 out[COUT][TOUT],
                 const i8 w[CNN_NSETS][COUT][CIN][K], const int b[CNN_NSETS][COUT],
                 const unsigned char sh[CNN_NSETS], int set)
{
    const int shift = sh[set];
    const int rnd = 1 << (shift - 1);
T:  for (int t = 0; t < TOUT; t++) {
        int acc[COUT];
#pragma HLS ARRAY_PARTITION variable=acc complete
        for (int co = 0; co < COUT; co++) {
#pragma HLS UNROLL
            acc[co] = b[set][co];
        }
CI:     for (int ci = 0; ci < CIN; ci++) {
KK:         for (int j = 0; j < K; j++) {
#pragma HLS PIPELINE II=1
                const int idx = t * S + j - P;
                const i8 v = (idx >= 0 && idx < TIN) ? in[ci][idx] : i8(0);
                for (int co = 0; co < COUT; co++) {
#pragma HLS UNROLL
                    acc[co] += (int)v * (int)w[set][co][ci][j];
                }
            }
        }
        for (int co = 0; co < COUT; co++) {
#pragma HLS UNROLL
            int r = (acc[co] + rnd) >> shift;
            out[co][t] = (i8)(r < 0 ? 0 : (r > 127 ? 127 : r));
        }
    }
}
```
