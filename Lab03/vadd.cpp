#include <ap_int.h>

#define IH 6
#define IW 6
#define HEIGHT (1 << IH)
#define WIDTH (1 << IW)

#define DATAWIDTH 512
#define PIXEL_WIDTH 32
#define VECTOR_SIZE (DATAWIDTH / PIXEL_WIDTH) // 16 pixels of 32 bits per 512-bit word
#define WIDTH_IN16 (WIDTH / VECTOR_SIZE)      // 4 words of 512 bits per row when WIDTH=64

typedef ap_uint<DATAWIDTH> uint512_dt;
typedef ap_uint<PIXEL_WIDTH> pixel_dt;

extern "C" {
void vadd(const uint512_dt *A,
          uint512_dt *C) {
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem1
#pragma HLS INTERFACE s_axilite port=A bundle=control
#pragma HLS INTERFACE s_axilite port=C bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    pixel_dt row_buffer[WIDTH];
    pixel_dt out_buffer[WIDTH];

#pragma HLS ARRAY_PARTITION variable=row_buffer type=cyclic factor=16 dim=1
#pragma HLS ARRAY_PARTITION variable=out_buffer type=cyclic factor=16 dim=1

    for (int i = 0; i < HEIGHT; i++) {
#pragma HLS LOOP_TRIPCOUNT min=HEIGHT max=HEIGHT
        pixel_dt row_min = 255;
        pixel_dt row_max = 0;

        // 1. Read row i in 512-bit words (WIDTH/16 words per row) and find row_min / row_max
        for (int w = 0; w < WIDTH_IN16; w++) {
#pragma HLS LOOP_TRIPCOUNT min=WIDTH_IN16 max=WIDTH_IN16
#pragma HLS PIPELINE II=1
            uint512_dt word_in = A[i * WIDTH_IN16 + w];

            pixel_dt vec_min = 255;
            pixel_dt vec_max = 0;

            for (int v = 0; v < VECTOR_SIZE; v++) {
#pragma HLS UNROLL
                pixel_dt val = (pixel_dt)word_in.range((v + 1) * PIXEL_WIDTH - 1, v * PIXEL_WIDTH);
                int col = w * VECTOR_SIZE + v;
                row_buffer[col] = val;

                if (val > vec_max) {
                    vec_max = val;
                }
                if (val < vec_min) {
                    vec_min = val;
                }
            }

            if (vec_max > row_max) {
                row_max = vec_max;
            }
            if (vec_min < row_min) {
                row_min = vec_min;
            }
        }

        // 2. Compute range R and Q16 scale factor S for the entire row
        ap_uint<32> R = (ap_uint<32>)(row_max - row_min);
        ap_uint<32> S = 0;
        if (R > 0) {
            S = (ap_uint<32>)((255u << 16) / R);
        }

        // 3. Stretch pixels in local buffer (16 pixels per 512-bit word) and write row i to C
        for (int w = 0; w < WIDTH_IN16; w++) {
#pragma HLS LOOP_TRIPCOUNT min=WIDTH_IN16 max=WIDTH_IN16
#pragma HLS PIPELINE II=1
            uint512_dt word_out = 0;

            for (int v = 0; v < VECTOR_SIZE; v++) {
#pragma HLS UNROLL
                int col = w * VECTOR_SIZE + v;
                pixel_dt val = row_buffer[col];
                pixel_dt stretched;

                if (R == 0) {
                    stretched = val;
                } else {
                    ap_uint<32> diff = (ap_uint<32>)(val - row_min);
                    ap_uint<64> scaled = ((ap_uint<64>)diff * (ap_uint<64>)S + (1u << 15)) >> 16;
                    stretched = (pixel_dt)scaled;
                }

                out_buffer[col] = stretched;
                word_out.range((v + 1) * PIXEL_WIDTH - 1, v * PIXEL_WIDTH) = stretched;
            }

            C[i * WIDTH_IN16 + w] = word_out;
        }
    }
}
}
