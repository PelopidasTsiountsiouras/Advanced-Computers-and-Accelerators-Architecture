#define MAX_DIM_EXP 9
#define MAX_HEIGHT (1 << MAX_DIM_EXP)
#define MAX_WIDTH  (1 << MAX_DIM_EXP)
#define MIN_DIM    2

extern "C" {
void vadd(const int *A,
          int *C,
          int height,
          int width) {
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=A bundle=control
#pragma HLS INTERFACE s_axilite port=C bundle=control
#pragma HLS INTERFACE s_axilite port=height bundle=control
#pragma HLS INTERFACE s_axilite port=width bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    int row_buffer[MAX_WIDTH];
    int out_buffer[MAX_WIDTH];

#pragma HLS ARRAY_PARTITION variable=row_buffer type=cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=out_buffer type=cyclic factor=8 dim=1

    for (int i = 0; i < height; i++) {
#pragma HLS LOOP_TRIPCOUNT min=MIN_DIM max=MAX_HEIGHT
        int row_min = 255;
        int row_max = 0;

        // 1. Read row i from global memory ONCE into local buffer and find min/max
        for (int j = 0; j < width; j++) {
#pragma HLS LOOP_TRIPCOUNT min=MIN_DIM max=MAX_WIDTH
#pragma HLS PIPELINE II=1
            int val = A[i * width + j];
            row_buffer[j] = val;
            if (val > row_max) {
                row_max = val;
            }
            if (val < row_min) {
                row_min = val;
            }
        }

        // 2. Compute range R and scale factor S for the entire row
        unsigned int R = (unsigned int)(row_max - row_min);
        unsigned int S = 0;
        if (R > 0) {
            S = (255u << 16) / R;
        }

        // 3. Stretch pixels in local buffer
        if (R == 0) {
            for (int j = 0; j < width; j++) {
#pragma HLS LOOP_TRIPCOUNT min=MIN_DIM max=MAX_WIDTH
#pragma HLS PIPELINE II=1
                out_buffer[j] = row_buffer[j];
            }
        } else {
            for (int j = 0; j < width; j++) {
#pragma HLS LOOP_TRIPCOUNT min=MIN_DIM max=MAX_WIDTH
#pragma HLS PIPELINE II=1
                out_buffer[j] = (((row_buffer[j] - row_min) * (int)S) + (1 << 15)) >> 16;
            }
        }

        // 4. Write stretched row i back to global memory
        for (int j = 0; j < width; j++) {
#pragma HLS LOOP_TRIPCOUNT min=MIN_DIM max=MAX_WIDTH
#pragma HLS PIPELINE II=1
            C[i * width + j] = out_buffer[j];
        }
    }
}
}