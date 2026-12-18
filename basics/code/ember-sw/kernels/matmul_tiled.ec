// matmul_tiled.ec: C = A x B for n x n FP32 matrices (row-major), n a multiple of 8.
// One workgroup of 64 threads computes one 8 x 8 tile of C. Each step loads an
// 8 x 8 tile of A and of B into shared memory, so every element fetched from
// DRAM is used 8 times. Launch (n/8)^2 workgroups; tshift = log2(n / 8).
kernel void matmul_tiled(float* A, float* B, float* C, int n, int tshift) {
    shared float As[64];
    shared float Bs[64];
    int tx = tid() & 7;                       // column inside the tile
    int ty = tid() >> 3;                      // row inside the tile
    int row = (wgid() >> tshift) * 8 + ty;
    int col = (wgid() & ((1 << tshift) - 1)) * 8 + tx;
    float acc = 0.0;
    for (int t = 0; t < n; t += 8) {
        As[ty * 8 + tx] = A[row * n + t + tx];
        Bs[ty * 8 + tx] = B[(t + ty) * n + col];
        barrier();                            // tiles complete before anyone reads
        for (int k = 0; k < 8; k += 1) {
            acc = acc + As[ty * 8 + k] * Bs[k * 8 + tx];
        }
        barrier();                            // everyone done before the next load
    }
    C[row * n + col] = acc;
}
