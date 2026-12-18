// vadd.ec: C[i] = A[i] + B[i], the same kernel as vadd.s, in Ember-C
kernel void vadd(float* a, float* b, float* c, int n) {
    int i = wgid() * ntid() + tid();
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
