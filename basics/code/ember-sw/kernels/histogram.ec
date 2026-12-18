// histogram.ec: count how many values fall in each bin, with atomics.
// bins must have (mask + 1) entries, zeroed by the host; mask = 2^k - 1.
kernel void histogram(int* data, int n, int* bins, int mask) {
    int i = wgid() * ntid() + tid();
    if (i < n) {
        atomic_add(bins, data[i] & mask, 1);
    }
}
