// collatz.ec: steps[i] = number of Collatz steps from start[i] down to 1.
// Every lane loops a different number of times: a divergence stress test.
kernel void collatz(int* start, int* steps, int n) {
    int i = wgid() * ntid() + tid();
    if (i < n) {
        int x = start[i];
        int count = 0;
        while (x > 1) {
            if (x & 1) {
                x = 3 * x + 1;
            } else {
                x = x >> 1;
            }
            count += 1;
        }
        steps[i] = count;
    }
}
