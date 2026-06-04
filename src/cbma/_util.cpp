#include "_util.hpp"


// Total score over the current assignment, Kahan-compensated in double for
// accuracy (per-pair gains are accumulated in float during the sweeps; the
// reported sum is recomputed here from scratch).
double get_total_sum(size_t n_cols) {
    double sum = 0.0;
    double c = 0.0;  // compensation

    for (size_t k = 0; k < n_cols; ++k) {
        const float* ar = data_columns->values[k];
        const int size = col_counts[k];
        for (int i = 0; i < size; ++i) {
            double y = (double)ar[i] - c;
            double t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
    }
    return sum;
}
