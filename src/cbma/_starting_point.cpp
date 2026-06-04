#include <algorithm>
#include <cfloat>
#include "_util.hpp"


// Per-row "decisiveness": max + (max - second_max). Rows whose best choice is
// clearly better than their runner-up are placed first. (Same heuristic as the
// SBMA starting point.)
static void calculate_row_scores(const float* mat, float* scores,
                                 size_t n_rows, size_t n_cols) {
    for (size_t r = 0; r < n_rows; r++) {
        const float* row = mat + r * n_cols;
        float max_val = row[0];
        float second_max = -FLT_MAX;
        for (size_t c = 1; c < n_cols; c++) {
            if (row[c] > max_val) {
                second_max = max_val;
                max_val = row[c];
            } else if (row[c] > second_max) {
                second_max = row[c];
            }
        }
        if (second_max == -FLT_MAX) {
            second_max = max_val;
        }
        scores[r] = max_val + (max_val - second_max);
    }
}


bool get_feasible_starting_point(
    const float* mat,
    const int* ar_min,
    const int* ar_max,
    size_t* assign,
    size_t n_rows,
    size_t n_cols
) {
    int n_cols_32 = (int)n_cols;

    float* row_scores = (float*)malloc(n_rows * sizeof(float));
    size_t* order = (size_t*)malloc(n_rows * sizeof(size_t));
    int* remaining = (int*)malloc(n_cols * sizeof(int));
    int* counts = (int*)calloc(n_cols, sizeof(int));

    if (!row_scores || !order || !remaining || !counts) {
        free(row_scores);
        free(order);
        free(remaining);
        free(counts);
        return false;
    }

    calculate_row_scores(mat, row_scores, n_rows, n_cols);

    for (size_t r = 0; r < n_rows; r++) order[r] = r;
    std::sort(order, order + n_rows, [&](size_t x, size_t y) {
        float sx = row_scores[x], sy = row_scores[y];
        return sx > sy || (sx == sy && x < y);  // descending, deterministic
    });

    memcpy(remaining, ar_max, n_cols * sizeof(int));

    // Greedy fill respecting the upper bounds. Total remaining capacity stays
    // positive until every row is placed (sum(ar_max) >= n_rows), so a column
    // is always available.
    for (size_t i = 0; i < n_rows; i++) {
        size_t r = order[i];
        const float* row = mat + r * n_cols;
        int best_col = -1;
        float best_val = -FLT_MAX;
        for (int c = 0; c < n_cols_32; c++) {
            if (remaining[c] > 0 && row[c] > best_val) {
                best_val = row[c];
                best_col = c;
            }
        }
        assign[r] = (size_t)best_col;
        remaining[best_col]--;
        counts[best_col]++;
    }

    // Repair lower bounds: pull the cheapest-to-move row into each deficient
    // column from a column that is strictly above its own minimum. Each step
    // reduces the total deficit by one, so this runs at most sum(ar_min) times.
    for (;;) {
        int deficient = -1;
        for (int c = 0; c < n_cols_32; c++) {
            if (counts[c] < ar_min[c]) { deficient = c; break; }
        }
        if (deficient == -1) break;

        size_t best_r = 0;
        float best_loss = FLT_MAX;
        bool found = false;
        for (size_t r = 0; r < n_rows; r++) {
            int d = (int)assign[r];
            if (counts[d] > ar_min[d]) {
                float loss = mat[r * n_cols + d] - mat[r * n_cols + deficient];
                if (loss < best_loss) {
                    best_loss = loss;
                    best_r = r;
                    found = true;
                }
            }
        }
        if (!found) break;  // should not happen for a feasible instance

        counts[assign[best_r]]--;
        assign[best_r] = (size_t)deficient;
        counts[deficient]++;
    }

    free(row_scores);
    free(order);
    free(remaining);
    free(counts);
    return true;
}
