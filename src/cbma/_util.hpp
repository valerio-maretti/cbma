#ifndef CBMA_UTIL_HPP
#define CBMA_UTIL_HPP

/*
 * CBMA — Capacity-Based Multi-Assignment, C++ core.
 *
 * Design mirrors the SBMA solver: C-style code, manual malloc/free, no STL in
 * the hot arithmetic loops, global support buffers. The one deliberate
 * exception is `std::sort`, used only for the (less frequent) ordering steps —
 * it is robust against pathological inputs and not on the hottest path.
 *
 * Unlike SBMA, each column's size is variable inside [ar_min[j], ar_max[j]], so
 * we also track `col_counts` and size every per-column buffer to ar_max[j].
 */

#include <cstddef>
#include <cstdlib>
#include <cstring>
#define _USE_MATH_DEFINES
#include <cmath>

struct DataColumn {
    size_t** indexes;  // indexes[j]: row indices in column j (capacity ar_max[j])
    float**  values;   // values[j] : matching scores mat[row, j]
};

inline DataColumn* create_data_column(int n) {
    DataColumn* d = (DataColumn*)malloc(sizeof(DataColumn));
    if (!d) return nullptr;

    d->indexes = nullptr;
    d->values = nullptr;

    d->indexes = (size_t**)calloc(n, sizeof(size_t*));
    if (!d->indexes) {
        free(d);
        return nullptr;
    }

    d->values = (float**)calloc(n, sizeof(float*));
    if (!d->values) {
        free(d->indexes);
        free(d);
        return nullptr;
    }

    return d;
}

extern DataColumn* data_columns;
extern int* col_counts;                 // current number of items per column
extern bool* previously_unchanged;      // skip-optimization snapshot
extern bool* previously_unchanged_temp;

// Scratch buffers, sized to the largest possible column pair union
// (2 * max(ar_max)).
extern size_t* buf_u_idx;   // union row indices
extern float*  buf_u_sa;    // union score in column a
extern float*  buf_u_sb;    // union score in column b
extern float*  buf_u_diff;  // score_a - score_b
extern int*    buf_order;   // ordering of union positions

// Auxiliaries
void clear_buffers(void);
void clear_support_data(size_t n_cols);
char* get_status_msg(const char* t, int n_sweeps, double t_run,
                     int max_iterations, bool verbose);

// Utils
double get_total_sum(size_t n_cols);

// Starting point
bool get_feasible_starting_point(
    const float* mat,
    const int* ar_min,
    const int* ar_max,
    size_t* assign,
    size_t n_rows,
    size_t n_cols
);

#endif  // CBMA_UTIL_HPP
