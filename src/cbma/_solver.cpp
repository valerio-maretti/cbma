#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cstdio>
#include <ctime>
#include "_util.hpp"

// --------------------------------------------------------------------------- //
// Global support state
// --------------------------------------------------------------------------- //
DataColumn* data_columns = nullptr;
int* col_counts = nullptr;
bool* previously_unchanged = nullptr;
bool* previously_unchanged_temp = nullptr;

size_t* buf_u_idx = nullptr;
float*  buf_u_sa = nullptr;
float*  buf_u_sb = nullptr;
float*  buf_u_diff = nullptr;
int*    buf_order = nullptr;

// A reallocation is applied only when it strictly improves the score; this
// guarantees a monotonically increasing total and therefore termination.
static const float GAIN_EPS = 0.0f;


static bool initialize_support_data(
    const float* mat,
    const int* ar_max,
    const size_t n_rows,
    const size_t n_cols,
    const size_t* initial_assign
) {
    clear_support_data(n_cols);
    int max_count = 0;

    data_columns = create_data_column((int)n_cols);
    if (!data_columns) goto cleanup;

    col_counts = (int*)calloc(n_cols, sizeof(int));
    if (!col_counts) goto cleanup;

    for (size_t j = 0; j < n_cols; ++j) {
        int cap = ar_max[j];
        if (cap > max_count) max_count = cap;

        data_columns->indexes[j] = (size_t*)malloc(cap * sizeof(size_t));
        if (!data_columns->indexes[j]) goto cleanup;

        data_columns->values[j] = (float*)malloc(cap * sizeof(float));
        if (!data_columns->values[j]) goto cleanup;
    }

    // Distribute the initial assignment into the per-column buffers.
    for (size_t r = 0; r < n_rows; r++) {
        size_t c = initial_assign[r];
        int i = col_counts[c]++;
        data_columns->indexes[c][i] = r;
        data_columns->values[c][i] = mat[r * n_cols + c];
    }

    // Scratch buffers sized to the largest possible pair union.
    {
        size_t cap2 = (size_t)2 * (size_t)max_count;
        buf_u_idx = (size_t*)malloc(cap2 * sizeof(size_t));
        buf_u_sa = (float*)malloc(cap2 * sizeof(float));
        buf_u_sb = (float*)malloc(cap2 * sizeof(float));
        buf_u_diff = (float*)malloc(cap2 * sizeof(float));
        buf_order = (int*)malloc(cap2 * sizeof(int));
        if (!buf_u_idx || !buf_u_sa || !buf_u_sb || !buf_u_diff || !buf_order)
            goto cleanup;
    }

    previously_unchanged = (bool*)calloc(n_cols, sizeof(bool));
    if (!previously_unchanged) goto cleanup;
    previously_unchanged_temp = (bool*)malloc(n_cols * sizeof(bool));
    if (!previously_unchanged_temp) goto cleanup;

    return true;

cleanup:
    clear_support_data(n_cols);
    return false;
}


// Optimally re-partition the rows of columns a and b. Returns the (>= 0) score
// gain, mutating the columns in place only when it is strictly positive.
static float reallocate_pair(
    const float* mat,
    size_t a,
    size_t b,
    const int* ar_min,
    const int* ar_max,
    size_t n_cols
) {
    int n_a = col_counts[a];
    int n_b = col_counts[b];
    int n_tot = n_a + n_b;
    if (n_tot == 0) return 0.0f;

    size_t* idx_a = data_columns->indexes[a];
    float*  val_a = data_columns->values[a];
    size_t* idx_b = data_columns->indexes[b];
    float*  val_b = data_columns->values[b];

    double old_sum = 0.0;

    // Build the union with score_a, score_b and diff = score_a - score_b.
    for (int i = 0; i < n_a; i++) {
        size_t r = idx_a[i];
        float sa = val_a[i];
        float sb = mat[r * n_cols + b];
        buf_u_idx[i] = r;
        buf_u_sa[i] = sa;
        buf_u_sb[i] = sb;
        buf_u_diff[i] = sa - sb;
        old_sum += sa;
    }
    for (int j = 0; j < n_b; j++) {
        int t = n_a + j;
        size_t r = idx_b[j];
        float sb = val_b[j];
        float sa = mat[r * n_cols + a];
        buf_u_idx[t] = r;
        buf_u_sa[t] = sa;
        buf_u_sb[t] = sb;
        buf_u_diff[t] = sa - sb;
        old_sum += sb;
    }

    // Feasible range for k = number of rows kept in column a.
    int k_lo = (int)ar_min[a];
    int lo_b = n_tot - (int)ar_max[b];
    if (lo_b > k_lo) k_lo = lo_b;
    int k_hi = (int)ar_max[a];
    int hi_b = n_tot - (int)ar_min[b];
    if (hi_b < k_hi) k_hi = hi_b;

    // Unconstrained optimum: every row on its preferred side.
    int k_star = 0;
    for (int t = 0; t < n_tot; t++) {
        if (buf_u_diff[t] > 0.0f) k_star++;
    }

    int k = k_star;
    if (k < k_lo) k = k_lo;
    if (k > k_hi) k = k_hi;
    bool need_sort = (k != k_star);

    if (!need_sort) {
        // Two-bucket stable partition: positives (-> a) first, then the rest.
        int p = 0;
        for (int t = 0; t < n_tot; t++) {
            if (buf_u_diff[t] > 0.0f) buf_order[p++] = t;
        }
        for (int t = 0; t < n_tot; t++) {
            if (!(buf_u_diff[t] > 0.0f)) buf_order[p++] = t;
        }
    } else {
        for (int t = 0; t < n_tot; t++) buf_order[t] = t;
        std::sort(buf_order, buf_order + n_tot, [](int x, int y) {
            float dx = buf_u_diff[x], dy = buf_u_diff[y];
            return dx > dy || (dx == dy && x < y);  // diff desc, deterministic
        });
    }

    double new_sum = 0.0;
    for (int i = 0; i < k; i++) new_sum += buf_u_sa[buf_order[i]];
    for (int i = k; i < n_tot; i++) new_sum += buf_u_sb[buf_order[i]];

    float gain = (float)(new_sum - old_sum);
    if (gain <= GAIN_EPS) return 0.0f;

    // Commit the new split (reads from scratch, so no aliasing with idx_*).
    for (int i = 0; i < k; i++) {
        int t = buf_order[i];
        idx_a[i] = buf_u_idx[t];
        val_a[i] = buf_u_sa[t];
    }
    for (int i = k; i < n_tot; i++) {
        int t = buf_order[i];
        int j = i - k;
        idx_b[j] = buf_u_idx[t];
        val_b[j] = buf_u_sb[t];
    }
    col_counts[a] = k;
    col_counts[b] = n_tot - k;
    return gain;
}


// One full pass over every column pair. Pairs whose both columns were untouched
// in the previous sweep are skipped (their union, hence their optimum, is
// unchanged).
static float sweep(
    const float* mat,
    const int* ar_min,
    const int* ar_max,
    size_t n_cols
) {
    memset(previously_unchanged_temp, 1, n_cols * sizeof(bool));
    float total_gain = 0.0f;

    for (size_t a = 0; a < n_cols - 1; a++) {
        bool unchanged_a = previously_unchanged[a];
        for (size_t b = a + 1; b < n_cols; b++) {
            if (unchanged_a && previously_unchanged[b]) continue;

            float gain = reallocate_pair(mat, a, b, ar_min, ar_max, n_cols);
            if (gain > 0.0f) {
                total_gain += gain;
                previously_unchanged_temp[a] = false;
                previously_unchanged_temp[b] = false;
            }
        }
    }
    memcpy(previously_unchanged, previously_unchanged_temp, n_cols * sizeof(bool));
    return total_gain;
}


// --------------------------------------------------------------------------- //
// Python binding
// --------------------------------------------------------------------------- //
extern "C" {

static PyObject* solve(PyObject* self, PyObject* args) {
    PyArrayObject *py_mat, *py_max, *py_min;
    int max_iterations = 0;
    double tol = 0.0;
    int verbose_int = 0;

    if (!PyArg_ParseTuple(args, "O!O!O!idi",
                          &PyArray_Type, &py_mat,
                          &PyArray_Type, &py_max,
                          &PyArray_Type, &py_min,
                          &max_iterations,
                          &tol,
                          &verbose_int)) {
        return nullptr;
    }
    bool verbose = (verbose_int != 0);

    size_t n_rows = (size_t)PyArray_DIM(py_mat, 0);
    size_t n_cols = (size_t)PyArray_DIM(py_mat, 1);

    const float* mat = (const float*)PyArray_DATA(py_mat);
    const int* ar_max = (const int*)PyArray_DATA(py_max);
    const int* ar_min = (const int*)PyArray_DATA(py_min);

    size_t* initial_assign = (size_t*)malloc(n_rows * sizeof(size_t));
    if (!initial_assign) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate initial assignment");
        return nullptr;
    }

    clock_t start = clock();

    if (!get_feasible_starting_point(mat, ar_min, ar_max, initial_assign, n_rows, n_cols)) {
        PyErr_SetString(PyExc_MemoryError, "Failed to build the starting point");
        free(initial_assign);
        return nullptr;
    }

    if (!initialize_support_data(mat, ar_max, n_rows, n_cols, initial_assign)) {
        PyErr_SetString(PyExc_MemoryError, "Failed to initialize support data");
        free(initial_assign);
        return nullptr;
    }
    free(initial_assign);

    const char* stop_kind = (max_iterations == 0) ? "no_refine" : "converged";
    int n_sweep = 0;
    for (n_sweep = 1; n_sweep <= max_iterations; n_sweep++) {
        float gain = sweep(mat, ar_min, ar_max, n_cols);
        if (verbose) {
            printf("Sweep %d: gain=%.6f\n", n_sweep, gain);
        }
        if ((double)gain <= tol) {
            stop_kind = "converged";
            break;
        }
        if (n_sweep == max_iterations) {
            stop_kind = "max_iter";
        }
    }
    int sweeps_done = (n_sweep > max_iterations) ? max_iterations : n_sweep;

    double t_run = (double)(clock() - start) / CLOCKS_PER_SEC;
    double total_sum = get_total_sum(n_cols);
    char* status_msg = get_status_msg(stop_kind, sweeps_done, t_run, max_iterations, verbose);

    // Build the result: {col -> sorted int array of row indices}.
    PyObject* result_dict = PyDict_New();
    PyObject* result_tuple = PyTuple_New(3);
    if (!result_dict || !result_tuple) {
        Py_XDECREF(result_dict);
        Py_XDECREF(result_tuple);
        free(status_msg);
        clear_support_data(n_cols);
        return nullptr;
    }

    for (size_t k = 0; k < n_cols; ++k) {
        int count = col_counts[k];
        npy_intp dims[1] = { count };
        npy_intp* out = (npy_intp*)malloc((count ? count : 1) * sizeof(npy_intp));
        if (!out) {
            Py_DECREF(result_dict);
            Py_DECREF(result_tuple);
            free(status_msg);
            clear_support_data(n_cols);
            return PyErr_NoMemory();
        }
        for (int i = 0; i < count; i++) out[i] = (npy_intp)data_columns->indexes[k][i];
        std::sort(out, out + count);

        PyObject* array = PyArray_SimpleNewFromData(1, dims, NPY_INTP, out);
        PyArray_ENABLEFLAGS((PyArrayObject*)array, NPY_ARRAY_OWNDATA);

        PyObject* key = PyLong_FromSize_t(k);
        PyDict_SetItem(result_dict, key, array);
        Py_DECREF(key);
        Py_DECREF(array);
    }

    PyTuple_SET_ITEM(result_tuple, 0, result_dict);
    PyTuple_SET_ITEM(result_tuple, 1, PyUnicode_FromString(status_msg ? status_msg : ""));
    PyTuple_SET_ITEM(result_tuple, 2, PyFloat_FromDouble(total_sum));
    free(status_msg);

    clear_support_data(n_cols);
    return result_tuple;
}

static PyMethodDef methods[] = {
    {"solve", (PyCFunction)solve, METH_VARARGS, "C++ implementation of the CBMA solver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_solver",
    nullptr,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__solver(void) {
    import_array();
    return PyModule_Create(&module);
}

}  // extern "C"
