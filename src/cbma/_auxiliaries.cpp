#include <cstdio>
#include <cstdlib>
#include "_util.hpp"

#define MAX_MSG_LENGTH 256


void clear_buffers(void) {
    free(buf_u_idx);
    free(buf_u_sa);
    free(buf_u_sb);
    free(buf_u_diff);
    free(buf_order);
    free(col_counts);
    free(previously_unchanged);
    free(previously_unchanged_temp);

    buf_u_idx = nullptr;
    buf_u_sa = nullptr;
    buf_u_sb = nullptr;
    buf_u_diff = nullptr;
    buf_order = nullptr;
    col_counts = nullptr;
    previously_unchanged = nullptr;
    previously_unchanged_temp = nullptr;
}

void clear_support_data(size_t n_cols) {
    if (data_columns) {
        if (data_columns->indexes) {
            for (size_t j = 0; j < n_cols; j++) {
                free(data_columns->indexes[j]);
            }
            free(data_columns->indexes);
        }
        if (data_columns->values) {
            for (size_t j = 0; j < n_cols; j++) {
                free(data_columns->values[j]);
            }
            free(data_columns->values);
        }
        free(data_columns);
        data_columns = nullptr;
    }
    clear_buffers();
}

char* get_status_msg(const char* t, int n_sweeps, double t_run,
                     int max_iterations, bool verbose) {
    char* msg = (char*)malloc(MAX_MSG_LENGTH * sizeof(char));
    if (!msg) return nullptr;
    msg[0] = '\0';

    if (strcmp(t, "no_refine") == 0) {
        snprintf(msg, MAX_MSG_LENGTH,
            "No refinement requested. Runtime: %.3fs", t_run);
    }
    else if (strcmp(t, "max_iter") == 0) {
        snprintf(msg, MAX_MSG_LENGTH,
            "Reached iteration limit (%d) in %.3fs. Try increasing max_iterations.",
            max_iterations, t_run);
    }
    else if (strcmp(t, "converged") == 0) {
        snprintf(msg, MAX_MSG_LENGTH,
            "Converged in %.3fs after %d sweep%s",
            t_run, n_sweeps, (n_sweeps == 1) ? "" : "s");
    }

    if (verbose && msg[0] != '\0') {
        printf("%s\n", msg);
    }
    return msg;
}
