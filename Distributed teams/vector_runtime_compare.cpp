#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

#define REPEAT 100

void initializeVectors(int N, float *A, float *B, float *C1, float *C2) {
    for (int i = 0; i < N; i++) {
        A[i] = (float)i;
        B[i] = (float)(2 * i);
        C1[i] = 0.0f;
        C2[i] = 0.0f;
    }
}

int checkResult(int N, float *A, float *B, float *C) {
    int errors = 0;

    for (int i = 0; i < N; i++) {
        float expected = A[i] + B[i];

        if (fabsf(C[i] - expected) > 1e-5f) {
            errors++;

            if (errors < 5) {
                printf("Error at i = %d, C = %f, expected = %f\n",
                       i, C[i], expected);
            }
        }
    }

    return errors;
}

/*
    NO TEAM version

    target:
        chuyển vùng tính toán sang device, ví dụ GPU

    parallel for:
        tạo một parallel region và chia vòng lặp cho các thread

    Theo nội dung chương 6, target parallel for thường chỉ tạo một team,
    nên có thể không khai thác đầy đủ nhiều Compute Units trên GPU.
*/
double run_no_team(int N, float *A, float *B, float *C) {
    double start_time, end_time;

    #pragma omp target data map(to: A[0:N], B[0:N]) map(alloc: C[0:N])
    {
        // Warm-up
        #pragma omp target parallel for
        for (int i = 0; i < N; i++) {
            C[i] = A[i] + B[i];
        }

        start_time = omp_get_wtime();

        for (int r = 0; r < REPEAT; r++) {
            #pragma omp target parallel for
            for (int i = 0; i < N; i++) {
                C[i] = A[i] + B[i];
            }
        }

        end_time = omp_get_wtime();

        #pragma omp target update from(C[0:N])
    }

    return (end_time - start_time) / REPEAT;
}

/*
    WITH TEAM version

    target:
        chuyển vùng tính toán sang device, ví dụ GPU

    teams:
        tạo nhiều team trên GPU

    distribute:
        chia các iteration của vòng lặp cho các team

    parallel for:
        chia tiếp công việc trong mỗi team cho các thread

    Đây là bản thể hiện rõ hierarchical parallelism:
        league of teams -> teams -> threads
*/
double run_with_team(int N, float *A, float *B, float *C) {
    double start_time, end_time;

    #pragma omp target data map(to: A[0:N], B[0:N]) map(alloc: C[0:N])
    {
        // Warm-up
        #pragma omp target teams distribute parallel for
        for (int i = 0; i < N; i++) {
            C[i] = A[i] + B[i];
        }

        start_time = omp_get_wtime();

        for (int r = 0; r < REPEAT; r++) {
            #pragma omp target teams distribute parallel for
            for (int i = 0; i < N; i++) {
                C[i] = A[i] + B[i];
            }
        }

        end_time = omp_get_wtime();

        #pragma omp target update from(C[0:N])
    }

    return (end_time - start_time) / REPEAT;
}

int main(void) {
    printf("Vector Addition Runtime Comparison\n");
    printf("NO TEAM  : target parallel for\n");
    printf("WITH TEAM: target teams distribute parallel for\n");
    printf("REPEAT   : %d\n\n", REPEAT);

    printf("Number of OpenMP target devices: %d\n", omp_get_num_devices());
    printf("Default target device: %d\n", omp_get_default_device());

    int is_device = 0;

    #pragma omp target map(from: is_device)
    {
        is_device = !omp_is_initial_device();
    }

    printf("Ran on: %s\n\n", is_device ? "DEVICE / GPU" : "HOST / CPU");

    if (!is_device) {
        printf("Warning: Program is not running on GPU. Results may not reflect GPU behavior.\n\n");
    }

    int sizes[] = {
        1000,
        5000,
        10000,
        50000,
        100000,
        500000,
        1000000,
        5000000,
        10000000,
        20000000
    };

    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    FILE *fp = fopen("vector_runtime_compare.csv", "w");

    if (fp == NULL) {
        printf("Error: Cannot create CSV file.\n");
        return 1;
    }

    fprintf(fp, "N,no_team_seconds,with_team_seconds,speedup\n");

    printf("%12s %20s %20s %12s\n",
           "N", "NO_TEAM(s)", "WITH_TEAM(s)", "Speedup");

    for (int s = 0; s < num_sizes; s++) {
        int N = sizes[s];

        float *A = (float *)malloc((size_t)N * sizeof(float));
        float *B = (float *)malloc((size_t)N * sizeof(float));
        float *C_no_team = (float *)malloc((size_t)N * sizeof(float));
        float *C_with_team = (float *)malloc((size_t)N * sizeof(float));

        if (A == NULL || B == NULL || C_no_team == NULL || C_with_team == NULL) {
            printf("Memory allocation failed at N = %d\n", N);

            free(A);
            free(B);
            free(C_no_team);
            free(C_with_team);

            continue;
        }

        initializeVectors(N, A, B, C_no_team, C_with_team);

        double time_no_team = run_no_team(N, A, B, C_no_team);
        double time_with_team = run_with_team(N, A, B, C_with_team);

        int errors_no_team = checkResult(N, A, B, C_no_team);
        int errors_with_team = checkResult(N, A, B, C_with_team);

        if (errors_no_team != 0 || errors_with_team != 0) {
            printf("Result check failed at N = %d\n", N);
        }

        double speedup = time_no_team / time_with_team;

        printf("%12d %20.9f %20.9f %12.4f\n",
               N, time_no_team, time_with_team, speedup);

        fprintf(fp, "%d,%.9f,%.9f,%.6f\n",
                N, time_no_team, time_with_team, speedup);

        free(A);
        free(B);
        free(C_no_team);
        free(C_with_team);
    }

    fclose(fp);

    printf("\nCSV file saved as: vector_runtime_compare.csv\n");

    return 0;
}

//Run:
//nvc++ -mp=gpu vector_runtime_compare.cpp -o r2
//./r2