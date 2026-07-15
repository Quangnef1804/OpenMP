#include <cstdio>
#include <cstdlib>
#include <omp.h>

// Hàm khởi tạo ma trận
void init(float *A, float *B, float *C,
          int Ndim, int Mdim, int Pdim) {

    for (int i = 0; i < Ndim * Pdim; i++) {
        A[i] = 1.0f;
    }

    for (int i = 0; i < Pdim * Mdim; i++) {
        B[i] = 1.0f;
    }

    for (int i = 0; i < Ndim * Mdim; i++) {
        C[i] = 0.0f;
    }
}

// Khởi tạo hàm matmul 
void matmul(int Ndim, int Mdim, int Pdim,
            float *A, float *B, float *C) {

    // Cấp phát mảng trên heap
    A = (float*) malloc(Ndim * Pdim * sizeof(float));
    B = (float*) malloc(Pdim * Mdim * sizeof(float));
    C = (float*) malloc(Ndim * Mdim * sizeof(float));

    if (A == NULL || B == NULL || C == NULL) {
        printf("Memory allocation failed\n");
        return;
    }

    init(A, B, C, Ndim, Mdim, Pdim);

    int ran_on_device = 0;

    double start = omp_get_wtime();

    // Dùng map(tofrom) cho A, B, C
    #pragma omp target map(tofrom: A[0:Ndim*Pdim], B[0:Pdim*Mdim], C[0:Ndim*Mdim]) \
                       map(from: ran_on_device)
    //#pragma omp target
    {
        ran_on_device = !omp_is_initial_device();

        #pragma omp loop collapse(2)
        for (int i = 0; i < Ndim; i++) {
            for (int j = 0; j < Mdim; j++) {
                for (int k = 0; k < Pdim; k++) {
                    C[i * Mdim + j] += A[i * Pdim + k] * B[k * Mdim + j];
                }
            }
        }
    }

    // C[i][j] = A[i][0] * B[0][j]
    //           + A[i][1] * B[1][j]
    //           + ...
    //           + A[i][Pdim-1] * B[Pdim-1][j]

    double end = omp_get_wtime();

    printf("C = %f\n", C[2 * Mdim + 2]);
    //printf("Expected  = %f\n", (float) Pdim);
    printf("Time      = %f ms\n", (end - start) * 1000.0);
    printf("Ran on    = %s\n", ran_on_device ? "DEVICE" : "HOST");
    printf("Devices   = %d\n", omp_get_num_devices());

    free(A);
    free(B);
    free(C);
}

int main() {
    int Ndim = 64;
    int Mdim = 64;
    int Pdim = 64;

    float *A = NULL;
    float *B = NULL;
    float *C = NULL;

    matmul(Ndim, Mdim, Pdim, A, B, C);


    // Tính nhân ma trận trên CPU để kiểm chứng
    float *C_ref = (float*) malloc(Ndim * Mdim * sizeof(float));

    for (int i = 0; i < Ndim * Mdim; i++) {
        C_ref[i] = 0.0f;
    }

    for (int i = 0; i < Ndim; i++) {
        for (int j = 0; j < Mdim; j++) {
            float sum = 0.0f;

            for (int k = 0; k < Pdim; k++) {
                sum += A[i * Pdim + k] * B[k * Mdim + j];
            }

            C_ref[i * Mdim + j] = sum;
        }
    }
    printf("C' = %f\n", C_ref[2 * Mdim + 2]);

    return 0;
}

//RUN: 
// nvc++ -mp=gpu -Minfo=mp matmul_heap.cpp -o r
// export OMP_TARGET_OFFLOAD=MANDATORY
// ./r