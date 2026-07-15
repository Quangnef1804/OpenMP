#include <cstdio>
#include <omp.h>

#define Ndim 512
#define Mdim 512
#define Pdim 512

int main() {
    // Mảng khai báo trực tiếp trong hàm main => nằm trên stack
    float A[Ndim * Pdim];
    float B[Pdim * Mdim];
    float C[Ndim * Mdim];

    // Khởi tạo ma trận A
    for (int i = 0; i < Ndim * Pdim; i++) {
        A[i] = 1.0f;
    }

    // Khởi tạo ma trận B
    for (int i = 0; i < Pdim * Mdim; i++) {
        B[i] = 1.0f;
    }

    // Khởi tạo ma trận C
    for (int i = 0; i < Ndim * Mdim; i++) {
        C[i] = 0.0f;
    }

    int ran_on_device = 0;

    double start = omp_get_wtime();

    // Vì A, B, C là mảng stack nên OpenMP tự map ngầm định
    // Chỉ cần map ran_on_device để lấy kết quả kiểm tra về host
    #pragma omp target map(from: ran_on_device)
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

    double end = omp_get_wtime();

    printf("C[10][10] = %f\n", C[10 * Mdim + 10]);
    //printf("Expected  = %f\n", (float)Pdim);
    printf("Time      = %f ms\n", (end - start) * 1000.0);
    printf("Ran on    = %s\n", ran_on_device ? "DEVICE" : "HOST");
    printf("Devices   = %d\n", omp_get_num_devices());

    return 0;
}

//RUN: 
// nvc++ -mp=gpu matmul_stack.cpp -o r
// export OMP_TARGET_OFFLOAD=MANDATORY
// ./r