#include <cstdio>
#include <omp.h>

#define N 256

int main() {
    // Heap allocation
    float* A = new float[N * N];
    float* B = new float[N * N];
    float* C = new float[N * N];

    // Khởi tạo dữ liệu trên host
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i * N + j] = 1.0f;
            B[i * N + j] = 2.0f;
            C[i * N + j] = 0.0f;
        }
    }

    int is_initial_device = 1;

    double t0 = omp_get_wtime();

    // Heap data cần explicit map
    #pragma omp target map(to: A[0:N*N], B[0:N*N]) map(tofrom: C[0:N*N]) map(from: is_initial_device)
    {
        is_initial_device = omp_is_initial_device();

        #pragma omp loop
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < N; k++) {
                    sum += A[i * N + k] * B[k * N + j];
                }
                C[i * N + j] = sum;
            }
        }
    }

    double t1 = omp_get_wtime();

    std::printf("C[10][10] = %f\n", C[10 * N + 10]);
    // std::printf("Expected  = %f\n", 2.0f * N);
    std::printf("Time      = %.6f ms\n", (t1 - t0) * 1000.0);
    std::printf("Ran on    : %s\n", is_initial_device ? "HOST" : "DEVICE");
    std::printf("Devices   : %d\n", omp_get_num_devices());

    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}