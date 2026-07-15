//Prescriptive_nhânVecto.cpp
//Ví dụ nhân vector dùng OpenMP target offloading
#include <cstdio>
#include <omp.h>
#define N 4000

int main() {
    int is_host = -1;

    #pragma omp target map(from:is_host)
    {
        is_host = omp_is_initial_device();
    }

    float A[N];
    float alpha = 2.0f;

    for (int i = 0; i < N; i++) A[i] = i;

    double t0 = omp_get_wtime();

    #pragma omp target teams distribute parallel for simd \
        num_teams(16) thread_limit(128)
    for (int i = 0; i < N; i++) {
        A[i] = A[i] * alpha;
    }

    double t1 = omp_get_wtime();

    int is_initial_device = 1;
    #pragma omp target map(from:is_initial_device)
    {
        is_initial_device = omp_is_initial_device();
    }

    std::printf("A[1000] = %f\n", A[1000]);
    std::printf("Time  = %.6f ms\n", (t1 - t0) * 1000.0);
    std::printf("Ran on: %s\n", is_initial_device ? "HOST" : "DEVICE");
    std::printf("Number of devices: %d\n", omp_get_num_devices());
    std::printf("Default device: %d\n", omp_get_default_device());
    std::printf("Initial device: %d\n", omp_get_initial_device());

    return 0;
}

//Run:
//export OMP_DEFAULT_DEVICE=0
//g++ -fopenmp -foffload=nvptx-none -fno-lto prescriptive_nhanVecto.cpp -o r
//g++ -fopenmp prescriptive_nhanVecto.cpp -o r

//export OMP_TARGET_OFFLOAD=mandatory
//nvc++ -mp=gpu prescriptive_nhanVecto.cpp -o r
// ./r