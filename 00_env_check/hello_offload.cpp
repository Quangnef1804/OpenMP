// hello_offload.cpp
// Mục tiêu: chứng minh OpenMP target offload chạy THẬT trên GPU (không phải host fallback).
// Build (trong WSL):
//   nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 -Minfo=mp hello_offload.cpp -o hello_offload
// Run:
//   ./hello_offload
#include <cstdio>
#include <vector>
#include <cmath>
#include <omp.h>

int main() {
    int num_dev = omp_get_num_devices();
    printf("omp_get_num_devices() = %d\n", num_dev);
    printf("omp_get_default_device() = %d\n", omp_get_default_device());

    if (num_dev < 1) {
        printf("!! Khong tim thay GPU device -> offload se chay tren host.\n");
    }

    // 1) Kiem tra region target thuc su chay tren device (khong phai host)
    int on_host = 1;
    #pragma omp target map(tofrom: on_host)
    {
        on_host = omp_is_initial_device(); // 0 = dang chay tren GPU, 1 = tren host
    }
    printf("Trong target region, omp_is_initial_device() = %d  (0 = GPU, 1 = host)\n", on_host);

    // 2) Lam mot phep tinh thuc su tren GPU de chac chan compute chay tren device
    const int N = 1 << 20; // ~1 trieu phan tu
    std::vector<float> a(N), b(N), c(N, 0.0f);
    for (int i = 0; i < N; ++i) { a[i] = 1.0f * i; b[i] = 2.0f * i; }

    float *pa = a.data(), *pb = b.data(), *pc = c.data();
    #pragma omp target teams distribute parallel for \
            map(to: pa[0:N], pb[0:N]) map(from: pc[0:N])
    for (int i = 0; i < N; ++i) {
        pc[i] = pa[i] + pb[i];
    }

    // Kiem tra ket qua
    double max_err = 0.0;
    for (int i = 0; i < N; ++i) {
        double expected = 3.0 * i;
        max_err = std::fmax(max_err, std::fabs((double)c[i] - expected));
    }
    printf("Vector add tren GPU: max_err = %g  (mong doi ~0)\n", max_err);

    // 3) Do throughput mot vong offload nho de chac GPU hoat dong
    double t0 = omp_get_wtime();
    const int ITERS = 200;
    for (int it = 0; it < ITERS; ++it) {
        #pragma omp target teams distribute parallel for map(tofrom: pc[0:N])
        for (int i = 0; i < N; ++i) pc[i] = pc[i] * 1.0000001f;
    }
    double t1 = omp_get_wtime();
    printf("%d vong target loop tren %d phan tu: %.3f ms\n",
           ITERS, N, (t1 - t0) * 1e3);

    if (on_host == 0 && max_err < 1e-3) {
        printf("\n==> THANH CONG: OpenMP GPU offload hoat dong tren RTX 2000 Ada.\n");
        return 0;
    } else {
        printf("\n==> CANH BAO: offload chua chay tren GPU. Kiem tra lai -mp=gpu / -gpu=cc89.\n");
        return 1;
    }
}
