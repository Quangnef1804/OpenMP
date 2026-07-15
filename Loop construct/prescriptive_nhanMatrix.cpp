#include <cstdio>
#include <omp.h>

#define N 256

int main() {
    int is_host = -1;

    // Kiểm tra target region có đang chạy trên host hay device
    #pragma omp target map(from:is_host)
    {
        is_host = omp_is_initial_device();
    }

    // Giữ mảng kích thước cố định như tinh thần ví dụ 3.5
    // N để nhỏ để tránh tràn stack khi chạy thực tế
    float A[N][N], B[N][N], C[N][N];

    // Khởi tạo dữ liệu
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = 1.0f;
            B[i][j] = 2.0f;
            C[i][j] = 0.0f;
        }
    }

    double t0 = omp_get_wtime();

    // Prescriptive:
    // - target: offload sang device
    // - teams distribute parallel for simd: chỉ rõ cách khai thác hierarchy
    // - collapse(2): gộp 2 vòng i, j để tăng lượng công việc song song
    // - num_teams / thread_limit: điều khiển tay cấu hình song song
    #pragma omp target teams distribute parallel for simd \
        collapse(2) num_teams(16) thread_limit(128)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }

    double t1 = omp_get_wtime();

    int is_initial_device = 1;
    #pragma omp target map(from:is_initial_device)
    {
        is_initial_device = omp_is_initial_device();
    }

    std::printf("C[10][10] = %f\n", C[10][10]);
    // std::printf("Expected  = %f\n", 2.0f * N);
    std::printf("Time      = %.6f ms\n", (t1 - t0) * 1000.0);
    std::printf("Ran on    : %s\n", is_initial_device ? "HOST" : "DEVICE");
    std::printf("Number of devices: %d\n", omp_get_num_devices());
    std::printf("Default device   : %d\n", omp_get_default_device());
    std::printf("Initial device   : %d\n", omp_get_initial_device());

    return 0;
}

