#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

#define N_DEFAULT 1000
#define NSTEPS_DEFAULT 100

// Khởi tạo giá trị ban đầu cho tấm nhiệt
// u là mảng nhiệt độ hiện tại
void initial_values(int n, double dx, double length, double *u) {
    double center_x = length / 2.0;
    double center_y = length / 2.0;
    double radius = length / 10.0;

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            double x = (i + 1) * dx;
            double y = (j + 1) * dx;

            double dist2 = (x - center_x) * (x - center_x)
                         + (y - center_y) * (y - center_y);

            // Vùng giữa tấm ban đầu nóng hơn
            if (dist2 < radius * radius) {
                u[i + j * n] = 100.0;
            } else {
                u[i + j * n] = 0.0;
            }
        }
    }
}

// Gán toàn bộ mảng bằng 0
void zero_array(int n, double *u) {
    for (int i = 0; i < n * n; i++) {
        u[i] = 0.0;
    }
}

// Tính tổng nhiệt độ để kiểm tra kết quả sau khi chạy
double checksum(int n, double *u) {
    double sum = 0.0;

    for (int i = 0; i < n * n; i++) {
        sum += u[i];
    }

    return sum;
}

/*
    Phiên bản 1: giống ý Hình 5.3

    map(tofrom) đặt trong vòng lặp thời gian.
    Nghĩa là mỗi time step đều copy u và u_tmp:
    CPU -> GPU, GPU tính toán, rồi GPU -> CPU.

    Đây là cách đơn giản nhưng rất tốn data movement.
*/
double run_map_each_step(int n, int nsteps) {
    int size = n * n;

    double alpha = 0.1;              // Hệ số khuếch tán nhiệt
    double length = 10000.0;         // Kích thước vật lý của miền
    double dx = length / (n + 1);    // Khoảng cách giữa các điểm lưới
    double dt = 0.5 / nsteps;        // Bước thời gian
    double r = alpha * dt / (dx * dx);
    double r2 = 1.0 - 4.0 * r;

    double *u = (double *)malloc(size * sizeof(double));
    double *u_tmp = (double *)malloc(size * sizeof(double));

    if (u == NULL || u_tmp == NULL) {
        printf("Loi: khong cap phat duoc bo nho.\n");
        exit(1);
    }

    initial_values(n, dx, length, u);
    zero_array(n, u_tmp);

    double start = omp_get_wtime();

    for (int t = 0; t < nsteps; t++) {

        /*
            Vấn đề của bản này:
            map(tofrom) nằm trong vòng for t.
            Vì vậy mỗi bước thời gian đều copy 2 mảng lớn qua lại CPU-GPU.
        */
        #pragma omp target map(tofrom: u[0:size], u_tmp[0:size])
        #pragma omp loop collapse(2)
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {

                /*
                    Five-point stencil:
                    Nhiệt độ mới của ô hiện tại phụ thuộc vào:
                    - chính nó
                    - ô phải
                    - ô trái
                    - ô trên
                    - ô dưới
                */
                u_tmp[i + j * n] =
                    r2 * u[i + j * n]
                    + r * ((i < n - 1) ? u[(i + 1) + j * n] : 0.0)
                    + r * ((i > 0)     ? u[(i - 1) + j * n] : 0.0)
                    + r * ((j < n - 1) ? u[i + (j + 1) * n] : 0.0)
                    + r * ((j > 0)     ? u[i + (j - 1) * n] : 0.0);
            }
        }

        /*
            Hoán đổi con trỏ:
            u_tmp là trạng thái mới, sau khi tính xong thì nó trở thành u
            cho bước thời gian tiếp theo.
        */
        double *tmp = u;
        u = u_tmp;
        u_tmp = tmp;
    }

    double end = omp_get_wtime();

    printf("[map each step] checksum = %lf\n", checksum(n, u));

    free(u);
    free(u_tmp);

    return end - start;
}

/*
    Phiên bản 2: giống ý Hình 5.4

    Đưa dữ liệu lên GPU một lần bằng target data.
    Sau đó giữ dữ liệu trên GPU trong suốt vòng lặp thời gian.
    Cuối cùng mới update kết quả về CPU.

    Đây là cách tối ưu hơn về data movement.
*/
double run_target_data_region(int n, int nsteps) {
    int size = n * n;

    double alpha = 0.1;
    double length = 10000.0;
    double dx = length / (n + 1);
    double dt = 0.5 / nsteps;
    double r = alpha * dt / (dx * dx);
    double r2 = 1.0 - 4.0 * r;

    double *u = (double *)malloc(size * sizeof(double));
    double *u_tmp = (double *)malloc(size * sizeof(double));

    if (u == NULL || u_tmp == NULL) {
        printf("Loi: khong cap phat duoc bo nho.\n");
        exit(1);
    }

    initial_values(n, dx, length, u);
    zero_array(n, u_tmp);

    double start = omp_get_wtime();

    /*
        target data:
        - copy u và u_tmp lên GPU một lần khi vào block
        - giữ dữ liệu trên GPU trong toàn bộ nsteps
        - không copy qua lại sau mỗi bước thời gian
    */
    #pragma omp target data map(to: u[0:size], u_tmp[0:size])
    {
        for (int t = 0; t < nsteps; t++) {

            #pragma omp target
            #pragma omp loop collapse(2)
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < n; i++) {

                    /*
                        Điều kiện biên:
                        Nếu ô lân cận nằm ngoài biên thì dùng 0.0.
                        Ví dụ:
                        i == 0 thì không có ô bên trái,
                        nên giá trị bên trái được xem là 0.0.
                    */
                    u_tmp[i + j * n] =
                        r2 * u[i + j * n]
                        + r * ((i < n - 1) ? u[(i + 1) + j * n] : 0.0)
                        + r * ((i > 0)     ? u[(i - 1) + j * n] : 0.0)
                        + r * ((j < n - 1) ? u[i + (j + 1) * n] : 0.0)
                        + r * ((j > 0)     ? u[i + (j - 1) * n] : 0.0);
                }
            }

            /*
                Swap con trỏ để bước sau dùng kết quả mới.
                Không copy cả mảng, chỉ đổi địa chỉ con trỏ.
            */
            double *tmp = u;
            u = u_tmp;
            u_tmp = tmp;
        }

        /*
            Sau khi swap, kết quả cuối nằm ở con trỏ u hiện tại.
            target update from copy đúng mảng u hiện tại từ GPU về CPU.
        */
        #pragma omp target update from(u[0:size])
    }

    double end = omp_get_wtime();

    printf("[target data]   checksum = %lf\n", checksum(n, u));

    free(u);
    free(u_tmp);

    return end - start;
}

int main(int argc, char **argv) {
    int n = N_DEFAULT;
    int nsteps = NSTEPS_DEFAULT;

    if (argc >= 2) {
        n = atoi(argv[1]);
    }

    if (argc >= 3) {
        nsteps = atoi(argv[2]);
    }

    printf("Heat Diffusion 2D - Five Point Stencil\n");
    printf("n      = %d\n", n);
    printf("nsteps = %d\n\n", nsteps);

    // Kiểm tra target region có chạy trên GPU không
    int is_device = 0;

    #pragma omp target map(from: is_device)
    {
        is_device = !omp_is_initial_device();
    }

    printf("OpenMP target runs on: %s\n\n", is_device ? "GPU DEVICE" : "HOST CPU");

    // Warm-up nhỏ để giảm ảnh hưởng khởi động GPU/runtime
    #pragma omp target
    { }

    double time_map_each_step = run_map_each_step(n, nsteps);
    double time_target_data = run_target_data_region(n, nsteps);

    printf("\nRuntime map each step = %lf seconds\n", time_map_each_step);
    printf("Runtime target data   = %lf seconds\n", time_target_data);

    if (time_target_data > 0.0) {
        printf("Speedup = %lf x\n", time_map_each_step / time_target_data);
    }

    return 0;
}

//RUN:
//nvc++ -mp=gpu -O2 heat_diffusion_2d.cpp -o heat2d
//export OMP_TARGET_OFFLOAD=mandatory
//./heat2d
// ./heat2d 2000 100
// ./heat2d 4096 100