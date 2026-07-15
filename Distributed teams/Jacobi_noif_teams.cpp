#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

#define N_DEFAULT 100000
#define STEPS_DEFAULT 100

// Khởi tạo ma trận A đối xứng và chéo trội để Jacobi ổn định hơn
void initializeProblem(int N, double *A, double *b, double *xold, double *xnew) {
    for (int i = 0; i < N * N; i++) {
        A[i] = 0.0;
    }

    // Tạo ma trận đối xứng
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            double value = 1.0 / (double)(N * 10);
            A[i * N + j] = value;
            A[j * N + i] = value;
        }
    }

    // Làm phần tử đường chéo lớn hơn để ma trận chéo trội
    for (int i = 0; i < N; i++) {
        A[i * N + i] = 2.0;
    }

    // Giả sử nghiệm đúng x = [1, 1, 1, ...]
    // Khi đó b = A * x, tức b[i] là tổng hàng i của A
    for (int i = 0; i < N; i++) {
        b[i] = 0.0;
        xold[i] = 0.0;
        xnew[i] = 0.0;

        for (int j = 0; j < N; j++) {
            b[i] += A[i * N + j];
        }
    }
}

int main(int argc, char **argv) {
    int N = N_DEFAULT;
    int steps = STEPS_DEFAULT;

    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) steps = atoi(argv[2]);

    printf("Jacobi NO-IF version with target teams distribute parallel for\n");
    printf("N = %d\n", N);
    printf("STEPS = %d\n\n", steps);

    // printf("Number of OpenMP target devices: %d\n", omp_get_num_devices());
    // printf("Default target device: %d\n\n", omp_get_default_device());

    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *b = (double *)malloc((size_t)N * sizeof(double));
    double *xold = (double *)malloc((size_t)N * sizeof(double));
    double *xnew = (double *)malloc((size_t)N * sizeof(double));

    if (A == NULL || b == NULL || xold == NULL || xnew == NULL) {
        printf("Loi: khong cap phat duoc bo nho.\n");
        return 1;
    }

    initializeProblem(N, A, b, xold, xnew);

    // Kiểm tra chương trình có thật sự chạy trên GPU không
    int is_device = 0;

    #pragma omp target map(from: is_device)
    {
        is_device = !omp_is_initial_device();
    }

    printf("Ran on: %s\n\n", is_device ? "DEVICE / GPU" : "HOST / CPU");

    double start_time = 0.0;
    double end_time = 0.0;

    /*
        target data:
            Đưa dữ liệu lên GPU một lần và giữ lại trong suốt quá trình lặp.

        map(to: A[0:N*N], b[0:N]):
            A và b chỉ cần copy từ CPU lên GPU.

        map(tofrom: xold[0:N], xnew[0:N]):
            xold và xnew được dùng để cập nhật qua nhiều bước lặp.
    */
    #pragma omp target data \
        map(to: A[0:(size_t)N*N], b[0:N]) \
        map(tofrom: xold[0:N], xnew[0:N])
    {
        // Warm-up: chạy một target region nhỏ trước khi đo thời gian
        #pragma omp target
        { }

        start_time = omp_get_wtime();

        for (int step = 0; step < steps; step++) {

            /*
                target:
                    chạy vùng tính toán trên thiết bị target, ví dụ GPU

                teams:
                    tạo nhiều team trên GPU

                distribute:
                    chia các iteration của vòng lặp i cho các team

                parallel for:
                    trong mỗi team, chia tiếp các iteration cho các thread

                Đây là bản explicit hơn so với:
                    #pragma omp target
                    #pragma omp loop
            */
            #pragma omp target teams distribute parallel for
            for (int i = 0; i < N; i++) {
                double sum = 0.0;

                for (int j = 0; j < N; j++) {
                    /*
                        Bản no-if:
                        Khi i == j, biểu thức (double)(i != j) = 0.0,
                        nên phần tử đường chéo không đóng góp vào sum.

                        Cách này tránh if, giúp giảm branch divergence trên GPU.
                    */
                    sum += A[i * N + j] * xold[j] * (double)(i != j);
                }

                xnew[i] = (b[i] - sum) / A[i * N + i];
            }

            /*
                Hoán đổi con trỏ trên host.

                Vì xold và xnew đều đã được map trong target data region,
                các target region tiếp theo vẫn dùng dữ liệu tương ứng trên device.
            */
            double *tmp = xold;
            xold = xnew;
            xnew = tmp;
        }

        // Sau swap, nghiệm mới nhất nằm ở xold
        #pragma omp target update from(xold[0:N])

        end_time = omp_get_wtime();
    }

    printf("Runtime NO-IF with teams distribute parallel for = %f seconds\n",
           end_time - start_time);

    // printf("xold[0] = %f\n", xold[0]);
    // printf("xold[N-1] = %f\n", xold[N - 1]);

    free(A);
    free(b);
    free(xold);
    free(xnew);

    return 0;
}

//Run:
//nvc++ -mp=gpu Jacobi_noif_teams.cpp -o r1
//./r1