#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>

#define N_DEFAULT 8000
#define STEPS_DEFAULT 100

// Khởi tạo ma trận A đối xứng và chéo trội để Jacobi ổn định hơn
void initializeProblem(int N, double *A, double *b, double *xold, double *xnew) {
    // Khởi tạo A = 0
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

// Phiên bản 1: Không dùng if, dùng biểu thức (double)(i != j)
double run_no_if_version(int N, int steps, double *A, double *b, double *xold, double *xnew) {
    double start_time, end_time;

    #pragma omp target data map(to: A[0:N*N], b[0:N], xold[0:N], xnew[0:N])
    {
        start_time = omp_get_wtime();

        for (int step = 0; step < steps; step++) {

            #pragma omp target
            #pragma omp loop
            for (int i = 0; i < N; i++) {
                xnew[i] = (double)0.0;

                for (int j = 0; j < N; j++) {
                    /*
                        Không dùng if.
                        Nếu i != j thì nhân với 1.0.
                        Nếu i == j thì nhân với 0.0.
                    */
                    xnew[i] += A[i * N + j] * xold[j] * (double)(i != j);
                }

                xnew[i] = (b[i] - xnew[i]) / A[i * N + i];
            }

            // Hoán đổi con trỏ để vòng sau dùng nghiệm mới làm nghiệm cũ
            double *tmp = xold;
            xold = xnew;
            xnew = tmp;
        }

        // Sau swap, nghiệm mới nhất nằm ở xold
        #pragma omp target update from(xold[0:N])

        end_time = omp_get_wtime();
    }

    return end_time - start_time;
}

// Phiên bản 2: Có dùng if
double run_if_version(int N, int steps, double *A, double *b, double *xold, double *xnew) {
    double start_time, end_time;

    #pragma omp target data map(to: A[0:N*N], b[0:N], xold[0:N], xnew[0:N])
    {
        start_time = omp_get_wtime();

        for (int step = 0; step < steps; step++) {

            #pragma omp target
            #pragma omp loop
            for (int i = 0; i < N; i++) {
                xnew[i] = (double)0.0;

                for (int j = 0; j < N; j++) {
                    /*
                        Có if.
                        Khi i == j thì bỏ qua phần tử đường chéo.
                    */
                    if (i != j) {
                        xnew[i] += A[i * N + j] * xold[j];
                    }
                }

                xnew[i] = (b[i] - xnew[i]) / A[i * N + i];
            }

            // Hoán đổi con trỏ để tránh copy cả mảng
            double *tmp = xold;
            xold = xnew;
            xnew = tmp;
        }

        // Sau swap, nghiệm mới nhất nằm ở xold
        #pragma omp target update from(xold[0:N])

        end_time = omp_get_wtime();
    }

    return end_time - start_time;
}

int main(int argc, char **argv) {
    int N = N_DEFAULT;
    int steps = STEPS_DEFAULT;

    if (argc >= 2) {
        N = atoi(argv[1]);
    }

    if (argc >= 3) {
        steps = atoi(argv[2]);
    }

    printf("N = %d\n", N);
    printf("STEPS = %d\n\n", steps);

    double *A = (double *)malloc(N * N * sizeof(double));
    double *b = (double *)malloc(N * sizeof(double));

    double *xold_if = (double *)malloc(N * sizeof(double));
    double *xnew_if = (double *)malloc(N * sizeof(double));

    double *xold_no_if = (double *)malloc(N * sizeof(double));
    double *xnew_no_if = (double *)malloc(N * sizeof(double));

    if (A == NULL || b == NULL || xold_if == NULL || xnew_if == NULL ||
        xold_no_if == NULL || xnew_no_if == NULL) {
        printf("Loi: khong cap phat duoc bo nho.\n");
        return 1;
    }

    // Khởi tạo dữ liệu cho phiên bản có if
    initializeProblem(N, A, b, xold_if, xnew_if);

    // Copy trạng thái ban đầu sang phiên bản không if
    for (int i = 0; i < N; i++) {
        xold_no_if[i] = xold_if[i];
        xnew_no_if[i] = xnew_if[i];
    }

    // Kiểm tra có thật sự chạy trên GPU không
    int is_device = 0;

    #pragma omp target map(from: is_device)
    {
        is_device = !omp_is_initial_device();
    }

    printf("Ran on: %s\n\n", is_device ? "DEVICE" : "HOST");

    double time_no_if = run_no_if_version(N, steps, A, b, xold_no_if, xnew_no_if);
    double time_if = run_if_version(N, steps, A, b, xold_if, xnew_if);

    printf("Runtime no-if version = %f seconds\n", time_no_if);
    printf("Runtime if version    = %f seconds\n", time_if);

    if (time_no_if > 0.0) {
        printf("Speed ratio if/no-if  = %f\n", time_if / time_no_if);
    }

    free(A);
    free(b);
    free(xold_if);
    free(xnew_if);
    free(xold_no_if);
    free(xnew_no_if);

    return 0;
}

//Run:
//export OMP_TARGET_OFFLOAD=mandatory
//nvc++ -mp=gpu Compare_if_noif.cpp -o r
// ./r