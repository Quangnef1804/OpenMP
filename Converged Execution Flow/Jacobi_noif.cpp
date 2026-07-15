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

    printf("Jacobi NO-IF version\n");
    printf("N = %d\n", N);
    printf("STEPS = %d\n\n", steps);

    double *A = (double *)malloc(N * N * sizeof(double));
    double *b = (double *)malloc(N * sizeof(double));
    double *xold = (double *)malloc(N * sizeof(double));
    double *xnew = (double *)malloc(N * sizeof(double));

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
    printf("Ran on: %s\n\n", is_device ? "DEVICE" : "HOST");

    double start_time = 0.0;
    double end_time = 0.0;

    // Đưa dữ liệu lên GPU một lần và giữ lại trong suốt quá trình lặp
    #pragma omp target data map(to: A[0:N*N], b[0:N], xold[0:N], xnew[0:N])
    {
        // Warm-up: chạy một target region nhỏ trước khi đo thời gian
        // để giảm ảnh hưởng của overhead khởi động GPU/runtime.
        #pragma omp target
        { }

        start_time = omp_get_wtime();

        for (int step = 0; step < steps; step++) {
            #pragma omp target
            #pragma omp loop
            for (int i = 0; i < N; i++) {
                xnew[i] = 0.0;

                for (int j = 0; j < N; j++) {
                    // Bản không if: tất cả lane đều thực hiện cùng công thức.
                    // Khi i == j, biểu thức (double)(i != j) = 0.0 nên cộng thêm 0.
                    // Cách này giảm rẽ nhánh, nhưng làm thêm phép nhân với 0 hoặc 1.
                    xnew[i] += A[i * N + j] * xold[j] * (double)(i != j);
                }

                xnew[i] = (b[i] - xnew[i]) / A[i * N + i];
            }

            // Hoán đổi con trỏ để nghiệm mới trở thành nghiệm cũ ở vòng sau
            double *tmp = xold;
            xold = xnew;
            xnew = tmp;
        }

        // Sau swap, nghiệm mới nhất nằm ở xold
        #pragma omp target update from(xold[0:N])

        end_time = omp_get_wtime();
    }

    printf("Runtime NO-IF version = %f seconds\n", end_time - start_time);
    //printf("xold[0] = %f\n", xold[0]);

    free(A);
    free(b);
    free(xold);
    free(xnew);

    return 0;
}

//Run:
//nvc++ -mp=gpu Jacobi_noif.cpp -o r1
//./r1