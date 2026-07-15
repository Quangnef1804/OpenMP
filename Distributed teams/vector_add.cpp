#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define N 400000

int main(void)
{
    float *A = (float *)malloc(N * sizeof(float));
    float *B = (float *)malloc(N * sizeof(float));
    float *C = (float *)malloc(N * sizeof(float));

    if (A == NULL || B == NULL || C == NULL) {
        printf("Memory allocation failed.\n");
        return 1;
    }

    // Khởi tạo dữ liệu
    for (int i = 0; i < N; i++) {
        A[i] = (float)i;
        B[i] = (float)(2 * i);
        C[i] = 0.0f;
    }

    // Kiểm tra chương trình có thật sự chạy trên GPU không
    int is_device = 0;
    #pragma omp target map(from: is_device)
    {
        is_device = !omp_is_initial_device();
    }
    printf("Ran on: %s\n\n", is_device ? "DEVICE" : "HOST");

    double start_time = 0.0;
    double end_time = 0.0;

    start_time = omp_get_wtime();

    /*
        target: chuyển vùng tính toán sang thiết bị target, ví dụ GPU
        teams: tạo nhiều team trên GPU
        distribute: chia các vòng lặp cho các team khác nhau

        map(to: A[0:N], B[0:N]):
            copy A và B từ CPU sang GPU

        map(from: C[0:N]):
            copy C từ GPU về CPU sau khi tính xong
    */
    #pragma omp target teams distribute map(to: A[0:N], B[0:N]) map(from: C[0:N])
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }

    end_time = omp_get_wtime();

    printf("Runtime IF version = %f seconds\n\n", end_time - start_time);

    // Kiểm tra kết quả
    int errors = 0;

    for (int i = 0; i < N; i++) {
        float expected = A[i] + B[i];

        if (fabs(C[i] - expected) > 1e-5) {
            errors++;

            if (errors < 10) {
                printf("Error at index %d: C[%d] = %f, expected = %f\n",
                       i, i, C[i], expected);
            }
        }
    }

    if (errors == 0) {
        printf("Vector addition completed successfully.\n");
    } else {
        printf("Vector addition failed with %d errors.\n", errors);
    }

    // In thử một vài kết quả đầu
    // for (int i = 0; i < 10; i++) {
    //     printf("C[%d] = A[%d] + B[%d] = %.1f + %.1f = %.1f\n",
    //            i, i, i, A[i], B[i], C[i]);
    // }

    free(A);
    free(B);
    free(C);

    return 0;
}

//Run:
//export OMP_TARGET_OFFLOAD=mandatory
//nvc++ -mp=gpu vector_add.cpp -o r
// ./r