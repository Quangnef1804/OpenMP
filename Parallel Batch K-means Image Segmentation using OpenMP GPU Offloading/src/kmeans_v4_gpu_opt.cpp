// ============================================================================
// V4 — K-means Image Segmentation: OpenMP GPU OPTIMIZED

// Build: nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 kmeans_v4_gpu_opt.cpp -o v4
// RUN: ./v4 ../data/input/test512.ppm out_v4.ppm 8 30 0.3
// ============================================================================
#include "kmeans_common.hpp"

static void kmeans_v4(const std::vector<float>& pixels, std::vector<float>& centroids,
                      std::vector<int>& labels, int n, int K, int iters) {
    labels.assign(n, 0);
    const float* px = pixels.data();
    float* cen = centroids.data();
    int* lab = labels.data();
    const int Ff = F, Kk = K, KF = K*F;
    std::vector<double> sum(KF);
    std::vector<int>    cnt(K);
    double* psum = sum.data();
    int*    pcnt = cnt.data();

    // pixels: to (1 lần). centroids: tofrom. labels: from (cuối). sum/cnt: alloc trên GPU.
    #pragma omp target data map(to: px[0:n*Ff]) map(tofrom: cen[0:KF]) \
                            map(from: lab[0:n]) map(alloc: psum[0:KF], pcnt[0:Kk])
    {
        for (int it = 0; it < iters; ++it) {
            // Reset accumulator trên GPU.
            #pragma omp target teams distribute parallel for
            for (int i = 0; i < KF; ++i) psum[i] = 0.0;
            #pragma omp target teams distribute parallel for
            for (int k = 0; k < Kk; ++k) pcnt[k] = 0;

            // Assign + tích lũy trên GPU (ATOMIC để tránh race condition).
            #pragma omp target teams distribute parallel for
            for (int p = 0; p < n; ++p) {
                int pf = p*Ff;
                float best = 1.0e30f;
                int   bk = 0;
                for (int k = 0; k < Kk; ++k) {
                    int cf = k*Ff; float d = 0;
                    for (int j = 0; j < Ff; ++j) { float e = px[pf+j]-cen[cf+j]; d += e*e; }
                    if (d < best) { best = d; bk = k; }
                }
                lab[p] = bk;
                int bf = bk*Ff;
                for (int j = 0; j < Ff; ++j) {
                    #pragma omp atomic update
                    psum[bf+j] += px[pf+j];
                }
                #pragma omp atomic update
                pcnt[bk] += 1;
            }

            // Update centroid trên GPU (mỗi thread một cụm).
            #pragma omp target teams distribute parallel for
            for (int k = 0; k < Kk; ++k) {
                if (pcnt[k] == 0) continue;
                int cf = k*Ff;
                for (int j = 0; j < Ff; ++j) cen[cf+j] = (float)(psum[cf+j]/pcnt[k]);
            }
        }
    } // ra khỏi target data: centroids + labels tự về host
}

int main(int argc, char** argv) {
    return run_segmentation("V4 gpu-opt", kmeans_v4, argc, argv);
}
