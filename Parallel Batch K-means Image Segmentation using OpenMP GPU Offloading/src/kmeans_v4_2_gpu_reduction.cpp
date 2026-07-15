// ============================================================================
// V4.2 — GIỐNG HỆT V4 (target data giữ dữ liệu trên GPU), chỉ khác:
//        bước cộng dồn ở UPDATE dùng ARRAY REDUCTION thay cho ATOMIC.
// Mục đích: so trực tiếp reduction vs atomic trên GPU (mọi thứ khác giữ nguyên).
//
// Build (WSL, NVIDIA HPC SDK):
//   export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH
//   export OMP_TARGET_OFFLOAD=mandatory
//   nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 -Minfo=mp kmeans_v4_2_gpu_reduction.cpp -o v4_2
// Run:    ./v4_2 <input.ppm> <output.ppm> [K=8] [iters=30] [sw=0.3]
// In ra:  K, iterations, time_run, SSE/inertia, centroid[k]=[R,G,B,x,y],
//         cluster_counts, va --- additional --- (image w/h, num_pixels).
// ============================================================================
#include "kmeans_common.hpp"

static void kmeans_v4_2(const std::vector<float>& pixels, std::vector<float>& centroids,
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

            // Assign + tích lũy trên GPU. KHÁC V4: dùng REDUCTION (thay cho atomic).
            #pragma omp target teams distribute parallel for \
                    reduction(+:psum[0:KF]) reduction(+:pcnt[0:Kk])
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
                for (int j = 0; j < Ff; ++j) psum[bf+j] += px[pf+j];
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
    return run_segmentation("V4.2 gpu-reduction", kmeans_v4_2, argc, argv);
}
