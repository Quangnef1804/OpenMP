// ============================================================================
// V3 — K-means Image Segmentation: OpenMP GPU BASIC (naive offload)

// Build: nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 kmeans_v3_gpu_basic.cpp -o v3
// RUN: ./v3 ../data/input/test512.ppm out_v3.ppm 8 30 0.3
// ============================================================================
#include "kmeans_common.hpp"

static void kmeans_v3(const std::vector<float>& pixels, std::vector<float>& centroids,
                      std::vector<int>& labels, int n, int K, int iters) {
    labels.assign(n, 0);
    const float* px = pixels.data();
    const float* cen = centroids.data();
    int* lab = labels.data();
    const int Ff = F, Kk = K;
    std::vector<double> sum((size_t)K*F);
    std::vector<int>    cnt(K);

    for (int it = 0; it < iters; ++it) {
        // --- Assign trên GPU: copy pixels+centroids LÊN, labels VỀ (mỗi vòng) ---
        #pragma omp target teams distribute parallel for \
                map(to: px[0:n*Ff], cen[0:Kk*Ff]) map(from: lab[0:n])
        for (int p = 0; p < n; ++p) {
            int pf = p*Ff;
            float best = 1.0e30f;
            int   bk = 0;
            for (int k = 0; k < Kk; ++k) {
                int cf = k*Ff; float d = 0;
                for (int j = 0; j < Ff; ++j) { 
                    float e = px[pf+j]-cen[cf+j]; 
                    d += e*e; 
                }
                if (d < best) { 
                    best = d; 
                    bk = k; 
                }
            }
            lab[p] = bk;
        }
        // --- Update trên CPU (tuần tự) ---
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int p = 0; p < n; ++p) {
            int k = lab[p]; size_t pf=(size_t)p*F, cf=(size_t)k*F;
            for (int j = 0; j < F; ++j) sum[cf+j] += px[pf+j];
            cnt[k]++;
        }
        for (int k = 0; k < K; ++k) {
            if (!cnt[k]) continue;
            size_t cf=(size_t)k*F;
            for (int j = 0; j < F; ++j) centroids[cf+j] = (float)(sum[cf+j]/cnt[k]);
        }
    }
}

int main(int argc, char** argv) {
    return run_segmentation("V3 gpu-basic", kmeans_v3, argc, argv);
}
