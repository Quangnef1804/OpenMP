// ============================================================================
// V2 — K-means Image Segmentation: OpenMP CPU (parallel for + array reduction)

// Build:  g++ -O3 -std=c++17 -fopenmp kmeans_v2_openmp_cpu.cpp -o v2
// Run: OMP_NUM_THREADS=16 ./v2 ../data/input/test512.ppm out_v2.ppm 8 30 0.3
// ============================================================================
#include "kmeans_common.hpp"
#include <limits>

// Assign + tích lũy gộp 1 vòng song song; UPDATE dùng ARRAY REDUCTION để
// tránh race condition khi nhiều thread cộng dồn cùng một cụm.
static void kmeans_v2(const std::vector<float>& px, std::vector<float>& cen,
                      std::vector<int>& lab, int n, int K, int iters) {
    lab.assign(n, 0);
    std::vector<double> sum((size_t)K*F);
    std::vector<int>    cnt(K);
    
    const float* p_px = px.data();
    const float* p_cen = cen.data();
    int* p_lab = lab.data();

    for (int it = 0; it < iters; ++it) {
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        double* psum = sum.data();
        int*    pcnt = cnt.data();
        const int KF = K*F;

        #pragma omp parallel for schedule(static) \
                reduction(+:psum[:KF]) reduction(+:pcnt[:K])
        for (int p = 0; p < n; ++p) {
            size_t pf = (size_t)p*F;
            float best = std::numeric_limits<float>::max();
            int   bk = 0;
            for (int k = 0; k < K; ++k) {
                size_t cf = (size_t)k*F; float d = 0;
                for (int j = 0; j < F; ++j) { 
                    float e = p_px[pf+j]-p_cen[cf+j]; 
                    d += e*e; 
                }
                if (d < best) { 
                    best = d; 
                    bk = k; 
                }
            }
            p_lab[p] = bk;
            size_t bf = (size_t)bk*F;
            for (int j = 0; j < F; ++j) psum[bf+j] += p_px[pf+j];
            pcnt[bk]++;
        }

        for (int k = 0; k < K; ++k) {
            if (!cnt[k]) continue;
            size_t cf=(size_t)k*F;
            for (int j = 0; j < F; ++j) cen[cf+j] = (float)(sum[cf+j]/cnt[k]);
        }
    }
}

int main(int argc, char** argv) {
    return run_segmentation("V2 openmp-cpu", kmeans_v2, argc, argv);
}
