// ============================================================================
// V1 — K-means Image Segmentation: SEQUENTIAL CPU (baseline, 1 luồng)

// Build:  g++ -O3 -std=c++17 kmeans_v1_sequential.cpp -o v1
// Run:./v1 ../data/input/test512.ppm out_v1.ppm 8 30 0.3
// ============================================================================
#include "kmeans_common.hpp"
#include <limits>

// Mỗi vòng: Assign (gán pixel vào centroid gần nhất) + Update (trung bình cụm).
static void kmeans_v1(const std::vector<float>& px, std::vector<float>& cen,
                      std::vector<int>& lab, int n, int K, int iters) {
    lab.assign(n, 0);
    std::vector<double> sum((size_t)K*F);
    std::vector<int>    cnt(K);

    for (int it = 0; it < iters; ++it) {
        // --- Assign ---
        // (A) vòng ngoài: duyệt từng pixel
        for (int p = 0; p < n; ++p) { 
            size_t pf = (size_t)p*F;
            float best = std::numeric_limits<float>::max();
            int   bk = 0;

            // (B) vòng giữa: so với k tâm cụm -> Tính khoảng cách px đến centroid k
            for (int k = 0; k < K; ++k) {
                size_t cf = (size_t)k*F; 
                float d = 0;

                // (C) vòng trong: tính trên F đặc trưng
                for (int j = 0; j < F; ++j) { 
                    float e = px[pf+j]-cen[cf+j]; 
                    d += e*e; 
                }

                if (d < best) { best = d; bk = k; } //Chọn cụm gần nhất
            }
            lab[p] = bk; // ghi kết quả
        }

        // --- Update ---
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int p = 0; p < n; ++p) {
            int k = lab[p]; 
            size_t pf=(size_t)p*F, cf=(size_t)k*F;
            for (int j = 0; j < F; ++j) sum[cf+j] += px[pf+j];
            cnt[k]++;
        }
        for (int k = 0; k < K; ++k) {
            if (!cnt[k]) continue;
            size_t cf=(size_t)k*F;
            for (int j = 0; j < F; ++j) cen[cf+j] = (float)(sum[cf+j]/cnt[k]);
        }
    }
}

int main(int argc, char** argv) {
    return run_segmentation("V1 sequential", kmeans_v1, argc, argv);
}
