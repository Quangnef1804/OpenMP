// ============================================================================
// benchmark.cpp — đo hiệu năng V1/V2/V3/V4 trên nhiều EXPERIMENT.
// Phần phụ trợ (I/O, sinh ảnh, feature, init, đo khớp) dùng chung kmeans_common.hpp;
// file này giữ 4 THUẬT TOÁN + logic đo và ghi CSV.
//
// Chạy 2 nhóm experiment:
//   group "size": đổi kích thước ảnh {512,1024,2048,4096}, K=8, iters=30
//   group "K":    đổi số cụm K {4,8,16,32} tại ảnh 2048x2048, iters=30
//
// Build (WSL, NVIDIA HPC SDK — vì có bản GPU):
//   export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH
//   export OMP_TARGET_OFFLOAD=mandatory
//   nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 benchmark.cpp -o benchmark
// Run:    ./benchmark [csv] [image_prefix]
//   - không prefix: tự sinh ảnh tổng hợp (mặc định)
//   - có prefix:    nạp ảnh thật {prefix}{size}.ppm, vd ../data/input/pic_00_
// ============================================================================
#include "kmeans_common.hpp"
#include <limits>
#include <omp.h>

// ============================ 4 thuật toán K-means ============================
static void kmeans_v1(const std::vector<float>& px, std::vector<float>& cen,
                      std::vector<int>& lab, int n, int K, int iters) {
    lab.assign(n,0); std::vector<double> sum((size_t)K*F); std::vector<int> cnt(K);
    for (int it=0;it<iters;++it){
        for (int p=0;p<n;++p){ size_t pf=(size_t)p*F; float bd=std::numeric_limits<float>::max(); int bk=0;
            for(int k=0;k<K;++k){ size_t cf=(size_t)k*F; float d=0; for(int j=0;j<F;++j){float e=px[pf+j]-cen[cf+j];d+=e*e;} if(d<bd){bd=d;bk=k;} }
            lab[p]=bk; }
        std::fill(sum.begin(),sum.end(),0.0); std::fill(cnt.begin(),cnt.end(),0);
        for (int p=0;p<n;++p){ int k=lab[p]; size_t pf=(size_t)p*F, cf=(size_t)k*F; for(int j=0;j<F;++j) sum[cf+j]+=px[pf+j]; cnt[k]++; }
        for (int k=0;k<K;++k){ if(!cnt[k])continue; size_t cf=(size_t)k*F; for(int j=0;j<F;++j) cen[cf+j]=(float)(sum[cf+j]/cnt[k]); }
    }
}
static void kmeans_v2(const std::vector<float>& px, std::vector<float>& cen,
                      std::vector<int>& lab, int n, int K, int iters) {
    lab.assign(n,0); std::vector<double> sum((size_t)K*F); std::vector<int> cnt(K);
    const float* p_px=px.data(); const float* p_cen=cen.data(); int* p_lab=lab.data();
    for (int it=0;it<iters;++it){
        std::fill(sum.begin(),sum.end(),0.0); std::fill(cnt.begin(),cnt.end(),0);
        double* psum=sum.data(); int* pcnt=cnt.data(); const int KF=K*F;
        #pragma omp parallel for schedule(static) reduction(+:psum[:KF]) reduction(+:pcnt[:K])
        for (int p=0;p<n;++p){ size_t pf=(size_t)p*F; float bd=std::numeric_limits<float>::max(); int bk=0;
            for(int k=0;k<K;++k){ size_t cf=(size_t)k*F; float d=0; for(int j=0;j<F;++j){float e=p_px[pf+j]-p_cen[cf+j];d+=e*e;} if(d<bd){bd=d;bk=k;} }
            p_lab[p]=bk; size_t bf=(size_t)bk*F; for(int j=0;j<F;++j) psum[bf+j]+=p_px[pf+j]; pcnt[bk]++; }
        for (int k=0;k<K;++k){ if(!cnt[k])continue; size_t cf=(size_t)k*F; for(int j=0;j<F;++j) cen[cf+j]=(float)(sum[cf+j]/cnt[k]); }
    }
}
static void kmeans_v3(const std::vector<float>& pixels, std::vector<float>& centroids,
                      std::vector<int>& labels, int n, int K, int iters) {
    labels.assign(n,0); const float* px=pixels.data(); const float* cen=centroids.data(); int* lab=labels.data();
    const int Ff=F,Kk=K; std::vector<double> sum((size_t)K*F); std::vector<int> cnt(K);
    for (int it=0;it<iters;++it){
        #pragma omp target teams distribute parallel for map(to: px[0:n*Ff], cen[0:Kk*Ff]) map(from: lab[0:n])
        for (int p=0;p<n;++p){ int pf=p*Ff; float bd=1.0e30f; int bk=0;
            for(int k=0;k<Kk;++k){ int cf=k*Ff; float d=0; for(int j=0;j<Ff;++j){float e=px[pf+j]-cen[cf+j];d+=e*e;} if(d<bd){bd=d;bk=k;} }
            lab[p]=bk; }
        std::fill(sum.begin(),sum.end(),0.0); std::fill(cnt.begin(),cnt.end(),0);
        for (int p=0;p<n;++p){ int k=lab[p]; size_t pf=(size_t)p*F, cf=(size_t)k*F; for(int j=0;j<F;++j) sum[cf+j]+=px[pf+j]; cnt[k]++; }
        for (int k=0;k<K;++k){ if(!cnt[k])continue; size_t cf=(size_t)k*F; for(int j=0;j<F;++j) centroids[cf+j]=(float)(sum[cf+j]/cnt[k]); }
    }
}
static void kmeans_v4(const std::vector<float>& pixels, std::vector<float>& centroids,
                      std::vector<int>& labels, int n, int K, int iters) {
    labels.assign(n,0); const float* px=pixels.data(); float* cen=centroids.data(); int* lab=labels.data();
    const int Ff=F,Kk=K,KF=K*F; std::vector<double> sum(KF); std::vector<int> cnt(K);
    double* psum=sum.data(); int* pcnt=cnt.data();
    #pragma omp target data map(to: px[0:n*Ff]) map(tofrom: cen[0:KF]) map(from: lab[0:n]) map(alloc: psum[0:KF], pcnt[0:Kk])
    {
        for (int it=0;it<iters;++it){
            #pragma omp target teams distribute parallel for
            for (int i=0;i<KF;++i) psum[i]=0.0;
            #pragma omp target teams distribute parallel for
            for (int k=0;k<Kk;++k) pcnt[k]=0;
            #pragma omp target teams distribute parallel for
            for (int p=0;p<n;++p){ int pf=p*Ff; float bd=1.0e30f; int bk=0;
                for(int k=0;k<Kk;++k){ int cf=k*Ff; float d=0; for(int j=0;j<Ff;++j){float e=px[pf+j]-cen[cf+j];d+=e*e;} if(d<bd){bd=d;bk=k;} }
                lab[p]=bk; int bf=bk*Ff;
                for(int j=0;j<Ff;++j){
                    #pragma omp atomic update
                    psum[bf+j]+=px[pf+j]; }
                #pragma omp atomic update
                pcnt[bk]+=1; }
            #pragma omp target teams distribute parallel for
            for (int k=0;k<Kk;++k){ if(pcnt[k]==0) continue; int cf=k*Ff; for(int j=0;j<Ff;++j) cen[cf+j]=(float)(psum[cf+j]/pcnt[k]); }
        }
    }
}

// ============================ Chạy 1 experiment ============================
struct Row { std::string group; int w,h,n,K,iters; std::string ver; double ms,speedup,thr,match; };

static void run_experiment(const std::string& group, int w, int h, int K, int iters,
                           float sw, const std::string& prefix, std::vector<Row>& out) {
    // prefix rỗng -> sinh ảnh tổng hợp; ngược lại nạp {prefix}{w}.ppm (ảnh thật).
    Image img = prefix.empty() ? generate_test_image(w, h, 1)
                               : load_ppm(prefix + std::to_string(w) + ".ppm");
    w = img.width; h = img.height;
    int n = w*h;
    auto feats = extract_features(img, sw);

    auto measure = [&](KmeansFn fn) -> std::pair<double,std::vector<int>> {
        auto cen = init_centroids(feats, n, K); std::vector<int> lab;
        Timer t; t.start(); fn(feats, cen, lab, n, K, iters);
        return { t.ms(), lab };
    };

    std::printf("[exp %s] %dx%d K=%d iters=%d\n", group.c_str(), w, h, K, iters);
    auto [t1,lab1] = measure(kmeans_v1);
    auto [t2,lab2] = measure(kmeans_v2);
    { auto c=init_centroids(feats,n,K); std::vector<int> l; kmeans_v3(feats,c,l,n,K,1); } // warm-up GPU
    auto [t3,lab3] = measure(kmeans_v3);
    auto [t4,lab4] = measure(kmeans_v4);

    auto push = [&](const char* v, double ms, const std::vector<int>& lab, bool ref){
        double thr = (double)n*iters/(ms/1000.0)/1e6;
        double sp  = ref ? 1.0 : (t1/ms);
        double mt  = ref ? 1.0 : label_agreement(lab1, lab, n);
        out.push_back({group,w,h,n,K,iters,v,ms,sp,thr,mt});
        std::printf("   %-13s %9.2f ms  speedup %6.2f  thr %8.2f  match %.4f\n", v, ms, sp, thr, mt);
    };
    push("V1-seq",       t1, lab1, true);
    push("V2-omp",       t2, lab2, false);
    push("V3-gpu-basic", t3, lab3, false);
    push("V4-gpu-opt",   t4, lab4, false);
}

int main(int argc, char** argv) {
    const std::string csv    = (argc>1)?argv[1]:"benchmark.csv";
    const std::string prefix = (argc>2)?argv[2]:"";  // vd: ../data/input/pic_00_  (đọc ảnh thật)
    const float sw = 0.3f; const int iters = 30;
    std::vector<Row> rows;

    for (int s : {512,1024,2048,4096}) run_experiment("size", s, s, 8, iters, sw, prefix, rows);
    for (int K : {4,8,16,32})          run_experiment("K", 2048, 2048, K, iters, sw, prefix, rows);

    std::ofstream f(csv);
    f << "group,image_w,image_h,num_pixels,K,iters,version,time_ms,speedup,throughput_Mpix_it_s,match_v1\n";
    for (auto& r : rows)
        f << r.group << "," << r.w << "," << r.h << "," << r.n << "," << r.K << "," << r.iters
          << "," << r.ver << "," << r.ms << "," << r.speedup << "," << r.thr << "," << r.match << "\n";
    std::printf("Da ghi %zu dong vao %s\n", rows.size(), csv.c_str());
    return 0;
}
