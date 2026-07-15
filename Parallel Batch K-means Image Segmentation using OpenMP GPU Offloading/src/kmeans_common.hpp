// ============================================================================
// kmeans_common.hpp — TẤT CẢ phần phụ trợ dùng chung (header-only).
// Gồm: PPM I/O, trích đặc trưng, init centroid, dựng ảnh segmented, đo lỗi,
//      Timer, sinh ảnh test, và driver run_segmentation() để in kết quả.
//
// Nhờ file này, mỗi file V1..V4 chỉ cần chứa THUẬT TOÁN + main gọn 1 dòng.
// Vẫn biên dịch độc lập: chỉ cần 1 file .cpp + header này (không link thêm).
// ============================================================================
#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <random>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

// Feature mỗi pixel = [R, G, B, x, y]
constexpr int F = 5;

// Chữ ký chung của mọi phiên bản K-means.
//   pixels[n*F] (in) | centroids[K*F] (in/out) | labels[n] (out)
using KmeansFn = void(*)(const std::vector<float>& pixels,
                         std::vector<float>& centroids,
                         std::vector<int>& labels,
                         int num_pixels, int K, int iters);

// --------------------------- Ảnh & PPM (P6) I/O ---------------------------
struct Image { int width = 0, height = 0; std::vector<uint8_t> data; };

inline void skip_ws_comments(std::istream& is) {
    for (;;) {
        int c = is.peek();
        if (c == '#') { std::string t; std::getline(is, t); }
        else if (c==' '||c=='\t'||c=='\n'||c=='\r') is.get();
        else break;
    }
}
inline Image load_ppm(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Khong mo duoc file: " + path);
    std::string magic; is >> magic;
    if (magic != "P6") throw std::runtime_error("Chi ho tro PPM P6");
    skip_ws_comments(is);
    int w,h,maxv; is>>w; skip_ws_comments(is); is>>h; skip_ws_comments(is); is>>maxv;
    if (!is||w<=0||h<=0) throw std::runtime_error("Header PPM sai");
    if (maxv!=255) throw std::runtime_error("Chi ho tro maxval=255");
    is.get();
    Image img; img.width=w; img.height=h; img.data.resize((size_t)w*h*3);
    is.read((char*)img.data.data(), (std::streamsize)img.data.size());
    if ((size_t)is.gcount()!=img.data.size()) throw std::runtime_error("Doc thieu pixel");
    return img;
}
inline void save_ppm(const std::string& path, const Image& img) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("Khong ghi duoc: " + path);
    os << "P6\n" << img.width << " " << img.height << "\n255\n";
    os.write((const char*)img.data.data(), (std::streamsize)img.data.size());
}

// --------------------------- Chuẩn bị dữ liệu ---------------------------
inline std::vector<float> extract_features(const Image& img, float sw) {
    const int w=img.width, h=img.height, n=w*h;
    std::vector<float> f((size_t)n*F);
    const float iw = (w>1)?1.0f/(w-1):0.0f, ih=(h>1)?1.0f/(h-1):0.0f;
    for (int py=0; py<h; ++py) for (int px=0; px<w; ++px) {
        int p=py*w+px; size_t s=(size_t)p*3, d=(size_t)p*F;
        f[d+0]=img.data[s+0]/255.0f; f[d+1]=img.data[s+1]/255.0f; f[d+2]=img.data[s+2]/255.0f;
        f[d+3]=sw*(px*iw); f[d+4]=sw*(py*ih);
    }
    return f;
}
inline std::vector<float> init_centroids(const std::vector<float>& f, int n, int K, unsigned seed=12345u) {
    std::vector<float> c((size_t)K*F); std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0,n-1); std::vector<int> ch;
    while ((int)ch.size()<K){ int i=d(rng); bool dup=false; for(int x:ch) if(x==i){dup=true;break;} if(!dup) ch.push_back(i); }
    for (int k=0;k<K;++k){ size_t s=(size_t)ch[k]*F; for(int j=0;j<F;++j) c[(size_t)k*F+j]=f[s+j]; }
    return c;
}

// --------------------------- Kết quả & đo lường ---------------------------
inline Image labels_to_image(const std::vector<int>& lab, const std::vector<float>& cen, int w, int h) {
    Image o; o.width=w; o.height=h; o.data.resize((size_t)w*h*3);
    auto to8=[](float v)->uint8_t{ float x=v*255.0f; if(x<0)x=0; if(x>255)x=255; return (uint8_t)(x+0.5f); };
    for (int p=0;p<w*h;++p){ size_t c=(size_t)lab[p]*F, d=(size_t)p*3;
        o.data[d+0]=to8(cen[c+0]); o.data[d+1]=to8(cen[c+1]); o.data[d+2]=to8(cen[c+2]); }
    return o;
}
inline double compute_inertia(const std::vector<float>& f, const std::vector<float>& cen,
                              const std::vector<int>& lab, int n) {
    double t=0; for(int p=0;p<n;++p){ size_t pf=(size_t)p*F, cf=(size_t)lab[p]*F; double d=0;
        for(int j=0;j<F;++j){ double e=f[pf+j]-cen[cf+j]; d+=e*e; } t+=d; } return t;
}
inline double label_agreement(const std::vector<int>& a, const std::vector<int>& b, int n) {
    long s=0; for(int i=0;i<n;++i) if(a[i]==b[i]) ++s; return (double)s/n;
}

struct Timer {
    std::chrono::steady_clock::time_point t0;
    void start(){ t0 = std::chrono::steady_clock::now(); }
    double ms() const { return std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-t0).count(); }
};

// Ảnh test tổng hợp: 4 vùng màu + hình tròn xám giữa + nhiễu nhẹ.
inline Image generate_test_image(int w, int h, unsigned seed=1) {
    Image img; img.width=w; img.height=h; img.data.resize((size_t)w*h*3);
    std::mt19937 rng(seed); std::normal_distribution<float> noise(0.f,10.f);
    auto c8=[](float v)->uint8_t{ if(v<0)v=0; if(v>255)v=255; return (uint8_t)(v+0.5f); };
    for (int y=0;y<h;++y) for (int x=0;x<w;++x){
        float fx=(float)x/(w-1), fy=(float)y/(h-1), r,g,b;
        bool left=fx<0.5f, top=fy<0.5f;
        if(top&&left){r=200+40*fx; g=40+60*fy; b=40;}
        else if(top&&!left){r=40; g=180+40*fy; b=40+80*fx;}
        else if(!top&&left){r=40+80*fy; g=60; b=200;}
        else {r=210+20*fx; g=190; b=40+60*fy;}
        float dx=fx-0.5f, dy=fy-0.5f;
        if(std::sqrt(dx*dx+dy*dy)<0.18f){r=g=b=128;}
        size_t i=((size_t)y*w+x)*3;
        img.data[i+0]=c8(r+noise(rng)); img.data[i+1]=c8(g+noise(rng)); img.data[i+2]=c8(b+noise(rng));
    }
    return img;
}

// --------------------------- Driver in kết quả ---------------------------
// Parse CLI -> nạp ảnh -> đo thời gian chạy fn -> in kết quả -> lưu ảnh.
// Nhờ vậy main của mỗi phiên bản chỉ còn 1 dòng.
inline int run_segmentation(const char* tag, KmeansFn fn, int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Dung: %s <input.ppm> <output.ppm> [K=8] [iters=30] [spatial_weight=0.3]\n", argv[0]);
        return 2;
    }
    std::string in=argv[1], out=argv[2];
    int   K     = (argc>3)?std::atoi(argv[3]):8;
    int   iters = (argc>4)?std::atoi(argv[4]):30;
    float sw    = (argc>5)?std::strtof(argv[5],nullptr):0.3f;
    try {
        Image img = load_ppm(in);
        int n = img.width*img.height;
        std::printf("== %s == dang chay: %s (K=%d, iters=%d, sw=%.3f)\n",
                    tag, in.c_str(), K, iters, sw);

        auto feats = extract_features(img, sw);
        auto cen   = init_centroids(feats, n, K);
        std::vector<int> lab;

        Timer t; t.start();
        fn(feats, cen, lab, n, K, iters);
        double ms = t.ms();

        // Đếm số pixel mỗi cụm + tính SSE/inertia + throughput.
        std::vector<long> counts((size_t)K, 0);
        for (int p = 0; p < n; ++p) counts[lab[p]]++;
        double sse = compute_inertia(feats, cen, lab, n);
        double thr = (double)n*iters/(ms/1000.0)/1e6;

        // ------------------------- In kết quả quan trọng -------------------------
        std::printf("\n===== KET QUA (%s) =====\n", tag);
        std::printf("K            = %d\n", K);
        std::printf("iterations   = %d\n", iters);
        std::printf("time_run     = %.2f ms\n", ms);
        std::printf("SSE/inertia  = %.4f\n", sse);
        std::printf("centroid[k]  = [R, G, B, x, y]  (R,G,B,x,y da chuan hoa [0,1])\n");
        for (int k = 0; k < K; ++k) {
            size_t cf = (size_t)k*F;
            std::printf("  [%2d] = [%.4f, %.4f, %.4f, %.4f, %.4f]\n",
                        k, cen[cf+0], cen[cf+1], cen[cf+2], cen[cf+3], cen[cf+4]);
        }
        std::printf("cluster_counts:\n");
        for (int k = 0; k < K; ++k)
            std::printf("  [%2d] = %ld\n", k, counts[k]);
        std::printf("--- additional ---\n");
        std::printf("image width  = %d\n", img.width);
        std::printf("image height = %d\n", img.height);
        std::printf("num_pixels   = %d\n", n);
        std::printf("throughput   = %.2f Mpix-it/s\n", thr);

        save_ppm(out, labels_to_image(lab, cen, img.width, img.height));
        std::printf("Da ghi: %s\n", out.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
