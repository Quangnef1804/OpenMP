# Parallel Batch K-means Image Segmentation using OpenMP GPU Offloading

Phân đoạn ảnh (image segmentation) bằng **K-means**, song song hóa qua **4 phiên bản**
để phân tích *speedup / throughput* trên CPU và GPU bằng **OpenMP** (`target` offload).

- **Ngôn ngữ:** C++17 (thuật toán) + Python (vẽ biểu đồ).
- **Compiler:** `g++` cho bản CPU, `nvc++` (NVIDIA HPC SDK) cho bản GPU offload.
- **Ảnh:** định dạng **PPM (P6)** — tự đọc/ghi, không cần OpenCV.

Mỗi file V1..V4 **chỉ chứa thuật toán K-means + main gọn 1 dòng**. Toàn bộ phần phụ trợ
(PPM I/O, trích đặc trưng, init centroid, dựng ảnh, đo lỗi, Timer, sinh ảnh test, driver
in kết quả) nằm trong **`src/kmeans_common.hpp`** (header-only). Mỗi file vẫn **biên dịch
& chạy độc lập** — chỉ cần file `.cpp` đó + `kmeans_common.hpp`, không phải link thêm.

## Thuật toán

Mỗi pixel → vector đặc trưng **`[R, G, B, x, y]`** (F = 5), chuẩn hóa cả 5 chiều về `[0,1]`.
`spatial_weight` chỉnh ảnh hưởng của vị trí `(x,y)` (0 = chỉ theo màu, 1 = màu và vị trí ngang nhau).
Mỗi vòng lặp gồm **Assign** (gán pixel vào centroid gần nhất) và **Update** (trung bình cụm).

## Bốn phiên bản

| Bản | Mô tả | Compiler |
|----|-------|----------|
| **V1** | Sequential CPU (baseline, 1 luồng) | g++ |
| **V2** | OpenMP CPU — `parallel for` + array **reduction** | g++ `-fopenmp` |
| **V3** | OpenMP GPU basic — offload assign, copy mỗi vòng (naive) | nvc++ `-mp=gpu` |
| **V4** | OpenMP GPU optimized — `target data` + update trên GPU bằng atomic | nvc++ `-mp=gpu` |

## Cấu trúc thư mục

```
├── README.md                     # tài liệu này
(hello_offload)
├── data/
│   └── input/                    # ảnh đầu vào .ppm (ảnh kết quả lưu ngay trong src/ khi chạy)
└── src/
    ├── kmeans_common.hpp         # HELPER dùng chung (I/O, feature, init, dựng ảnh, timer, driver)
    ├── kmeans_v1_sequential.cpp  # V1 — chỉ thuật toán tuần tự CPU
    ├── kmeans_v2_openmp_cpu.cpp  # V2 — chỉ thuật toán OpenMP CPU
    ├── kmeans_v3_gpu_basic.cpp   # V3 — chỉ thuật toán GPU offload naive
    ├── kmeans_v4_gpu_opt.cpp     # V4 — chỉ thuật toán GPU tối ưu
    ├── benchmark.cpp             # đo cả 4 bản trên ma trận experiment, ghi CSV (tự sinh ảnh)
    ├── convert_image.py          # chuyển JPEG/PNG <-> PPM (dùng ảnh thật + xem kết quả)
    ├── plot_experiments.py       # vẽ biểu đồ từ CSV theo từng experiment
    ├── benchmark.csv             # số liệu (do benchmark sinh)
    └── results/                  # biểu đồ .png kết quả benchmark (do plot_experiments sinh)
```

> `benchmark.cpp` giữ bản sao 4 thuật toán (vì các file version có `main()` riêng, không
> include lẫn nhau được) — chủ ý để mỗi file version tập trung trọn vào thuật toán.

## Môi trường (đã xác thực — chi tiết ở `00_env_check/README.md`)

| Thành phần | Giá trị |
|---|---|
| GPU | **NVIDIA RTX 2000 Ada, 16 GB**, compute capability **8.9** → cờ `-gpu=cc89` |
| Bản GPU build/chạy ở | **WSL2 – Ubuntu 24.04** (GPU passthrough hoạt động) |
| Compiler GPU | **nvc++ 26.3** tại `/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin` |
| Compiler CPU | g++ (WSL hoặc Windows) — V1/V2 chạy được cả hai |

> ⚠️ Bản GPU (V3/V4/benchmark) **chỉ build được trên WSL2**, không phải Windows thuần.

Đưa nvc++ vào PATH và bật offload bắt buộc (cho V3/V4/benchmark):
```bash
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH
export OMP_TARGET_OFFLOAD=mandatory
```

## Biên dịch & chạy từng bản

Mọi lệnh chạy trong thư mục `src/`:
```bash
cd src

# V1 — sequential
g++ -O3 -std=c++17 kmeans_v1_sequential.cpp -o v1
./v1 ../data/input/test512.ppm out_v1.ppm 8 30 0.3

# V2 — OpenMP CPU
g++ -O3 -std=c++17 -fopenmp kmeans_v2_openmp_cpu.cpp -o v2
OMP_NUM_THREADS=8 ./v2 ../data/input/test512.ppm out_v2.ppm 8 30 0.3

# V3 — GPU basic (WSL)
nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 kmeans_v3_gpu_basic.cpp -o v3
./v3 ../data/input/test512.ppm out_v3.ppm 8 30 0.3

# V4 — GPU optimized (WSL)
nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 kmeans_v4_gpu_opt.cpp -o v4
./v4 ../data/input/test512.ppm out_v4.ppm 8 30 0.3
```

Tham số chung mỗi bản: `<input.ppm> <output.ppm> [K=8] [iters=30] [spatial_weight=0.3]`.
Cả 4 bản dùng chung init centroid (seed cố định) nên cho inertia giống hệt nhau.

### Kết quả in ra khi chạy

Mỗi bản (qua driver `run_segmentation` trong `kmeans_common.hpp`) in khối kết quả:

```
===== KET QUA (V1 sequential) =====
K            = 4
iterations   = 30
time_run     = 48.69 ms
SSE/inertia  = 5673.0180
centroid[k]  = [R, G, B, x, y]   (R,G,B,x,y da chuan hoa [0,1])
  [ 0] = [0.8205, 0.2113, 0.1568, 0.0690, 0.0690]
  ...
cluster_counts:
  [ 0] = 58891
  ...
--- additional ---
image width  = 512
image height = 512
num_pixels   = 262144
throughput   = 161.51 Mpix-it/s
Da ghi: out_v1.ppm
```

Gồm: `K`, `iterations`, `time_run`, `SSE/inertia`, `centroid[k]=[R,G,B,x,y]`,
`cluster_counts`, và mục `--- additional ---` (image width/height, num_pixels, throughput).

## Dùng ảnh thật (JPEG/PNG)

Chương trình K-means **chỉ đọc/ghi PPM (P6)** (chủ ý để C++ thuần, không cần thư viện ảnh).
Ảnh JPEG/PNG phải chuyển sang PPM trước bằng `convert_image.py` (cần Pillow):

```bash
cd src
# 1) JPEG/PNG -> PPM (tùy chọn thu nhỏ để cạnh dài <= 1024 cho nhẹ)
python3 convert_image.py ../data/raw/Mang_dang_nam_giuong.jpg ../data/input/pic_00.ppm 1024

# 2) Chạy K-means (ảnh thật nên để spatial_weight nhỏ, ~0.1–0.2, để gom chủ yếu theo màu)
./v1 ../data/input/pic_00_512.ppm pic_seg.ppm 8 30 0.2

# 3) PPM kết quả -> PNG để xem
python3 convert_image.py pic_seg.ppm pic_seg.png
```

Cài Pillow nếu chưa có: `python3 -m pip install --user --break-system-packages pillow`.

## Benchmark + biểu đồ

```bash
cd src
nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 benchmark.cpp -o benchmark

# Cách 1 — ảnh tổng hợp tự sinh:
./benchmark                                      # -> benchmark.csv

# Cách 2 — ẢNH THẬT (nạp pic_00_{512,1024,2048,4096}.ppm):
./benchmark benchmark.csv ../data/input/pic_00_  # -> benchmark.csv

python3 plot_experiments.py benchmark.csv results  # -> src/results/*.png
# (cần: python3 -m pip install --user --break-system-packages matplotlib)
```

`benchmark.cpp` chạy 2 nhóm experiment và ghi cột `group` vào CSV:
- **group `size`**: đổi kích thước ảnh {512, 1024, 2048, 4096}, K=8, iters=30.
- **group `K`**: đổi số cụm K {4, 8, 16, 32} tại ảnh 2048², iters=30.

`plot_experiments.py` sinh: `speedup_vs_size.png`, `throughput_vs_size.png`,
`speedup_vs_K.png`, `throughput_vs_K.png`, `speedup_bar_largest.png`.

## Kết quả (đã chạy)

Mọi bản khớp V1 **100%** (match=1.0). Điểm giao đáng chú ý ở experiment **K**:

| K (2048²) | V2 CPU | V4 GPU | Thắng |
|-----------|--------|--------|-------|
| 4  | 8.3×  | 1.3×  | CPU |
| 8  | 13.6× | 2.6×  | CPU |
| 16 | 12.5× | 6.1×  | CPU |
| 32 | 12.2× | **15.6×** | **GPU** |

K nhỏ → *memory-bound* (CPU băng thông cao thắng); K lớn → *compute-bound* (GPU nhiều nhân thắng).
Đây là kết luận trung tâm: **OpenMP GPU offload có lợi khi cường độ tính toán đủ lớn**.
