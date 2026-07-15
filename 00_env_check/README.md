# Bước 0 — Kiểm tra môi trường GPU offload (ĐÃ XÁC THỰC ✅)

Đây là nền của cả đồ án. Bản GPU **chỉ build/chạy được trong WSL2**, không phải Windows thuần.

## Cấu hình thực tế trên máy này (đã test 2026-07-02)

| Thành phần | Giá trị |
|---|---|
| GPU | NVIDIA **RTX 2000 Ada Generation, 16 GB** (KHÔNG phải A2000 6GB) |
| Compute capability | **8.9** → cờ compile là `-gpu=cc89` (KHÔNG phải cc86) |
| OS build GPU | **WSL2 – Ubuntu 24.04 LTS** (GPU passthrough hoạt động) |
| Compiler | **nvc++ 26.3** (NVIDIA HPC SDK) |
| Đường dẫn nvc++ | `/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin` |
| CPU compiler | g++ 13.3 (Ubuntu) cho bản CPU; msys2 g++ trên Windows cũng chạy được bản CPU |

HPC SDK **đã cài sẵn** trong WSL, chỉ cần thêm vào PATH — không phải cài lại.

## Cách build & chạy (trong WSL)

```bash
# 1. Đưa nvc++ vào PATH (thêm dòng này vào ~/.bashrc cho tiện)
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH

# 2. Vào thư mục (nhớ đóng ngoặc kép vì path có dấu cách)
cd "/mnt/q/Code/OpenMP/Parallel Batch K-means Image Segmentation using OpenMP GPU Offloading/00_env_check"

# 3. Build bản GPU offload
nvc++ -O3 -std=c++17 -mp=gpu -gpu=cc89 -Minfo=mp hello_offload.cpp -o hello_offload

# 4. Chạy
./hello_offload
```

Kết quả mong đợi:
```
omp_get_num_devices() = 1
Trong target region, omp_is_initial_device() = 0   <-- 0 = đang chạy trên GPU
Vector add tren GPU: max_err = 0
==> THANH CONG: OpenMP GPU offload hoat dong tren RTX 2000 Ada.
```

## Bẫy cần biết

1. **Windows thuần KHÔNG offload được.** nvc++ target offload chỉ hỗ trợ Linux → phải qua WSL2.
2. **Bẫy quoting WSL từ PowerShell.** Gọi `wsl bash -c '... cd "path có dấu cách" ...'` bị nuốt dấu nháy.
   → Giải pháp: viết lệnh vào một file `.sh` (ở đường dẫn KHÔNG có dấu cách) rồi chạy `wsl bash /mnt/c/.../script.sh`.
3. **cc89, không phải cc86.** Sai compute capability thì kernel không tối ưu / không đúng target.
4. Bản CPU (V1 sequential, V2 OpenMP CPU) build bằng `g++ -O3 -std=c++17 -fopenmp` — chạy thẳng trên Windows hoặc WSL, không cần HPC SDK.
