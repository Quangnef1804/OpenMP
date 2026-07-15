#!/usr/bin/env python3
"""convert_image.py — chuyển đổi ảnh giữa PNG/JPEG và PPM (P6).

Chương trình K-means chỉ đọc/ghi PPM P6, nên dùng script này để:
  - Đưa ảnh thật (JPEG/PNG) vào:   PNG/JPG -> PPM
  - Xem ảnh kết quả (PPM):          PPM     -> PNG/JPG

Hướng chuyển được suy ra từ ĐUÔI FILE của input và output.

Dùng:
  python convert_image.py <input> <output> [max_size]
    <input>   : ảnh nguồn (.jpg/.png/.ppm ...)
    <output>  : ảnh đích  (.ppm để nạp vào K-means, hoặc .png/.jpg để xem)
    [max_size]: (tùy chọn) thu nhỏ để cạnh dài nhất <= max_size pixel

Ví dụ:
  # Đưa ảnh thật vào (thu nhỏ về <=1024 cho nhẹ):
  python convert_image.py ../data/input/pic_00.jpg ../data/input/pic_00.ppm 1024
  ./v4 ../data/input/pic_00.ppm out.ppm 8 30 0.3
  # Xem kết quả:
  python convert_image.py out.ppm out.png

Cần Pillow:  python3 -m pip install --user --break-system-packages pillow
"""
import sys
from PIL import Image

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    src, dst = sys.argv[1], sys.argv[2]
    max_size = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    img = Image.open(src).convert("RGB")  # bỏ alpha/greyscale -> RGB 8-bit
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size))  # giữ tỉ lệ

    # Pillow tự chọn định dạng theo đuôi output; .ppm -> PPM P6 (raw).
    img.save(dst)
    print(f"OK: {src} {Image.open(src).size} -> {dst} {img.size}")

if __name__ == "__main__":
    main()
