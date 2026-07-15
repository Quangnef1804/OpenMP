#!/usr/bin/env python3
"""plot_experiments.py — vẽ biểu đồ từ benchmark.csv (do benchmark.cpp sinh).

Đọc cột 'group' để tách 2 trường hợp experiment:
  group == "size"  -> speedup_vs_size.png, throughput_vs_size.png
  group == "K"     -> speedup_vs_K.png,    throughput_vs_K.png
Thêm 1 bar so sánh 4 phiên bản ở cấu hình lớn nhất.

Dùng:  python plot_experiments.py [benchmark.csv]
Cần matplotlib:  python3 -m pip install --user --break-system-packages matplotlib
"""
import sys 
import csv 
import os 
import math
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV    = sys.argv[1] if len(sys.argv) > 1 else "benchmark.csv"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(OUTDIR, exist_ok=True)

ORDER  = ["V1-seq", "V2-omp", "V3-gpu-basic", "V4-gpu-opt"]
COLORS = {"V1-seq":"#888888","V2-omp":"#1f77b4","V3-gpu-basic":"#ff7f0e","V4-gpu-opt":"#2ca02c"}
LABEL  = {"V1-seq":"V1 Sequential","V2-omp":"V2 OpenMP CPU",
          "V3-gpu-basic":"V3 GPU basic","V4-gpu-opt":"V4 GPU optimized"}

rows = []
with open(CSV, newline="") as fh:
    for r in csv.DictReader(fh):
        for k in ("image_w","image_h","num_pixels","K"): r[k]=int(r[k])
        for k in ("speedup","throughput_Mpix_it_s"): r[k]=float(r[k])
        rows.append(r)

def size_label(npix): return f"{int(round(math.sqrt(npix)))}²"

def line_chart(subset, xkey, xlabel, metric, ylabel, title, fname, xfmt=str):
    data = defaultdict(list)  # version -> [(x,y)]
    for r in subset:
        data[r["version"]].append((r[xkey], r[metric]))
    plt.figure(figsize=(7,4.5))
    for v in ORDER:
        if v not in data: continue
        pts = sorted(data[v])
        xs = [xfmt(x) for x,_ in pts]; ys=[y for _,y in pts]
        plt.plot(xs, ys, marker="o", color=COLORS[v], label=LABEL[v])
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3); plt.legend()
    out = os.path.join(OUTDIR, fname)
    plt.tight_layout(); plt.savefig(out, dpi=130); plt.close()
    print("  ->", out)

# --- Experiment 1: group "size" (K=8) ---
size_rows = [r for r in rows if r["group"]=="size"]
if size_rows:
    line_chart(size_rows, "num_pixels", "Kích thước ảnh", "speedup", "Speedup (× so với V1)",
               "Experiment SIZE: Speedup theo kích thước ảnh (K=8)", "speedup_vs_size.png", size_label)
    line_chart(size_rows, "num_pixels", "Kích thước ảnh", "throughput_Mpix_it_s",
               "Throughput (triệu pixel-iter/giây)",
               "Experiment SIZE: Throughput theo kích thước ảnh (K=8)", "throughput_vs_size.png", size_label)

# --- Experiment 2: group "K" (ảnh 2048²) ---
k_rows = [r for r in rows if r["group"]=="K"]
if k_rows:
    line_chart(k_rows, "K", "K (số cụm)", "speedup", "Speedup (× so với V1)",
               "Experiment K: Speedup theo số cụm (ảnh 2048²)", "speedup_vs_K.png", str)
    line_chart(k_rows, "K", "K (số cụm)", "throughput_Mpix_it_s",
               "Throughput (triệu pixel-iter/giây)",
               "Experiment K: Throughput theo số cụm (ảnh 2048²)", "throughput_vs_K.png", str)

# --- Bar: cấu hình lớn nhất ---
if rows:
    mx = max(r["num_pixels"] for r in rows)
    cand = [r for r in rows if r["num_pixels"]==mx]
    Kbig = min(r["K"] for r in cand)
    sub = {r["version"]: r["speedup"] for r in cand if r["K"]==Kbig}
    names=[LABEL[v] for v in ORDER if v in sub]
    vals =[sub[v] for v in ORDER if v in sub]
    cols =[COLORS[v] for v in ORDER if v in sub]
    plt.figure(figsize=(7,4.5))
    bars=plt.bar(names, vals, color=cols)
    for b,val in zip(bars,vals):
        plt.text(b.get_x()+b.get_width()/2, val, f"{val:.1f}×", ha="center", va="bottom")
    plt.title(f"Speedup ở cấu hình lớn nhất ({size_label(mx)}, K={Kbig})")
    plt.ylabel("Speedup (× so với V1)"); plt.grid(True, axis="y", alpha=0.3)
    barout = os.path.join(OUTDIR, "speedup_bar_largest.png")
    plt.tight_layout(); plt.savefig(barout, dpi=130); plt.close()
    print("  ->", barout)

print("Xong. Da ve bieu do cho tung experiment.")
