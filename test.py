# python
import re
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict
import torch
import time

# 方法 A：全局设置（推荐）
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False  # 让负号正常显示


def parse_file(path, col_index=5):
    data = {"TRAIN": [], "TEST": []}
    pat = re.compile(r"\s+")
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            parts = pat.split(ln)
            if len(parts) <= col_index:
                continue
            tag = parts[1].upper() if len(parts) > 1 else ""
            try:
                it = int(parts[2])
                val = float(parts[col_index])
            except Exception:
                continue
            if tag in data:
                data[tag].append((it, val))
    # sort by iteration
    for k in data:
        data[k].sort(key=lambda x: x[0])
    return data

def plot_data(data, out="sumohz4x4.png"):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, tag, color in zip(axes, ("TRAIN", "TEST"), ("C0", "C1")):
        pts = data.get(tag, [])
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker=".", linestyle="-", color=color, label=tag)
            ax.set_ylabel("奖励值")
            ax.set_title(f"{tag} - 奖励值 vs 迭代次数")
            ax.grid(True)
            ax.legend()
        else:
            ax.text(0.5, 0.5, f"No {tag} data", ha="center", va="center")
    axes[-1].set_xlabel("迭代次数")
    plt.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"Saved plot to {out}")

def test_cuda_usage():
    if not torch.cuda.is_available():
        print("CUDA is not available. PyTorch will use CPU.")
        return

    print("CUDA is available. PyTorch will use GPU.")
    print(f"Device name: {torch.cuda.get_device_name(0)}")

    # Create a large tensor and perform operations to stress the GPU
    device = torch.device("cuda")
    size = (10000, 10000)
    print("Creating large tensors on GPU...")
    tensor_a = torch.rand(size, device=device)
    tensor_b = torch.rand(size, device=device)

    print("Performing matrix multiplication on GPU for 3 minutes...")
    start_time = time.time()
    while time.time() - start_time < 180:  # Run for 3 minutes
        result = torch.matmul(tensor_a, tensor_b)
        result = result.sum()  # Reduce the result to ensure computation

    print("Test completed. GPU was used successfully.")

def main():
    parser = argparse.ArgumentParser(description="画日志第六列（按 TRAIN/TEST 分开）")
    parser.add_argument("--file", "-f", default=r"data/output_data/tsc/sumo_mplight/sumohz4x4/test/logger/2025_10_27-12_12_58_DTL.log", help="日志文件路径")
    parser.add_argument("--out", "-o", default="mplight_sumohz4x4.png", help="输出图片文件")
    args = parser.parse_args()

    data = parse_file(args.file, col_index=5)
    plot_data(data, out=args.out)
    # test_cuda_usage()

if __name__ == "__main__":
    main()