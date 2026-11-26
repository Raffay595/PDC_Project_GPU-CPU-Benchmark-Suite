import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KERNELS = {"vector_add": "Vector addition (elements)",
           "matmul": "Matrix multiplication (n x n)",
           "reduction": "Sum reduction (elements)"}

for kernel, xlabel in KERNELS.items():
    path = f"results/{kernel}.csv"
    if not os.path.exists(path):
        continue
    with open(path) as f:
        rows = list(csv.DictReader(f))
    size = [int(r["size"]) for r in rows]
    col = lambda name: [float(r[name]) for r in rows]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].loglog(size, col("cpu_ms"), "o-", label="CPU (OpenMP)")
    ax[0].loglog(size, col("gpu_kernel_ms"), "s-", label="GPU kernel only")
    ax[0].loglog(size, col("gpu_total_ms"), "^-", label="GPU incl. transfers")
    ax[0].set_xlabel(xlabel); ax[0].set_ylabel("Time (ms)")
    ax[0].set_title(f"{kernel}: execution time"); ax[0].legend(); ax[0].grid(True, which="both", alpha=0.3)

    ax[1].semilogx(size, col("speedup_kernel"), "s-", label="Speedup (kernel only)")
    ax[1].semilogx(size, col("speedup_total"), "^-", label="Speedup (incl. transfers)")
    ax[1].axhline(1.0, ls="--", color="gray", label="Break-even")
    ax[1].set_xlabel(xlabel); ax[1].set_ylabel("CPU time / GPU time")
    ax[1].set_title(f"{kernel}: GPU speedup"); ax[1].legend(); ax[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"results/{kernel}.png", dpi=150)
    plt.close(fig)
    print(f"saved results/{kernel}.png")
