"""Plot average temperature (x) vs 2*delta = delta_l + delta_r (y).."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

diff_dir = Path(__file__).resolve().parent / "Differential"
deltas_path = Path(__file__).resolve().parent / "deltas.json"

with open(deltas_path) as f:
    deltas = json.load(f)

# Map run number -> path for run{N}.dat found recursively under Differential
dat_by_run = {}
for p in diff_dir.rglob("*.dat"):
    stem = p.stem
    if stem.startswith("run") and stem[3:].isdigit():
        n = int(stem[3:])
        dat_by_run[n] = p

temps = []
two_deltas = []
run_nums = []

for run_key in sorted(deltas.keys(), key=lambda s: int(s.replace("run", ""))):
    run_num = int(run_key.replace("run", ""))
    dat_path = dat_by_run.get(run_num)
    if dat_path is None or not dat_path.exists():
        continue
    # Columns: Time (s), T (K), Tp (K), ...
    data = np.loadtxt(dat_path, skiprows=1, usecols=(1,))
    avg_T = np.mean(data)
    d = deltas[run_key]
    two_delta = d["delta_l"] + d["delta_r"]
    temps.append(avg_T)
    two_deltas.append(two_delta)
    run_nums.append(run_num)

temps = np.array(temps)
two_deltas = np.array(two_deltas)
run_nums = np.array(run_nums)
order = np.argsort(temps)
temps = temps[order]
two_deltas = two_deltas[order]
run_nums = run_nums[order]

# Top 5 largest consecutive temperature gaps (temp_t vs temp_{t+1})
gaps = np.diff(temps)
top5_idx = np.argsort(gaps)[-5:][::-1]
print("Top 5 largest temperature gaps (T_i vs T_{i+1}):")
for i in top5_idx:
    run_a, run_b = int(run_nums[i]), int(run_nums[i + 1])
    t_a, t_b = temps[i], temps[i + 1]
    print(f"  {t_a:.4f} K (run{run_a}) -> {t_b:.4f} K (run{run_b}):  ΔT = {gaps[i]:.4f} K")

fig, ax = plt.subplots()
ax.scatter(temps, two_deltas, s=28, color="#2563eb", edgecolors="white", linewidths=1, zorder=2)
for t, d, r in zip(temps, two_deltas, run_nums):
    ax.annotate(str(r), (t, d), xytext=(4, 4), textcoords="offset points", fontsize=8,
                ha="left", va="bottom", zorder=3)
ax.set_xlabel("Average temperature (K)")
ax.set_ylabel(r"$2\delta$ ($\delta_\mathrm{L} + \delta_\mathrm{R}$)")
ax.set_title("Tunneling: $2\\delta$ vs average temperature")
ax.grid(True, alpha=0.3)
if len(temps) > 0:
    dx = max(np.ptp(temps) * 0.1, 1e-9)
    dy = max(np.ptp(two_deltas) * 0.1, 1e-9)
    ax.set_xlim(temps.min() - dx, temps.max() + dx)
    ax.set_ylim(two_deltas.min() - dy, two_deltas.max() + dy)
fig.tight_layout()
fig.savefig(diff_dir.parent / "delta_vs_T.pdf", bbox_inches="tight")
fig.savefig(diff_dir.parent / "delta_vs_T.png", bbox_inches="tight", dpi=150)
