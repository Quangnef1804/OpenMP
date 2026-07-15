import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("vector_runtime_compare.csv")

plt.figure(figsize=(9, 6))

plt.plot(df["N"], df["no_team_seconds"], marker="o", label="NO TEAM: target parallel for")
plt.plot(df["N"], df["with_team_seconds"], marker="o", label="WITH TEAM: target teams distribute parallel for")

plt.xlabel("N - Vector size")
plt.ylabel("Runtime - seconds")
plt.title("Vector Addition Runtime: NO TEAM vs WITH TEAM")
plt.legend()
plt.grid(True)

# N tăng rất rộng, nên dùng log scale cho dễ nhìn
plt.xscale("log")

plt.tight_layout()
plt.savefig("vector_runtime_compare.png", dpi=300)
plt.show()