"""Figura 3: línea de tiempo de particiones y orígenes rodantes de prueba."""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
salida = sys.argv[1] if len(sys.argv) > 1 else "resultados/figuras/f14_particiones.png"
tramos = [("Entrenamiento", "2021-01-01", "2022-12-31", "#4C78A8"),
          ("Validación", "2023-01-01", "2023-06-30", "#F58518"),
          ("Prueba", "2023-07-01", "2023-12-31", "#54A24B")]
origenes = pd.to_datetime(["2023-06-30", "2023-07-30", "2023-08-29", "2023-09-28",
                           "2023-10-28", "2023-11-27", "2023-12-27"])
fig, ax = plt.subplots(figsize=(11, 2.6))
for nombre, a, b, c in tramos:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    ax.barh(0, (b - a).days + 1, left=a, height=0.5, color=c, alpha=0.85)
    ax.text(a + (b - a) / 2, 0, nombre, ha="center", va="center", color="white", fontweight="bold")
for o in origenes:
    ax.axvline(o, ymin=0.15, ymax=0.85, color="black", lw=1, ls="--")
    ax.text(o, 0.42, o.strftime("%d-%m-%Y"), rotation=90, ha="right", va="bottom", fontsize=8)
ax.text(pd.Timestamp("2021-02-01"), -0.45, "Líneas punteadas: " + "Orígenes de prueba cada 30 días (pronóstico t+1…t+30)", fontsize=9)
ax.set_yticks([]); ax.set_ylim(-0.6, 0.9)
ax.set_xlim(pd.Timestamp("2020-12-15"), pd.Timestamp("2024-01-31"))
for s in ["left", "right", "top"]: ax.spines[s].set_visible(False)
ax.set_title("Particiones temporales y orígenes rodantes")
fig.tight_layout(); fig.savefig(salida, dpi=150)
