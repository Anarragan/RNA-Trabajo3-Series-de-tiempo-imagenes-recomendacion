import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE

from config import FIGURAS_DIR, MODELOS_DIR, RESULTADOS_DIR, SEED
from preparacion_datos import cargar_y_particionar
from preprocesamiento import preprocesar_features
from recomendacion_popularidad import calcular_popularidad_train
from svd import entrenar_svd
from red_neuronal import evaluar
from negocio import calcular_indice_gini

os.makedirs(FIGURAS_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10.5})


# ============================================================
# 1. DISTRIBUCIÓN DE INTERACCIONES (COLA LARGA)
# ============================================================

def figura_cola_larga(datos):
    inter = datos["inter"]
    n_users = datos["n_users"]
    n_items = datos["n_items"]

    conteo_usuarios = inter.groupby("u_idx").size().reindex(range(n_users), fill_value=0).sort_values(ascending=False).values
    conteo_destinos = inter.groupby("i_idx").size().reindex(range(n_items), fill_value=0).sort_values(ascending=False).values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    axes[0].plot(range(1, n_users + 1), conteo_usuarios, color="#2980b9", linewidth=2)
    axes[0].fill_between(range(1, n_users + 1), conteo_usuarios, color="#3498db", alpha=0.25)
    axes[0].set_title("Distribución de interacciones por usuario", fontweight="bold")
    axes[0].set_xlabel("Usuarios ordenados por actividad")
    axes[0].set_ylabel("Número de interacciones únicas")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(range(1, n_items + 1), conteo_destinos, color="#27ae60", linewidth=2)
    axes[1].fill_between(range(1, n_items + 1), conteo_destinos, color="#2ecc71", alpha=0.25)
    axes[1].set_title("Distribución de interacciones por destino (Cola Larga)", fontweight="bold")
    axes[1].set_xlabel("Destinos ordenados por popularidad")
    axes[1].set_ylabel("Número de interacciones únicas")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig1_cola_larga_interacciones.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# 2. CURVAS DE APRENDIZAJE Y PARADA TEMPRANA
# ============================================================

def figura_curvas_aprendizaje():
    ruta_hist = RESULTADOS_DIR / "historial_entrenamiento.csv"
    if not ruta_hist.exists():
        print(f"[AVISO] No se encontró {ruta_hist}. Ejecuta red_neuronal.py primero.")
        return

    hist = pd.read_csv(ruta_hist)
    mejor_fila = hist.loc[hist["val_ndcg"].idxmax()]
    mejor_epoca = int(mejor_fila["epoca"])
    mejor_ndcg = float(mejor_fila["val_ndcg"])

    fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=150)

    color_loss = "#e74c3c"
    ax1.set_xlabel("Época de entrenamiento")
    ax1.set_ylabel("Pérdida BPR (Entrenamiento)", color=color_loss, fontweight="bold")
    l1 = ax1.plot(hist["epoca"], hist["loss"], color=color_loss, marker="o", linewidth=2, label="Loss BPR (Train)")
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    color_val = "#2c3e50"
    ax2.set_ylabel("NDCG@10 (Validación)", color=color_val, fontweight="bold")
    l2 = ax2.plot(hist["epoca"], hist["val_ndcg"], color=color_val, marker="s", linestyle="--", linewidth=2, label="NDCG@10 (Validación)")
    ax2.tick_params(axis="y", labelcolor=color_val)

    ax2.axvline(mejor_epoca, color="#16a085", linestyle=":", linewidth=2)
    ax2.scatter([mejor_epoca], [mejor_ndcg], color="#16a085", s=90, zorder=5, label=f"Mejor modelo (Época {mejor_epoca})")

    lineas = l1 + l2
    etiquetas = [l.get_label() for l in lineas] + [f"Checkpoint óptimo (Época {mejor_epoca})"]
    ax1.legend(lineas + [plt.Line2D([0], [0], color="#16a085", linestyle=":")], etiquetas, loc="center right")

    plt.title("Curvas de aprendizaje y punto de selección por parada temprana", fontweight="bold", pad=12)
    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig2_curvas_aprendizaje_early_stopping.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# 3. BÚSQUEDA DE HIPERPARÁMETROS EN VALIDACIÓN
# ============================================================

def figura_busqueda_hp():
    ruta_hp = RESULTADOS_DIR / "busqueda_hiperparametros.csv"
    if not ruta_hp.exists():
        print(f"[AVISO] No se encontró {ruta_hp}. Ejecuta red_neuronal.py primero.")
        return

    df_hp = pd.read_csv(ruta_hp).sort_values("Val_NDCG@10", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    colores = ["#95a5a6"] * (len(df_hp) - 1) + ["#2ecc71"]
    bars = ax.barh(df_hp["Configuracion"], df_hp["Val_NDCG@10"], color=colores, edgecolor="#2c3e50", alpha=0.88)

    for bar, (_, row) in zip(bars, df_hp.iterrows()):
        ax.text(
            bar.get_width() + 0.0003,
            bar.get_y() + bar.get_height() / 2,
            f"{row['Val_NDCG@10']:.5f} ({int(row['Parametros_Entrenables']):,} params)",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, df_hp["Val_NDCG@10"].max() * 1.38)
    ax.set_xlabel("NDCG@10 en Conjunto de Validación")
    ax.set_title("Resultados de búsqueda de hiperparámetros en validación", fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig3_busqueda_hiperparametros.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# 4. PRECISION, RECALL Y NDCG EN FUNCIÓN DE K
# ============================================================
# CAMBIO: recibe scores_svd ya entrenado (no reentrena)
def figura_metricas_por_k(datos, prep, scores_nn, scores_svd):
    ks = [1, 3, 5, 10, 15, 20]
    n_users, n_items = datos["n_users"], datos["n_items"]

    vistos_test = {
        u: prep["train_user_items"].get(u, set()) | prep["val_user_items"].get(u, set())
        for u in set(prep["train_user_items"]) | set(prep["val_user_items"])
    }

    ranking_pop = calcular_popularidad_train(datos["train_df"], n_items)
    scores_pop = np.tile(ranking_pop.astype(float), (n_users, 1))

    modelos = {
        "Popularidad (Baseline)": scores_pop,
        "SVD (dim=32)": scores_svd,
        "Two-Tower BPR": scores_nn,
    }
    estilos = {
        "Popularidad (Baseline)": ("#7f8c8d", "o", "--"),
        "SVD (dim=32)": ("#2980b9", "s", "-."),
        "Two-Tower BPR": ("#27ae60", "^", "-"),
    }

    resultados = {m: {"Precision": [], "Recall": [], "NDCG": []} for m in modelos}

    for k in ks:
        for nombre, sc in modelos.items():
            res = evaluar(sc, prep["test_user_items"], vistos_test, k=k)
            resultados[nombre]["Precision"].append(res[f"Precision@{k}"])
            resultados[nombre]["Recall"].append(res[f"Recall@{k}"])
            resultados[nombre]["NDCG"].append(res[f"NDCG@{k}"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=150)
    metricas_nombres = ["Precision", "Recall", "NDCG"]

    for ax, metrica in zip(axes, metricas_nombres):
        for nombre in modelos:
            color, marker, ls = estilos[nombre]
            ax.plot(ks, resultados[nombre][metrica], label=nombre, color=color, marker=marker, linestyle=ls, linewidth=2)
        ax.set_title(f"{metrica}@K vs. K", fontweight="bold")
        ax.set_xlabel("Corte de recomendación (K)")
        ax.set_ylabel(f"{metrica}@K (Test)")
        ax.set_xticks(ks)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[2].legend(loc="upper left", frameon=True)
    plt.suptitle("Desempeño comparativo de los modelos según el tamaño de lista K", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig4_metricas_vs_k.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# 5. COBERTURA Y CONCENTRACIÓN (CURVA DE LORENZ / GINI)
# ============================================================
# CAMBIO: recibe scores_svd ya entrenado (no reentrena)
def figura_concentracion_lorenz(datos, prep, scores_nn, scores_svd):
    n_users, n_items = datos["n_users"], datos["n_items"]
    k = 10

    ranking_pop = calcular_popularidad_train(datos["train_df"], n_items)
    scores_pop = np.tile(ranking_pop.astype(float), (n_users, 1))

    def frecuencias_top_k(scores_mat):
        freqs = np.zeros(n_items, dtype=int)
        for u in range(n_users):
            sc = scores_mat[u].copy()
            vistos = list(prep["train_user_items"].get(u, set()))
            if vistos:
                sc[vistos] = -np.inf
            top = np.argsort(-sc)[:k]
            for item in top:
                freqs[item] += 1
        return freqs

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    x_items = np.linspace(0, 100, n_items + 1)

    ax.plot([0, 100], [0, 100], color="black", linestyle=":", linewidth=1.3, label="Distribución equitativa (Gini = 0.00)")

    for nombre, sc_mat, color in [
        ("Popularidad", scores_pop, "#7f8c8d"),
        ("SVD (dim=32)", scores_svd, "#2980b9"),
        ("Two-Tower BPR", scores_nn, "#27ae60"),
    ]:
        freqs = frecuencias_top_k(sc_mat)
        gini = calcular_indice_gini(freqs)
        cob = np.sum(freqs > 0) / n_items * 100
        freqs_ord = np.sort(freqs)
        acum = np.concatenate([[0.0], np.cumsum(freqs_ord) / np.sum(freqs_ord) * 100])
        ax.plot(x_items, acum, color=color, linewidth=2.2, label=f"{nombre} (Gini = {gini:.3f} | Cobertura = {cob:.1f}%)")

    ax.set_title("Curvas de Lorenz de concentración de recomendaciones (Top-10)", fontweight="bold", pad=12)
    ax.set_xlabel("% acumulado de destinos del catálogo (ordenados de menor a mayor exposición)")
    ax.set_ylabel("% acumulado de recomendaciones generadas")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig5_concentracion_lorenz_gini.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# 6. PROYECCIÓN 2D (t-SNE) DE EMBEDDINGS DE DESTINOS
# ============================================================

def figura_embeddings_tsne(datos, all_i_vec):
    dest = datos["dest"]
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto")
    coords = tsne.fit_transform(all_i_vec)

    df_plot = pd.DataFrame({
        "Dim1": coords[:, 0],
        "Dim2": coords[:, 1],
        "Tipo": dest["Type"].astype(str),
    })

    fig, ax = plt.subplots(figsize=(8.8, 6), dpi=150)
    tipos = sorted(df_plot["Tipo"].unique())
    paleta = ["#e74c3c", "#3498db", "#f39c12", "#9b59b6", "#2ecc71", "#1abc9c"]

    for idx, tipo in enumerate(tipos):
        sub = df_plot[df_plot["Tipo"] == tipo]
        ax.scatter(
            sub["Dim1"],
            sub["Dim2"],
            label=f"{tipo} (n={len(sub)})",
            color=paleta[idx % len(paleta)],
            alpha=0.78,
            s=36,
            edgecolors="white",
            linewidth=0.4,
        )

    ax.set_title("Proyección t-SNE (2D) de los embeddings aprendidos de destinos por categoría", fontweight="bold", pad=12)
    ax.set_xlabel("Componente t-SNE 1")
    ax.set_ylabel("Componente t-SNE 2")
    ax.legend(title="Tipo de destino", frameon=True, loc="best")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    ruta = FIGURAS_DIR / "fig6_embeddings_destinos_tsne.png"
    plt.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Guardada: {ruta}")


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================
# CAMBIO: tolerante a falta de checkpoint (solo genera fig1 si falta).
# CAMBIO: entrena SVD UNA sola vez y lo pasa a fig4 y fig5.
def generar_todas_las_figuras():
    print("\n" + "=" * 60)
    print("GENERANDO FIGURAS OBLIGATORIAS DEL MÓDULO 3")
    print("=" * 60)

    datos = cargar_y_particionar()
    prep = preprocesar_features(datos)

    # Fig1 NO necesita checkpoint ni SVD
    figura_cola_larga(datos)

    # Fig2 y Fig3 solo necesitan CSV de red_neuronal.py
    figura_curvas_aprendizaje()
    figura_busqueda_hp()

    # Fig4, Fig5 y Fig6 necesitan el checkpoint del Two-Tower
    ruta_ckpt = MODELOS_DIR / "modelo_twotower_bpr.pt"
    if not ruta_ckpt.exists():
        print(f"\n[AVISO] No se encontró {ruta_ckpt}.")
        print("[AVISO] Se omite la generación de fig4, fig5 y fig6.")
        print("[AVISO] Ejecuta primero: python red_neuronal.py")
        return

    ckpt = torch.load(ruta_ckpt, map_location="cpu", weights_only=False)
    scores_nn = np.asarray(ckpt["all_scores"], dtype=float)
    all_i_vec = np.asarray(ckpt["all_i_vec"], dtype=float)

    # CAMBIO: entrenar SVD UNA sola vez (antes se entrenaba 2 veces)
    print("\n[INFO] Entrenando SVD una sola vez para reutilizar en fig4 y fig5...")
    _, scores_svd = entrenar_svd(
        datos["train_df"], datos["n_users"], datos["n_items"], n_components=32
    )

    figura_metricas_por_k(datos, prep, scores_nn, scores_svd)
    figura_concentracion_lorenz(datos, prep, scores_nn, scores_svd)
    figura_embeddings_tsne(datos, all_i_vec)

    print("\nTodas las figuras del Módulo 3 fueron generadas en:", FIGURAS_DIR)


if __name__ == "__main__":
    generar_todas_las_figuras()