"""
Genera el diagrama de arquitectura de la red Two-Tower BPR.

Cubre el requisito del PDF (Figuras mínimas comunes):
"Diagrama de la arquitectura: capas, dimensiones de entrada y salida,
funciones de activación y número de parámetros entrenables."

Salida:
- figuras/fig0_arquitectura_twotower.png
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

from config import FIGURAS_DIR, MODELOS_DIR
from red_neuronal import TwoTowerBPR, contar_parametros


def dibujar_caja(ax, x, y, w, h, texto, color, fontsize=9):
    """Dibuja una caja redondeada con texto centrado."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02",
        edgecolor="#2c3e50",
        facecolor=color,
        linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, texto,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold",
    )


def dibujar_flecha(ax, x1, y1, x2, y2, color="#2c3e50"):
    """Dibuja una flecha desde (x1,y1) hasta (x2,y2)."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
    )


def contar_parametros_por_capa(model):
    """Desglosa los parámetros entrenables por submódulo."""
    desglose = {}
    for nombre, modulo in model.named_children():
        n = sum(p.numel() for p in modulo.parameters() if p.requires_grad)
        desglose[nombre] = n
    return desglose


def generar_diagrama():
    print("\n" + "=" * 65)
    print("GENERANDO DIAGRAMA DE ARQUITECTURA TWO-TOWER BPR")
    print("=" * 65)

    ruta_ckpt = MODELOS_DIR / "modelo_twotower_bpr.pt"
    if not ruta_ckpt.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta_ckpt}.\n"
            "Ejecuta primero: python red_neuronal.py"
        )

    ckpt = torch.load(ruta_ckpt, map_location="cpu", weights_only=False)

    n_users = ckpt["n_users"]
    n_items = ckpt["n_items"]
    u_dim = ckpt["user_feature_dim"]
    i_dim = ckpt["item_feature_dim"]
    emb_dim = ckpt["emb_dim"]
    hidden_dim = ckpt["hidden_dim"]
    params_total = ckpt["parametros_entrenables"]

    # Reconstruir el modelo para obtener desglose por capa
    model = TwoTowerBPR(
        n_users=n_users,
        n_items=n_items,
        u_dim=u_dim,
        i_dim=i_dim,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    desglose = contar_parametros_por_capa(model)
    params_verificados = contar_parametros(model)

    print(f"Usuarios:               {n_users}")
    print(f"Destinos:               {n_items}")
    print(f"Dim. features usuario:  {u_dim}")
    print(f"Dim. features destino:  {i_dim}")
    print(f"Dim. embedding:         {emb_dim}")
    print(f"Dim. capa oculta:       {hidden_dim}")
    print(f"Parámetros totales:     {params_verificados:,}")
    print("Desglose por submódulo:")
    for nombre, n in desglose.items():
        print(f"  {nombre:12s}: {n:8,d}")

    # ------------------------------------------------------------------
    # Diagrama
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(15, 9), dpi=150)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9)
    ax.axis("off")

    color_torre = "#eaf2f8"
    color_emb = "#fef9e7"
    color_out = "#e8f8f5"
    color_param = "#fadbd8"

    # ---- TORRE DE USUARIO (izquierda, arriba) ----
    ax.text(2.5, 8.6, "TORRE DE USUARIO", ha="center",
            fontsize=13, fontweight="bold", color="#1f618d")

    dibujar_caja(ax, 0.5, 7.4, 4.0, 0.7,
                 f"user_idx → Embedding\n({n_users} × {emb_dim})",
                 color_emb, fontsize=9)

    dibujar_caja(ax, 0.5, 6.4, 4.0, 0.7,
                 f"user_features\n(dim = {u_dim})",
                 color_emb, fontsize=9)

    dibujar_caja(ax, 0.5, 5.0, 4.0, 0.9,
                 f"Concat\n[{emb_dim} + {u_dim} = {emb_dim + u_dim}]",
                 color_torre, fontsize=10)

    dibujar_caja(ax, 0.5, 3.8, 4.0, 0.9,
                 f"Linear({emb_dim + u_dim} → {hidden_dim})\n+ ReLU + Dropout(0.25)",
                 color_torre, fontsize=9)

    dibujar_caja(ax, 0.5, 2.6, 4.0, 0.9,
                 f"Linear({hidden_dim} → {emb_dim})",
                 color_torre, fontsize=9)

    dibujar_caja(ax, 0.5, 1.6, 4.0, 0.7,
                 "L2 Normalize → u_vec",
                 color_out, fontsize=9)

    for y1, y2 in [(7.4, 7.1), (6.4, 6.1), (5.0, 4.9), (4.7, 4.7), (3.8, 3.7), (2.6, 2.5)]:
        dibujar_flecha(ax, 2.5, y1, 2.5, y2)

    # ---- TORRE DE DESTINO (derecha, arriba) ----
    ax.text(12.5, 8.6, "TORRE DE DESTINO", ha="center",
            fontsize=13, fontweight="bold", color="#1e8449")

    dibujar_caja(ax, 10.5, 7.4, 4.0, 0.7,
                 f"item_idx → Embedding\n({n_items} × {emb_dim})",
                 color_emb, fontsize=9)

    dibujar_caja(ax, 10.5, 6.4, 4.0, 0.7,
                 f"item_features\n(dim = {i_dim})",
                 color_emb, fontsize=9)

    dibujar_caja(ax, 10.5, 5.0, 4.0, 0.9,
                 f"Concat\n[{emb_dim} + {i_dim} = {emb_dim + i_dim}]",
                 color_torre, fontsize=10)

    dibujar_caja(ax, 10.5, 3.8, 4.0, 0.9,
                 f"Linear({emb_dim + i_dim} → {hidden_dim})\n+ ReLU + Dropout(0.25)",
                 color_torre, fontsize=9)

    dibujar_caja(ax, 10.5, 2.6, 4.0, 0.9,
                 f"Linear({hidden_dim} → {emb_dim})",
                 color_torre, fontsize=9)

    dibujar_caja(ax, 10.5, 1.6, 4.0, 0.7,
                 "L2 Normalize → i_vec",
                 color_out, fontsize=9)

    for y1, y2 in [(7.4, 7.1), (6.4, 6.1), (5.0, 4.9), (4.7, 4.7), (3.8, 3.7), (2.6, 2.5)]:
        dibujar_flecha(ax, 12.5, y1, 12.5, y2)

    # ---- PUNTO DE ENCUENTRO (abajo, centro) ----
    ax.text(7.5, 1.2, "PRODUCTO PUNTO (similitud coseno × 5.0)", ha="center",
            fontsize=12, fontweight="bold", color="#922b21")
    dibujar_caja(ax, 5.5, 0.3, 4.0, 0.7,
                 "score(u, i) = u_vec · i_vec",
                 color_param, fontsize=11)

    dibujar_flecha(ax, 2.5, 1.6, 7.0, 0.9)
    dibujar_flecha(ax, 12.5, 1.6, 8.0, 0.9)

    # ---- LEYENDA ----
    leyenda = [
        mpatches.Patch(color=color_emb, label="Embeddings de identidad"),
        mpatches.Patch(color=color_torre, label="Capas densas (MLP)"),
        mpatches.Patch(color=color_out, label="Normalización L2"),
        mpatches.Patch(color=color_param, label="Función de scoring"),
    ]
    ax.legend(handles=leyenda, loc="lower center", ncol=4,
              bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=10)

    # ---- TÍTULO Y RESUMEN DE PARÁMETROS ----
    ax.set_title(
        f"Arquitectura Two-Tower BPR — {params_verificados:,} parámetros entrenables",
        fontsize=15, fontweight="bold", pad=15
    )

    # ---- DESGLOSE DE PARÁMETROS (caja flotante) ----
    desglose_texto = "Desglose de parámetros entrenables:\n"
    for nombre, n in desglose.items():
        desglose_texto += f"  • {nombre}: {n:,}\n"
    desglose_texto += f"  • TOTAL: {params_verificados:,}"

    props = dict(boxstyle="round,pad=0.5", facecolor="#fdf2e9", edgecolor="#2c3e50")
    ax.text(0.5, 0.5, desglose_texto, fontsize=9, family="monospace",
            bbox=props, va="bottom", ha="left", transform=ax.transAxes)

    plt.tight_layout()
    ruta_salida = FIGURAS_DIR / "fig0_arquitectura_twotower.png"
    plt.savefig(ruta_salida, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Diagrama guardado en: {ruta_salida}")

    return ruta_salida


if __name__ == "__main__":
    generar_diagrama()