"""
Módulo 2 - Análisis de resultados (NO reentrena). Genera las figuras del enunciado
a partir de lo que ya produjeron entrenar.py y correr_semillas.py:
    resultados/*_por_semilla.csv          -> boxplots de las 30 semillas
    resultados/m2_<modelo>_final_s*.json  -> curvas de aprendizaje
    resultados/predicciones/<...>.npz     -> matriz de confusión, métricas por clase,
                                             montaje de 10 aciertos / 10 errores,
                                             política de alertas
Cada figura es independiente: si le falta un insumo, lo avisa y sigue con las demás.

Uso:
    python analizar.py --pred resultados/predicciones/m2_resnet18_modelo_s42.npz \
        --datos datos_crudos --salida figuras
    # (los boxplots y curvas se detectan solos en resultados/)
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Clases consideradas "con alerta" (distracción). Cambien esta lista si en el informe
# justifican otra agrupación; todo lo demás se recalcula solo.
CLASES_ALERTA = ["other_activities", "talking_phone", "texting_phone"]


def boxplots(salida: Path):
    csvs = sorted(glob.glob("resultados/*_por_semilla.csv"))
    if not csvs:
        print("[boxplots] no hay *_por_semilla.csv, se omite")
        return
    datos, nombres = [], []
    for c in csvs:
        arr = np.genfromtxt(c, delimiter=",", names=True)
        modelo = Path(c).stem.replace("m2_", "").replace("_final_por_semilla", "")
        datos.append(arr["test_f1_macro"])
        nombres.append(f"{modelo}\n(n={arr.size})")
    fig, ax = plt.subplots(figsize=(1.8 * len(datos) + 2, 5))
    ax.boxplot(datos, showmeans=True)
    ax.set_xticks(range(1, len(nombres) + 1))
    ax.set_xticklabels(nombres)
    for i, d in enumerate(datos, 1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.04, len(d)), d, s=12, alpha=0.5, color="#2b5c8f")
    ax.set_ylabel("F1 macro en TEST")
    ax.set_title("Dispersión por semilla (cada punto = una semilla)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(salida / "m2_boxplots_semillas.png", dpi=150)
    plt.close(fig)
    print("[boxplots] ok -> m2_boxplots_semillas.png")


def curvas_aprendizaje(salida: Path):
    for patron, etiqueta in [("resultados/m2_resnet18_final_s*.json", "resnet18"),
                             ("resultados/m2_cnn_scratch_final_s*.json", "cnn_scratch")]:
        archivos = sorted(glob.glob(patron))
        if not archivos:
            print(f"[curvas] no hay JSON de {etiqueta}, se omite")
            continue
        # Promedio de las curvas sobre las semillas (alineadas por época)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
        max_ep = 0
        tl_all, vl_all, va_all = [], [], []
        for a in archivos:
            h = json.load(open(a, encoding="utf-8"))["historial"]
            ep = [x["epoca"] for x in h]
            max_ep = max(max_ep, max(ep))
            a1.plot(ep, [x["train_loss"] for x in h], color="#2b5c8f", alpha=0.15)
            a1.plot(ep, [x["val_loss"] for x in h], color="#c44", alpha=0.15)
            a2.plot(ep, [x["val_accuracy"] for x in h], color="#2b5c8f", alpha=0.2)
        a1.set_title(f"{etiqueta}: pérdida (azul=train, rojo=val; 1 línea por semilla)")
        a1.set_xlabel("Época"); a1.set_ylabel("Pérdida"); a1.grid(alpha=0.3)
        a2.set_title(f"{etiqueta}: exactitud de validación")
        a2.set_xlabel("Época"); a2.set_ylabel("Exactitud"); a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(salida / f"m2_curvas_{etiqueta}.png", dpi=150)
        plt.close(fig)
        print(f"[curvas] ok -> m2_curvas_{etiqueta}.png")


def matriz_y_metricas(pred: Path, salida: Path):
    d = np.load(pred, allow_pickle=False)
    clases = list(map(str, d["clases"]))
    y, p = d["test_y"], d["test_pred"]
    cm = confusion_matrix(y, p, labels=range(len(clases)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(clases))); ax.set_xticklabels(clases, rotation=45, ha="right")
    ax.set_yticks(range(len(clases))); ax.set_yticklabels(clases)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión TEST ({Path(pred).stem})")
    for i in range(len(clases)):
        for j in range(len(clases)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]*100:.0f}%", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(salida / "m2_matriz_confusion.png", dpi=150)
    plt.close(fig)

    prec, rec, f1, sop = precision_recall_fscore_support(y, p, labels=range(len(clases)), zero_division=0)
    tabla = {clases[i]: {"precision": round(float(prec[i]), 4), "sensibilidad_recall": round(float(rec[i]), 4),
                         "f1": round(float(f1[i]), 4), "soporte": int(sop[i])} for i in range(len(clases))}
    json.dump(tabla, open(salida / "m2_metricas_por_clase.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("[matriz] ok -> m2_matriz_confusion.png + m2_metricas_por_clase.json")
    print("         exactitud test:", round(float((y == p).mean()), 4))


def montaje_aciertos_errores(pred: Path, datos: Path, salida: Path, n=10):
    d = np.load(pred, allow_pickle=False)
    clases = list(map(str, d["clases"]))
    y, p, probs, rutas = d["test_y"], d["test_pred"], d["test_probs"], d["test_rutas"]
    conf = probs.max(1)
    aciertos = np.where(y == p)[0]
    errores = np.where(y != p)[0]
    # aciertos más seguros y errores más seguros (los más "convencidos y equivocados")
    aciertos = aciertos[np.argsort(-conf[aciertos])][:n]
    errores = errores[np.argsort(-conf[errores])][:n]

    for grupo, idxs, titulo, arch in [("aciertos", aciertos, "10 ACIERTOS (más seguros)", "m2_aciertos.png"),
                                      ("errores", errores, "10 ERRORES (más seguros)", "m2_errores.png")]:
        if len(idxs) == 0:
            print(f"[montaje] sin {grupo}, se omite")
            continue
        cols = 5
        filas = int(np.ceil(len(idxs) / cols))
        fig, ejes = plt.subplots(filas, cols, figsize=(3 * cols, 3.2 * filas))
        ejes = np.array(ejes).reshape(-1)
        for ax in ejes:
            ax.axis("off")
        faltan = []
        for k, i in enumerate(idxs):
            ax = ejes[k]
            ruta_img = datos / str(rutas[i]).replace("\\", "/")
            try:
                ax.imshow(Image.open(ruta_img).convert("RGB"))
            except Exception:
                faltan.append(str(rutas[i]))
                ax.text(0.5, 0.5, "imagen\nno hallada", ha="center", va="center")
            real, predicho = clases[y[i]], clases[p[i]]
            color = "green" if y[i] == p[i] else "red"
            ax.set_title(f"real: {real}\npred: {predicho} ({conf[i]*100:.0f}%)", fontsize=9, color=color)
        fig.suptitle(titulo, fontsize=13)
        fig.tight_layout()
        fig.savefig(salida / arch, dpi=140)
        plt.close(fig)
        if faltan:
            print(f"[montaje] {arch}: {len(faltan)} imágenes no halladas (¿--datos correcto?)")
        else:
            print(f"[montaje] ok -> {arch}")


def politica_alertas(pred: Path, salida: Path, umbral_fijo=None, objetivo_recall=0.95):
    d = np.load(pred, allow_pickle=False)
    clases = list(map(str, d["clases"]))
    idx_alerta = [clases.index(c) for c in CLASES_ALERTA if c in clases]
    def score(pr): return pr[:, idx_alerta].sum(1)
    def real(y): return np.isin(y, idx_alerta).astype(int)

    vs, vr = score(d["val_probs"]), real(d["val_y"])
    ts, tr = score(d["test_probs"]), real(d["test_y"])

    # Umbral elegido SOLO con validación. En seguridad vial, NO detectar una
    # distracción es el error grave; una falsa alarma solo molesta. Por eso fijamos
    # una meta ALTA de detección (recall) y, entre los umbrales que la cumplen,
    # tomamos el más alto (el que menos falsas alarmas genera).
    # Si se pasa --umbral, se usa ese valor fijo (útil para la demostración en vivo).
    thr_grid = np.linspace(0.05, 0.95, 181)
    if umbral_fijo is not None:
        mejor = float(umbral_fijo)
    else:
        mejor = 0.05
        for thr in thr_grid:
            recall_val = ((vs >= thr) & (vr == 1)).sum() / max((vr == 1).sum(), 1)
            if recall_val >= objetivo_recall:
                mejor = thr  # el más alto que aún detecta el objetivo -> menos falsas alarmas
    def tasas(s, r, thr):
        pred = (s >= thr).astype(int)
        fa = ((pred == 1) & (r == 0)).sum() / max((r == 0).sum(), 1)
        miss = ((pred == 0) & (r == 1)).sum() / max((r == 1).sum(), 1)
        return fa, miss

    curva_t = [(thr, *tasas(ts, tr, thr)) for thr in thr_grid]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([c[1] * 1000 for c in curva_t], [c[2] * 1000 for c in curva_t], "-", color="#2b5c8f")
    tfa, tmiss = tasas(ts, tr, mejor)
    ax.scatter([tfa * 1000], [tmiss * 1000], color="red", zorder=5,
               label=f"umbral={mejor:.2f}\n(elegido en val)")
    ax.set_xlabel("Falsas alarmas por 1000 (en TEST)")
    ax.set_ylabel("Distracciones no detectadas por 1000 (en TEST)")
    ax.set_title("Compromiso de la alerta (con alerta = " + " + ".join(CLASES_ALERTA) + ")")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(salida / "m2_politica_alertas.png", dpi=150)
    plt.close(fig)

    vfa, vmiss = tasas(vs, vr, mejor)
    resumen = {
        "clases_con_alerta": CLASES_ALERTA,
        "umbral_elegido_en_val": round(float(mejor), 3),
        "criterio": (f"umbral fijado a mano en {mejor:.2f}" if umbral_fijo is not None else
                     f"umbral mas alto que detecta >= {objetivo_recall*100:.0f}% de distracciones en validacion (prioriza no perder distracciones)"),
        "val": {"falsas_alarmas_por_1000": round(vfa * 1000, 1), "distracciones_perdidas_por_1000": round(vmiss * 1000, 1)},
        "test": {"falsas_alarmas_por_1000": round(tfa * 1000, 1), "distracciones_perdidas_por_1000": round(tmiss * 1000, 1)},
    }
    json.dump(resumen, open(salida / "m2_politica_alertas.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("[alertas] ok -> m2_politica_alertas.png + .json")
    print(f"         umbral(val)={mejor:.2f} | TEST: {tfa*1000:.1f} falsas alarmas/1000, {tmiss*1000:.1f} perdidas/1000")


def main():
    ap = argparse.ArgumentParser(description="Figuras y análisis del Módulo 2 (no reentrena)")
    ap.add_argument("--pred", type=Path, help="Archivo .npz de predicciones (val/test). Para matriz, montaje y alertas")
    ap.add_argument("--datos", type=Path, help="Carpeta raíz de imágenes (solo para el montaje de aciertos/errores)")
    ap.add_argument("--umbral", type=float, default=None, help="Fija el umbral de alerta (0-1). Si se omite, se elige en validación")
    ap.add_argument("--objetivo-recall", type=float, default=0.95, help="Detección mínima de distracciones en validación para elegir el umbral")
    ap.add_argument("--salida", type=Path, default=Path("figuras"))
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    boxplots(args.salida)
    curvas_aprendizaje(args.salida)
    if args.pred and args.pred.exists():
        matriz_y_metricas(args.pred, args.salida)
        politica_alertas(args.pred, args.salida, umbral_fijo=args.umbral, objetivo_recall=args.objetivo_recall)
        if args.datos:
            montaje_aciertos_errores(args.pred, args.datos, args.salida)
        else:
            print("[montaje] falta --datos, se omite el montaje de imágenes")
    else:
        print("[pred] falta --pred (o no existe): se omiten matriz, alertas y montaje")


if __name__ == "__main__":
    main()
