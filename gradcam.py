"""
Módulo 2 - Grad-CAM y función de predicción para la app web.

Grad-CAM responde la pregunta del enunciado: ¿el modelo mira al conductor y al
teléfono, o al fondo? Resalta en rojo las zonas de la imagen que más pesaron en
la clase predicha.

Dos usos:
  1) Montaje de Grad-CAM sobre aciertos y errores (para el informe):
       python gradcam.py --pesos resultados/m2_resnet18_modelo_s42.pt \
           --pred resultados/predicciones/m2_resnet18_modelo_s42.npz \
           --datos datos_crudos --salida figuras
  2) En la app web: importar `Predictor` y llamar `predictor.predecir(ruta_o_imagen)`.
     Devuelve clase, probabilidades, decisión de alerta y el mapa Grad-CAM (PNG base64).

Requiere los pesos guardados con `entrenar.py --guardar-pesos`.
"""
import argparse
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLASES_ALERTA = ["other_activities", "talking_phone", "texting_phone"]


def construir(modelo: str, n_clases: int, canales_base: int, dropout: float):
    """Reconstruye la arquitectura (sin pesos preentrenados: los cargamos del .pt)."""
    import torch.nn as nn
    if modelo == "cnn_scratch":
        from cnn_desde_cero import CNNDesdeCero
        return CNNDesdeCero(num_clases=n_clases, canales_base=canales_base, dropout=dropout)
    import torchvision.models as models
    if modelo == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_clases))
    elif modelo == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, n_clases))
    else:
        raise ValueError(modelo)
    return m


def ultima_conv(modelo, nombre: str):
    """Devuelve la última capa convolucional, donde se engancha Grad-CAM."""
    if nombre == "resnet18":
        return modelo.layer4[-1]
    if nombre == "mobilenet_v2":
        return modelo.features[-1]
    # cnn_scratch: el último Conv2d dentro de .features
    import torch.nn as nn
    convs = [m for m in modelo.features if isinstance(m, nn.Conv2d)]
    return convs[-1]


class Predictor:
    """Carga un modelo entrenado y expone predecir() + Grad-CAM. Reutilizable en la app."""

    def __init__(self, ruta_pesos, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(ruta_pesos, map_location=self.device, weights_only=False)
        self.clases = list(ckpt["clases"])
        self.nombre = ckpt["modelo"]
        self.img_size = int(ckpt.get("img_size", 160))
        self.modelo = construir(self.nombre, len(self.clases),
                                int(ckpt.get("canales_base", 32)), float(ckpt.get("dropout", 0.3)))
        self.modelo.load_state_dict(ckpt["state_dict"])
        self.modelo.to(self.device).eval()
        self.idx_alerta = [self.clases.index(c) for c in CLASES_ALERTA if c in self.clases]
        # activaciones y gradientes de la última conv
        self._act = None
        self._grad = None
        capa = ultima_conv(self.modelo, self.nombre)
        capa.register_forward_hook(lambda m, i, o: setattr(self, "_act", o.detach()))
        capa.register_full_backward_hook(lambda m, gi, go: setattr(self, "_grad", go[0].detach()))

    def _tensor(self, imagen):
        if isinstance(imagen, (str, Path)):
            imagen = Image.open(imagen)
        img = imagen.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return ((x - MEDIA) / STD).to(self.device), img

    def predecir(self, imagen, con_gradcam=True, umbral_alerta=0.5):
        """Devuelve dict: clase, probabilidades {clase:prob}, prob_alerta, alerta, y gradcam_png_base64."""
        x, img_rgb = self._tensor(imagen)
        x.requires_grad_(True)
        logits = self.modelo(x)
        probs = F.softmax(logits, dim=1)[0]
        probs_v = probs.detach()  # valores para leer/reportar (sin el grafo de gradientes)
        idx = int(probs_v.argmax())
        prob_alerta = float(probs_v[self.idx_alerta].sum())

        salida = {
            "clase": self.clases[idx],
            "probabilidades": {c: round(float(probs_v[i]), 4) for i, c in enumerate(self.clases)},
            "prob_alerta": round(prob_alerta, 4),
            "alerta": bool(prob_alerta >= umbral_alerta),
        }
        if con_gradcam:
            self.modelo.zero_grad()
            logits[0, idx].backward()
            pesos = self._grad.mean(dim=(2, 3), keepdim=True)         # importancia de cada canal
            mapa = F.relu((pesos * self._act).sum(1))[0]             # combinación ponderada
            mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
            mapa = mapa.cpu().numpy()
            salida["gradcam_png_base64"] = self._superponer(img_rgb, mapa)
        return salida

    def _superponer(self, img_rgb, mapa):
        """Superpone el mapa de calor sobre la imagen y lo devuelve como PNG en base64."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.cm as cm
        mapa_img = Image.fromarray((mapa * 255).astype(np.uint8)).resize(img_rgb.size, Image.BILINEAR)
        heat = cm.jet(np.asarray(mapa_img) / 255.0)[:, :, :3]
        mezcla = (0.55 * np.asarray(img_rgb) / 255.0 + 0.45 * heat)
        buf = io.BytesIO()
        Image.fromarray((mezcla * 255).astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()


def _buscar(raiz: Path, *nombres) -> Path | None:
    """Devuelve el primer archivo que coincida con alguno de los patrones bajo 'raiz'."""
    for patron in nombres:
        encontrado = next(raiz.rglob(patron), None)
        if encontrado is not None:
            return encontrado
    return None


def _base_imagenes(datos: Path, rutas) -> Path:
    """
    Encuentra la carpeta que contiene las subcarpetas de clase. Tolera que el
    dataset de Kaggle tenga un nivel extra (p. ej. 'Multi-Class Driver Behavior
    Image Dataset/turning/...').
    """
    r0 = str(rutas[0]).replace("\\", "/")
    if (datos / r0).exists():
        return datos
    clase0 = r0.split("/")[0]
    for d in datos.rglob(clase0):
        if d.is_dir() and (d.parent / r0).exists():
            return d.parent
    return datos  # se deja igual; el montaje avisará si no halla imágenes


def montaje(pesos: Path, pred: Path, datos: Path, salida: Path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    predictor = Predictor(pesos)
    d = np.load(pred, allow_pickle=False)
    clases = list(map(str, d["clases"]))
    y, p, probs, rutas = d["test_y"], d["test_pred"], d["test_probs"], d["test_rutas"]
    conf = probs.max(1)
    sel_ac = np.where(y == p)[0]; sel_ac = sel_ac[np.argsort(-conf[sel_ac])][:n]
    sel_er = np.where(y != p)[0]; sel_er = sel_er[np.argsort(-conf[sel_er])][:n]
    idxs = list(sel_ac) + list(sel_er)

    base = _base_imagenes(datos, rutas)
    if base != datos:
        print(f"[gradcam] imágenes encontradas en subcarpeta: {base}")

    fig, ejes = plt.subplots(2, len(idxs), figsize=(2.6 * len(idxs), 5.6))
    for col, i in enumerate(idxs):
        ruta_img = base / str(rutas[i]).replace("\\", "/")
        if not ruta_img.exists():  # último recurso: buscar por nombre de archivo
            alterno = next(base.rglob(Path(str(rutas[i])).name), None)
            if alterno is not None:
                ruta_img = alterno
        try:
            img = Image.open(ruta_img).convert("RGB")
        except Exception:
            for fila in range(2):
                ejes[fila, col].axis("off"); ejes[fila, col].text(0.5, 0.5, "no\nhallada", ha="center")
            continue
        r = predictor.predecir(img)
        heat = Image.open(io.BytesIO(base64.b64decode(r["gradcam_png_base64"])))
        ejes[0, col].imshow(img); ejes[0, col].axis("off")
        ejes[1, col].imshow(heat); ejes[1, col].axis("off")
        col_t = "green" if y[i] == p[i] else "red"
        ejes[0, col].set_title(f"real {clases[y[i]]}\npred {clases[p[i]]}", fontsize=8, color=col_t)
    ejes[0, 0].set_ylabel("original", fontsize=10)
    ejes[1, 0].set_ylabel("Grad-CAM", fontsize=10)
    fig.suptitle("Grad-CAM: izquierda aciertos, derecha errores", fontsize=12)
    fig.tight_layout()
    salida.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida / "m2_gradcam.png", dpi=140)
    plt.close(fig)
    print("[gradcam] ok -> m2_gradcam.png")


def main():
    ap = argparse.ArgumentParser(description="Grad-CAM Módulo 2")
    ap.add_argument("--raiz", type=Path, default=None,
                    help="Carpeta donde autodetectar pesos, predicciones e imágenes "
                         "(p. ej. /kaggle/input). Si se da, no hace falta --pesos/--pred/--datos.")
    ap.add_argument("--pesos", type=Path, default=None)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--datos", type=Path, default=None)
    ap.add_argument("--salida", type=Path, default=Path("figuras"))
    ap.add_argument("--n", type=int, default=6, help="Aciertos y errores a mostrar (de cada uno)")
    args = ap.parse_args()

    pesos, pred, datos = args.pesos, args.pred, args.datos
    if args.raiz is not None:
        pesos = pesos or _buscar(args.raiz, "m2_resnet18_modelo_s42.pt", "*modelo*s42.pt", "*modelo*.pt")
        pred = pred or _buscar(args.raiz, "m2_resnet18_modelo_s42.npz", "*modelo*s42.npz", "*modelo*.npz")
        if datos is None:
            carpeta_turning = _buscar(args.raiz, "turning")
            datos = carpeta_turning.parent if carpeta_turning is not None else args.raiz
        print(f"[gradcam] pesos: {pesos}\n[gradcam] predicciones: {pred}\n[gradcam] imágenes (raíz): {datos}")

    faltan = [n for n, v in [("--pesos", pesos), ("--pred", pred), ("--datos", datos)] if v is None]
    if faltan:
        ap.error("No se encontraron: " + ", ".join(faltan) +
                 ". Pásalos a mano o revisa --raiz (¿apunta a la carpeta correcta?).")

    args.salida.mkdir(parents=True, exist_ok=True)
    montaje(pesos, pred, datos, args.salida, args.n)


if __name__ == "__main__":
    main()
