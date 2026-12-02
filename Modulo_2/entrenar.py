"""
Módulo 2 - Entrenamiento sobre la caché de imágenes (cache_imagenes.py).

Sirve para las dos redes que pide el enunciado:
    --modelo resnet18 | mobilenet_v2   -> red PREENTRENADA con ajuste fino  (red b)
    --modelo cnn_scratch               -> su CNN desde cero (cnn_desde_cero.py)  (red a)

Qué hace además de entrenar (y por qué):
  * Guarda el historial COMPLETO de todas las épocas (curvas de aprendizaje).
  * Guarda las predicciones y probabilidades de val y test en un .npz
    (matriz de confusión, 10 aciertos/10 errores, Grad-CAM y la política de
    alertas se calculan después SIN reentrenar).
  * Una ejecución = una semilla. Para las 30 semillas se repite el comando
    cambiando --semilla (ver el bucle al final de este docstring).

Uso (ajuste fino, imágenes de 224 px):
    python entrenar.py --modelo resnet18 --img-size 224 --epocas 15 --lr 1e-3 \
        --lr-backbone-factor 0.1 --congelar-epocas 2 --aug --semilla 42

Uso (CNN desde cero, imágenes de 160 px):
    python entrenar.py --modelo cnn_scratch --img-size 160 --epocas 40 --lr 1e-3 --aug --semilla 42

Prueba rápida (< 2 min, modo demo):
    python entrenar.py --modelo resnet18 --img-size 224 --demo

30 semillas (bash):
    for s in $(seq 1 30); do python entrenar.py --modelo resnet18 --img-size 224 \
        --epocas 15 --aug --semilla $s --etiqueta final; done
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PREFIJO_CABEZA = {"resnet18": "fc.", "mobilenet_v2": "classifier."}


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DatasetCache(Dataset):
    """Guarda todas las imágenes (uint8) en memoria; aplica aumento solo si se le da uno."""

    def __init__(self, X: np.ndarray, y: np.ndarray, aumento=None):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.aumento = aumento

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.aumento is not None:
            x = self.aumento(x)
        return x, self.y[i]


def cargar_particion(carpeta: Path, nombre: str):
    d = np.load(carpeta / f"{nombre}.npz", allow_pickle=False)
    return d["X"], d["y"], d["rutas"]


def construir_modelo(nombre: str, n_clases: int, dropout: float, canales_base: int, preentrenado: bool):
    if nombre == "cnn_scratch":
        try:
            from cnn_desde_cero import CNNDesdeCero
        except ImportError as e:
            raise ImportError("Copia cnn_desde_cero.py en la misma carpeta que entrenar.py") from e
        return CNNDesdeCero(num_clases=n_clases, canales_base=canales_base, dropout=dropout)

    import torchvision.models as models
    if nombre == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if preentrenado else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_clases))
    elif nombre == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if preentrenado else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, n_clases))
    else:
        raise ValueError(f"Modelo no soportado: {nombre}")
    return m


def congelar_backbone(modelo: nn.Module, nombre: str, congelado: bool) -> None:
    """Congela (o libera) todo lo que NO es la cabeza clasificadora."""
    if nombre not in PREFIJO_CABEZA:
        return
    pref = PREFIJO_CABEZA[nombre]
    for n, p in modelo.named_parameters():
        if not n.startswith(pref):
            p.requires_grad = not congelado


def normalizar(x_uint8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = x_uint8.to(device, non_blocking=True).float() / 255.0
    return (x - MEDIA.to(device)) / STD.to(device)


@torch.no_grad()
def evaluar(modelo, loader, criterio, device):
    modelo.eval()
    perdida, n = 0.0, 0
    ys, preds, probs = [], [], []
    for x, y in loader:
        x = normalizar(x, device)
        y = y.to(device)
        logits = modelo(x)
        perdida += criterio(logits, y).item() * y.size(0)
        n += y.size(0)
        p = torch.softmax(logits.float(), dim=1)
        ys.append(y.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
        probs.append(p.cpu().numpy())
    y_true, y_pred, p_all = np.concatenate(ys), np.concatenate(preds), np.vstack(probs)
    return {
        "loss": perdida / max(n, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "y_true": y_true, "y_pred": y_pred, "probs": p_all,
    }


def main():
    ap = argparse.ArgumentParser(description="Entrenamiento Módulo 2 sobre caché de imágenes")
    ap.add_argument("--modelo", choices=["resnet18", "mobilenet_v2", "cnn_scratch"], default="resnet18")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje de la cabeza (o de toda la red en cnn_scratch)")
    ap.add_argument("--lr-backbone-factor", type=float, default=0.1,
                    help="Fracción de lr que usa el resto de la red preentrenada (ajuste fino suave)")
    ap.add_argument("--congelar-epocas", type=int, default=0,
                    help="Épocas iniciales entrenando SOLO la cabeza (calentamiento) en redes preentrenadas")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--canales-base", type=int, default=32, help="Solo cnn_scratch")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--aug", action="store_true", help="Aumento de datos en entrenamiento (rotación + color)")
    ap.add_argument("--sin-preentrenar", action="store_true", help="Pesos aleatorios (solo para pruebas sin internet)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--etiqueta", type=str, default="", help="Texto para distinguir experimentos en los nombres de salida")
    ap.add_argument("--guardar-pesos", action="store_true", help="Guarda el .pt (pesa ~45 MB en resnet18; úsalo solo en el modelo final)")
    ap.add_argument("--demo", action="store_true", help="Modo rápido (<2 min): pocas épocas y pocas imágenes")
    ap.add_argument("--salida", type=Path, default=Path("resultados"))
    args = ap.parse_args()

    if args.demo:
        args.epocas = min(args.epocas, 3)
        args.congelar_epocas = min(args.congelar_epocas, 1)

    t0 = time.perf_counter()
    fijar_semilla(args.semilla)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = device.type == "cuda"

    carpeta = args.cache / f"img{args.img_size}"
    clases = json.load(open(carpeta / "clases.json", encoding="utf-8"))
    Xtr, ytr, _ = cargar_particion(carpeta, "train")
    Xva, yva, rutas_va = cargar_particion(carpeta, "val")
    Xte, yte, rutas_te = cargar_particion(carpeta, "test")
    if args.demo:  # submuestra pequeña y reproducible
        rng = np.random.default_rng(args.semilla)
        sel = lambda n: rng.choice(n, size=min(n, 300), replace=False)
        i = sel(len(ytr)); Xtr, ytr = Xtr[i], ytr[i]
        i = sel(len(yva)); Xva, yva, rutas_va = Xva[i], yva[i], rutas_va[i]
        i = sel(len(yte)); Xte, yte, rutas_te = Xte[i], yte[i], rutas_te[i]

    aumento = None
    if args.aug:
        aumento = v2.Compose([
            v2.RandomRotation(degrees=10),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ])
    g = torch.Generator().manual_seed(args.semilla)
    pin = device.type == "cuda"
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=pin)
    loader_tr = DataLoader(DatasetCache(Xtr, ytr, aumento), shuffle=True, generator=g, **kw)
    loader_va = DataLoader(DatasetCache(Xva, yva), shuffle=False, **kw)
    loader_te = DataLoader(DatasetCache(Xte, yte), shuffle=False, **kw)

    modelo = construir_modelo(args.modelo, len(clases), args.dropout, args.canales_base,
                              preentrenado=not args.sin_preentrenar).to(device)
    params_totales = sum(p.numel() for p in modelo.parameters())
    if args.modelo in PREFIJO_CABEZA:
        pref = PREFIJO_CABEZA[args.modelo]
        cabeza = [p for n, p in modelo.named_parameters() if n.startswith(pref)]
        resto = [p for n, p in modelo.named_parameters() if not n.startswith(pref)]
        params_cabeza = sum(p.numel() for p in cabeza)
        optim = torch.optim.AdamW(
            [{"params": cabeza, "lr": args.lr},
             {"params": resto, "lr": args.lr * args.lr_backbone_factor}],
            weight_decay=args.weight_decay)
    else:
        params_cabeza = params_totales
        optim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epocas)
    scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)
    criterio = nn.CrossEntropyLoss()

    mejor_loss, mejor_epoca, sin_mejora, mejores_pesos = float("inf"), 0, 0, None
    historial = []
    print(f"{args.modelo} | dispositivo: {device} | parámetros totales: {params_totales:,} "
          f"| cabeza: {params_cabeza:,} | train: {len(ytr)} val: {len(yva)} test: {len(yte)}")

    for epoca in range(1, args.epocas + 1):
        if args.congelar_epocas > 0:
            congelar_backbone(modelo, args.modelo, congelado=(epoca <= args.congelar_epocas))
        modelo.train()
        acum, n = 0.0, 0
        t_ep = time.perf_counter()
        for x, y in loader_tr:
            x, y = normalizar(x, device), y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
                loss = criterio(modelo(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            acum += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        train_loss = acum / max(n, 1)
        rv = evaluar(modelo, loader_va, criterio, device)

        if rv["loss"] < mejor_loss - 1e-5:
            mejor_loss, mejor_epoca, sin_mejora = rv["loss"], epoca, 0
            mejores_pesos = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
        historial.append({"epoca": epoca, "train_loss": round(train_loss, 5),
                          "val_loss": round(rv["loss"], 5), "val_accuracy": round(rv["accuracy"], 4),
                          "val_f1_macro": round(rv["f1_macro"], 4),
                          "seg_epoca": round(time.perf_counter() - t_ep, 1)})
        print(f"Época {epoca:02d}/{args.epocas} | train_loss {train_loss:.4f} | val_loss {rv['loss']:.4f} "
              f"| val_acc {rv['accuracy']:.4f} | val_f1 {rv['f1_macro']:.4f} | paciencia {sin_mejora}/{args.paciencia}")
        if epoca > args.congelar_epocas and sin_mejora >= args.paciencia:
            print(f"Parada temprana en la época {epoca} (mejor: {mejor_epoca}).")
            break

    modelo.load_state_dict(mejores_pesos)  # evaluamos con la mejor época según validación
    rv = evaluar(modelo, loader_va, criterio, device)
    rt = evaluar(modelo, loader_te, criterio, device)
    elapsed = time.perf_counter() - t0
    prec, rec, f1c, sop = precision_recall_fscore_support(
        rt["y_true"], rt["y_pred"], labels=list(range(len(clases))), zero_division=0)

    nombre = f"m2_{args.modelo}" + (f"_{args.etiqueta}" if args.etiqueta else "") + f"_s{args.semilla}"
    (args.salida / "predicciones").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.salida / "predicciones" / f"{nombre}.npz",
        val_y=rv["y_true"], val_pred=rv["y_pred"], val_probs=rv["probs"], val_rutas=rutas_va,
        test_y=rt["y_true"], test_pred=rt["y_pred"], test_probs=rt["probs"], test_rutas=rutas_te,
        clases=np.array(clases))
    resumen = {
        "modelo": args.modelo, "semilla": args.semilla, "etiqueta": args.etiqueta, "demo": args.demo,
        "preentrenado": args.modelo != "cnn_scratch" and not args.sin_preentrenar,
        "parametros_totales": params_totales, "parametros_cabeza": params_cabeza,
        "parametros_entrenables_finales": sum(p.numel() for p in modelo.parameters() if p.requires_grad),
        "hiperparametros": {k: getattr(args, k) for k in [
            "img_size", "epocas", "paciencia", "lr", "lr_backbone_factor", "congelar_epocas",
            "weight_decay", "dropout", "canales_base", "batch_size", "aug"]},
        "mejor_epoca": mejor_epoca, "epocas_ejecutadas": len(historial), "tiempo_seg": round(elapsed, 1),
        "val_accuracy": round(rv["accuracy"], 4), "val_f1_macro": round(rv["f1_macro"], 4),
        "test_accuracy": round(rt["accuracy"], 4), "test_f1_macro": round(rt["f1_macro"], 4),
        "por_clase_test": {c: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                               "f1": round(float(f), 4), "soporte": int(s)}
                           for c, p, r, f, s in zip(clases, prec, rec, f1c, sop)},
        "historial": historial,
    }
    with open(args.salida / f"{nombre}.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    if args.guardar_pesos:
        torch.save({"state_dict": modelo.state_dict(), "clases": clases, "modelo": args.modelo,
                    "img_size": args.img_size, "canales_base": args.canales_base,
                    "dropout": args.dropout}, args.salida / f"{nombre}.pt")
    print(f"\nTEST -> exactitud {rt['accuracy']:.4f} | F1 macro {rt['f1_macro']:.4f} | "
          f"{elapsed:.0f} s | guardado: {args.salida / (nombre + '.json')}")


if __name__ == "__main__":
    main()
