"""
Fase 3 - Módulo 2: Red Convolucional entrenada desde cero (sin pesos preentrenados),
con soporte de reanudación desde checkpoint.

Uso:
    python cnn_desde_cero.py --datos datos_crudos --semilla 42 --epocas 25 --lr 1e-3 --dropout 0.3 --aug
    python cnn_desde_cero.py --datos datos_crudos --semilla 42 --epocas 35 --lr 1e-3 --dropout 0.3 --aug --reanudar
    python cnn_desde_cero.py --datos datos_crudos --semilla 42 --epocas 2 --demo
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DatasetConduccion(Dataset):
    def __init__(self, df: pd.DataFrame, ruta_datos: Path, mapa_clases: dict[str, int], transform):
        self.rutas = [ruta_datos / str(r).replace("\\", "/") for r in df["ruta"]]
        self.etiquetas = [mapa_clases[c] for c in df["clase"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rutas)

    def __getitem__(self, idx: int):
        with Image.open(self.rutas[idx]) as img:
            x = img.convert("RGB")
        if self.transform is not None:
            x = self.transform(x)
        return x, self.etiquetas[idx]


class CNNDesdeCero(nn.Module):
    """
    Arquitectura CNN compacta desde cero con 4 bloques Conv2d + BatchNorm + ReLU + MaxPool
    y cabeza clasificadora con Dropout.
    """
    def __init__(self, num_clases: int = 5, canales_base: int = 32, dropout: float = 0.3):
        super().__init__()
        c1, c2, c3, c4 = canales_base, canales_base * 2, canales_base * 4, canales_base * 8
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c3, c4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4, num_clases),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def construir_transforms(img_size: int, usar_aug: bool):
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if usar_aug:
        train_tf = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomRotation(degrees=10),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            T.ToTensor(),
            norm,
        ])
    else:
        train_tf = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            norm,
        ])

    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluar_modelo(modelo: nn.Module, loader: DataLoader, criterio: nn.Module, device: torch.device):
    modelo.eval()
    perdida_total = 0.0
    n_muestras = 0
    y_reales = []
    y_preds = []
    probs_todas = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = modelo(x)
        loss = criterio(logits, y)

        bs = y.size(0)
        perdida_total += loss.item() * bs
        n_muestras += bs

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        y_reales.append(y.cpu().numpy())
        y_preds.append(preds.cpu().numpy())
        probs_todas.append(probs.cpu().numpy())

    y_true = np.concatenate(y_reales)
    y_pred = np.concatenate(y_preds)
    probs_arr = np.vstack(probs_todas)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {
        "loss": perdida_total / max(n_muestras, 1),
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_arr,
    }


def main():
    parser = argparse.ArgumentParser(description="CNN desde cero - Módulo 2")
    parser.add_argument("--datos", type=Path, required=True)
    parser.add_argument("--particiones", type=Path, default=Path("resultados/m2_particiones.csv"))
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--canales-base", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epocas", type=int, default=25)
    parser.add_argument("--paciencia", type=int, default=6)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--aug", action="store_true", help="Activa data augmentation en entrenamiento")
    parser.add_argument("--reanudar", action="store_true", help="Reanuda desde el checkpoint guardado si existe")
    parser.add_argument("--demo", action="store_true", help="Modo rápido (<2 min) para pruebas en vivo")
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    parser.add_argument("--modelos", type=Path, default=Path("modelos"))
    args = parser.parse_args()

    if args.demo:
        args.epocas = min(args.epocas, 3)

    t0 = time.perf_counter()
    fijar_semilla(args.semilla)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.particiones)
    if args.demo:
        df = df.groupby(["particion", "clase"], group_keys=False).apply(
            lambda g: g.sample(min(len(g), 60), random_state=args.semilla)
        )

    if "clase" not in df.columns:
        raise KeyError(
            f"No se encontró la columna 'clase' en '{args.particiones}'. "
            f"Columnas disponibles: {list(df.columns)}"
        )
    clases = sorted(df["clase"].unique())
    mapa_clases = {c: i for i, c in enumerate(clases)}

    train_tf, eval_tf = construir_transforms(args.img_size, args.aug)
    ds_train = DatasetConduccion(df[df["particion"] == "train"], args.datos, mapa_clases, train_tf)
    ds_val = DatasetConduccion(df[df["particion"] == "val"], args.datos, mapa_clases, eval_tf)
    ds_test = DatasetConduccion(df[df["particion"] == "test"], args.datos, mapa_clases, eval_tf)

    pin = device.type == "cuda"
    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    loader_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    loader_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    modelo = CNNDesdeCero(
        num_clases=len(clases),
        canales_base=args.canales_base,
        dropout=args.dropout,
    ).to(device)

    params_entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.salida.mkdir(parents=True, exist_ok=True)
    args.modelos.mkdir(parents=True, exist_ok=True)
    etiqueta_modo = "demo" if args.demo else "full"
    ckpt_path = args.modelos / f"m2_cnn_scratch_{etiqueta_modo}_s{args.semilla}.pt"

    epoca_inicio = 1
    mejor_val_loss = float("inf")
    mejor_epoca = 0
    sin_mejora = 0
    historial = []

    if args.reanudar:
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            modelo.load_state_dict(ckpt["state_dict"])
            if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
                optimizador.load_state_dict(ckpt["optimizer_state_dict"])
            epoca_inicio = int(ckpt.get("epoca", 0)) + 1
            mejor_val_loss = float(ckpt.get("mejor_val_loss", float("inf")))
            mejor_epoca = int(ckpt.get("mejor_epoca", 0))
            sin_mejora = int(ckpt.get("sin_mejora", 0))
            historial = list(ckpt.get("historial", []))
            print(
                f"Reanudando desde {ckpt_path} | Época inicial: {epoca_inicio} | "
                f"Mejor val_loss previo: {mejor_val_loss:.4f} (época {mejor_epoca}) | "
                f"Paciencia acumulada: {sin_mejora}/{args.paciencia}"
            )
        else:
            print(f"[AVISO] --reanudar activado, pero no se encontró '{ckpt_path}'. Iniciando desde época 1.")

    if epoca_inicio > args.epocas:
        print(
            f"La época inicial ({epoca_inicio}) ya supera --epocas ({args.epocas}). "
            "Sube --epocas si deseas entrenar más épocas; procediendo a evaluar en TEST."
        )
    else:
        print(f"Entrenando CNN desde cero en {device} | Parámetros entrenables: {params_entrenables:,}")

    for epoca in range(epoca_inicio, args.epocas + 1):
        modelo.train()
        loss_train_acum = 0.0
        n_train = 0

        for x, y in loader_train:
            x = x.to(device, non_blocking=pin)
            y = y.to(device, non_blocking=pin)

            optimizador.zero_grad()
            logits = modelo(x)
            loss = criterio(logits, y)
            loss.backward()
            optimizador.step()

            loss_train_acum += loss.item() * y.size(0)
            n_train += y.size(0)

        train_loss = loss_train_acum / max(n_train, 1)
        res_val = evaluar_modelo(modelo, loader_val, criterio, device)

        mejoro = res_val["loss"] < mejor_val_loss - 1e-5
        if mejoro:
            mejor_val_loss = res_val["loss"]
            mejor_epoca = epoca
            sin_mejora = 0
            mejores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            mejores_pesos = None

        historial.append({
            "epoca": epoca,
            "train_loss": round(float(train_loss), 5),
            "val_loss": round(float(res_val["loss"]), 5),
            "val_accuracy": round(float(res_val["accuracy"]), 4),
            "val_f1_macro": round(float(res_val["f1_macro"]), 4),
        })

        print(
            f"Época {epoca:02d}/{args.epocas:02d} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {res_val['loss']:.4f} | "
            f"val_acc: {res_val['accuracy']:.4f} | "
            f"val_f1: {res_val['f1_macro']:.4f} | "
            f"paciencia: {sin_mejora}/{args.paciencia}"
        )

        # Guardamos estado completo para poder reanudar si se interrumpe o se detiene
        payload_ckpt = {
            "epoca": epoca,
            "state_dict": mejores_pesos if mejores_pesos is not None else (
                torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
                if ckpt_path.exists() else modelo.state_dict()
            ),
            "ultimo_state_dict": modelo.state_dict(),
            "optimizer_state_dict": optimizador.state_dict(),
            "mejor_val_loss": float(mejor_val_loss),
            "mejor_epoca": int(mejor_epoca),
            "sin_mejora": int(sin_mejora),
            "historial": historial,
            "clases": clases,
            "img_size": args.img_size,
            "canales_base": args.canales_base,
            "dropout": args.dropout,
            "semilla": args.semilla,
        }
        torch.save(payload_ckpt, ckpt_path)

        if sin_mejora >= args.paciencia:
            print(f"Parada temprana activada en época {epoca} (mejor época: {mejor_epoca}).")
            break

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        modelo.load_state_dict(ckpt["state_dict"])
        mejor_epoca = int(ckpt.get("mejor_epoca", mejor_epoca))
        historial = list(ckpt.get("historial", historial))

    res_test = evaluar_modelo(modelo, loader_test, criterio, device)
    elapsed = time.perf_counter() - t0

    prec, rec, f1_cls, soporte = precision_recall_fscore_support(
        res_test["y_true"], res_test["y_pred"], labels=list(range(len(clases))), zero_division=0
    )
    df_clases = pd.DataFrame({
        "clase": clases,
        "precision": np.round(prec, 4),
        "recall_sensibilidad": np.round(rec, 4),
        "f1_score": np.round(f1_cls, 4),
        "soporte": soporte,
    })

    print("\n" + "=" * 65)
    print(f"EVALUACIÓN EN TEST (Mejor época: {mejor_epoca} | Semilla: {args.semilla})")
    print("=" * 65)
    print(f"Tiempo total: {elapsed:.2f} s | Parámetros entrenables: {params_entrenables:,}")
    print(f"TEST -> Exactitud: {res_test['accuracy']:.4f} | F1 macro: {res_test['f1_macro']:.4f}")
    print("\nMétricas por clase (TEST):")
    print(df_clases.to_string(index=False))
    print("\nReporte completo:")
    print(classification_report(res_test["y_true"], res_test["y_pred"], target_names=clases, digits=4, zero_division=0))
    print("Matriz de confusión (TEST):")
    print(confusion_matrix(res_test["y_true"], res_test["y_pred"]))

    resumen = {
        "modelo": "cnn_desde_cero",
        "semilla": args.semilla,
        "mejor_epoca": mejor_epoca,
        "epocas_ejecutadas": len(historial),
        "reanudado": args.reanudar,
        "parametros_entrenables": params_entrenables,
        "tiempo_seg": round(elapsed, 3),
        "aug": args.aug,
        "demo": args.demo,
        "lr": args.lr,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "img_size": args.img_size,
        "canales_base": args.canales_base,
        "test_accuracy": round(float(res_test["accuracy"]), 4),
        "test_f1_macro": round(float(res_test["f1_macro"]), 4),
        "historial": historial,
    }
    with open(args.salida / f"m2_cnn_scratch_{etiqueta_modo}_s{args.semilla}.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2)


if __name__ == "__main__":
    main()