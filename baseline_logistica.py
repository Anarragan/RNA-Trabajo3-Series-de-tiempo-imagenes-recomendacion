"""
Fase 3 (Baseline) - Módulo 2: Regresión logística multinomial sobre embeddings
de una red preentrenada congelada, usando las particiones sin fuga.

Uso:
    python baseline_logistica.py --datos datos_crudos --backbone resnet18 --semilla 42
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as T


class DatasetParticion(Dataset):
    def __init__(self, df: pd.DataFrame, ruta_datos: Path, mapa_clases: dict[str, int], transform):
        self.rutas = [ruta_datos / r for r in df["ruta"]]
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


def construir_extractor(backbone: str, device: torch.device) -> nn.Module:
    if backbone == "resnet18":
        pesos = models.ResNet18_Weights.DEFAULT
        modelo = models.resnet18(weights=pesos)
        modelo.fc = nn.Identity()
    elif backbone == "mobilenet_v2":
        pesos = models.MobileNet_V2_Weights.DEFAULT
        modelo = models.mobilenet_v2(weights=pesos)
        modelo.classifier = nn.Identity()
    else:
        raise ValueError(f"Backbone no soportado: {backbone}. Usa 'resnet18' o 'mobilenet_v2'.")

    for param in modelo.parameters():
        param.requires_grad = False
    modelo.eval()
    return modelo.to(device)


@torch.no_grad()
def extraer_embeddings(
    df: pd.DataFrame,
    ruta_datos: Path,
    mapa_clases: dict[str, int],
    extractor: nn.Module,
    transform,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    ds = DatasetParticion(df, ruta_datos, mapa_clases, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device)
        emb = extractor(x).cpu().numpy()
        feats.append(emb)
        labels.append(y.numpy())
    return np.vstack(feats), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser(description="Baseline Módulo 2: Regresión logística sobre embeddings")
    parser.add_argument("--datos", type=Path, required=True, help="Carpeta raíz del dataset")
    parser.add_argument("--particiones", type=Path, default=Path("resultados/m2_particiones.csv"))
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "mobilenet_v2"])
    parser.add_argument("--c-reg", type=float, default=1.0, help="Inverso de regularización L2 (C) en LogisticRegression")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.particiones)
    clases = sorted(df["clase"].unique())
    mapa_clases = {c: i for i, c in enumerate(clases)}

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cache_path = args.salida / f"m2_embeddings_{args.backbone}.npz"
    args.salida.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        data = np.load(cache_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        X_test, y_test = data["X_test"], data["y_test"]
        print(f"Embeddings cargados desde caché: {cache_path}")
    else:
        print(f"Extrayendo embeddings con {args.backbone} congelado en {device}...")
        extractor = construir_extractor(args.backbone, device)
        X_train, y_train = extraer_embeddings(
            df[df["particion"] == "train"], args.datos, mapa_clases, extractor, transform, device
        )
        X_val, y_val = extraer_embeddings(
            df[df["particion"] == "val"], args.datos, mapa_clases, extractor, transform, device
        )
        X_test, y_test = extraer_embeddings(
            df[df["particion"] == "test"], args.datos, mapa_clases, extractor, transform, device
        )
        np.savez_compressed(
            cache_path,
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
        )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(
        C=args.c_reg,
        max_iter=1000,
        random_state=args.semilla,
    )
    clf.fit(X_train_s, y_train)

    y_val_pred = clf.predict(X_val_s)
    y_test_pred = clf.predict(X_test_s)
    elapsed = time.perf_counter() - t0

    params_entrenables = int(clf.coef_.size + clf.intercept_.size)
    acc_val = accuracy_score(y_val, y_val_pred)
    f1_val = f1_score(y_val, y_val_pred, average="macro")
    acc_test = accuracy_score(y_test, y_test_pred)
    f1_test = f1_score(y_test, y_test_pred, average="macro")

    print("\n" + "=" * 65)
    print(f"BASELINE: {args.backbone.upper()} (congelado) + LOGISTIC REGRESSION (C={args.c_reg})")
    print("=" * 65)
    print(f"Parámetros entrenables del clasificador: {params_entrenables:,}")
    print(f"Tiempo total de ejecución: {elapsed:.2f} s")
    print(f"VAL  -> Exactitud: {acc_val:.4f} | F1 macro: {f1_val:.4f}")
    print(f"TEST -> Exactitud: {acc_test:.4f} | F1 macro: {f1_test:.4f}")
    print("\nReporte por clase (TEST):")
    print(classification_report(y_test, y_test_pred, target_names=clases, digits=4))
    print("Matriz de confusión (TEST, filas=real, columnas=predicho):")
    print(confusion_matrix(y_test, y_test_pred))

    metricas = {
        "modelo": f"logreg_{args.backbone}",
        "c_reg": args.c_reg,
        "semilla": args.semilla,
        "parametros_entrenables": params_entrenables,
        "tiempo_seg": round(elapsed, 3),
        "val_accuracy": round(float(acc_val), 4),
        "val_f1_macro": round(float(f1_val), 4),
        "test_accuracy": round(float(acc_test), 4),
        "test_f1_macro": round(float(f1_test), 4),
    }
    with open(args.salida / f"m2_baseline_{args.backbone}_C{args.c_reg}.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2)


if __name__ == "__main__":
    main()