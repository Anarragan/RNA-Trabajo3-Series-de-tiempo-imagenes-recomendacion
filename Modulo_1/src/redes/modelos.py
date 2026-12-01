"""Arquitecturas (MLP y GRU) y entrenamiento común.

Modelo global: una sola red para las 216 rutas, con la ruta como embedding. Salida
directa de los 30 días del horizonte (no recursiva).

Ambas reciben exactamente lo mismo: ventana de L días (pasajeros escalados + calendario),
calendario de los 30 días futuros y la ruta. Cambia solo cómo procesan la ventana:
  MLP: aplana la ventana en un vector y la pasa por capas densas.
  GRU: recorre la ventana día a día con un estado oculto; el último estado se une al
       calendario futuro y a la ruta.

Entrenamiento idéntico para ambas: pérdida L1 enmascarada (solo días observados),
parada temprana con la pérdida de validación, mismas épocas máximas y paciencia
(config/modelos.yaml, sección redes).
"""
import copy
import os
import time

import numpy as np
import torch
from torch import nn

# GPU si está disponible (p. ej. Kaggle). Modo determinista para que cada semilla sea
# reproducible también en GPU.
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DISPOSITIVO.type == "cuda":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class MLP(nn.Module):
    def __init__(self, n_rutas, L, n_pasado, n_futuro, horizonte, capas, unidades,
                 dropout, emb):
        super().__init__()
        self.emb = nn.Embedding(n_rutas, emb)
        bloques, entrada = [], L * n_pasado + n_futuro + emb
        for _ in range(capas):
            bloques += [nn.Linear(entrada, unidades), nn.ReLU(), nn.Dropout(dropout)]
            entrada = unidades
        self.red = nn.Sequential(*bloques, nn.Linear(entrada, horizonte))

    def forward(self, pasado, futuro, ruta):
        x = torch.cat([pasado.flatten(1), futuro, self.emb(ruta)], dim=1)
        return self.red(x)


class GRU(nn.Module):
    def __init__(self, n_rutas, L, n_pasado, n_futuro, horizonte, capas, unidades,
                 dropout, emb):
        super().__init__()
        self.emb = nn.Embedding(n_rutas, emb)
        self.gru = nn.GRU(n_pasado, unidades, num_layers=capas, batch_first=True,
                          dropout=dropout if capas > 1 else 0.0)
        self.cabeza = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(unidades + n_futuro + emb, unidades), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(unidades, horizonte))

    def forward(self, pasado, futuro, ruta):
        _, h = self.gru(pasado)
        return self.cabeza(torch.cat([h[-1], futuro, self.emb(ruta)], dim=1))


ARQUITECTURAS = {"mlp": MLP, "gru": GRU}


def parametros_entrenables(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def fijar_semilla(semilla):
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def _tensores(m):
    return [torch.from_numpy(m[k]) for k in ("pasado", "futuro")] + \
        [torch.from_numpy(m["ruta"]).long()] + \
        [torch.from_numpy(m[k]) for k in ("objetivo", "mascara")]


def _a_dispositivo(m):
    return [x.to(DISPOSITIVO) for x in _tensores(m)]


def _perdida(pred, obj, masc):
    return (torch.abs(pred - obj) * masc).sum() / masc.sum().clamp(min=1)


def predecir(modelo, m, lote=4096):
    modelo.eval()
    p, f, r, _, _ = _a_dispositivo(m)
    with torch.no_grad():
        return torch.cat([modelo(p[i:i + lote], f[i:i + lote], r[i:i + lote])
                          for i in range(0, len(r), lote)]).cpu().numpy()


def construir(familia, cfg, n_rutas, muestras, horizonte):
    _, L, n_pasado = muestras["pasado"].shape
    return ARQUITECTURAS[familia](n_rutas, L, n_pasado, muestras["futuro"].shape[1],
                                  horizonte, cfg["capas"], cfg["unidades"], cfg["dropout"],
                                  cfg["emb"]).to(DISPOSITIVO)


def entrenar(modelo, cfg, entrenamiento, validacion=None, epocas=None, semilla=0,
             epocas_max=40, paciencia=6, tiempo_max=None):
    """Con validación: parada temprana y devuelve el mejor modelo y su época.
    Sin validación (reajuste final): entrena exactamente 'epocas' épocas.
    tiempo_max (s): corta el entrenamiento al superarlo (modo demo).
    Deja en modelo.historial la pérdida (L1 escalada) por época: entrenamiento y validación."""
    inicio = time.perf_counter()
    fijar_semilla(semilla)
    clase = torch.optim.AdamW if cfg["optimizador"] == "adamw" else torch.optim.Adam
    opt = clase(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    datos = _a_dispositivo(entrenamiento)
    val = _a_dispositivo(validacion) if validacion is not None else None
    gen = torch.Generator().manual_seed(semilla)

    mejor, mejor_estado, mejor_epoca, sin_mejora = np.inf, None, 0, 0
    modelo.historial = []
    for epoca in range(1, (epocas or epocas_max) + 1):
        modelo.train()
        orden = torch.randperm(len(datos[2]), generator=gen).to(DISPOSITIVO)
        suma, n = 0.0, 0
        for i in range(0, len(orden), cfg["lote"]):
            j = orden[i:i + cfg["lote"]]
            p, f, r, o, m = (t[j] for t in datos)
            opt.zero_grad()
            perdida = _perdida(modelo(p, f, r), o, m)
            perdida.backward()
            opt.step()
            suma, n = suma + perdida.item() * len(j), n + len(j)
        agotado = tiempo_max is not None and time.perf_counter() - inicio > tiempo_max
        modelo.historial.append({"epoca": epoca, "perdida_entrenamiento": suma / n,
                                 "perdida_validacion": np.nan})
        if val is None:
            if agotado:
                return modelo, epoca
            continue
        modelo.eval()
        with torch.no_grad():
            pv = _perdida(modelo(val[0], val[1], val[2]), val[3], val[4]).item()
        modelo.historial[-1]["perdida_validacion"] = pv
        if pv < mejor - 1e-5:
            mejor, mejor_estado, mejor_epoca, sin_mejora = pv, copy.deepcopy(
                modelo.state_dict()), epoca, 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
        if agotado:
            break
    if val is not None:
        modelo.load_state_dict(mejor_estado)
        return modelo, mejor_epoca
    return modelo, epocas
