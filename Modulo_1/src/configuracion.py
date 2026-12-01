"""Lectura de config/modelos.yaml con cambios desde la línea de comandos.

    --set clave.subclave=valor   (se puede repetir; el valor se lee como YAML:
                                  20, 0.003, true, [7, 14], adam)
    --config ruta.yaml           (otro archivo de configuración)
"""
import argparse
import copy
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[1]
ARCHIVO = BASE / "config" / "modelos.yaml"


def aplicar(cfg, cambios):
    cfg = copy.deepcopy(cfg)
    for cambio in cambios or []:
        clave, _, valor = cambio.partition("=")
        if not _:
            raise SystemExit(f"--set necesita clave=valor: {cambio}")
        *ruta, ultima = clave.strip().split(".")
        nodo = cfg
        for k in ruta:
            if not isinstance(nodo.get(k), dict):
                raise SystemExit(f"Clave desconocida en --set: {clave}")
            nodo = nodo[k]
        if ultima not in nodo:
            raise SystemExit(f"Clave desconocida en --set: {clave}")
        nodo[ultima] = yaml.safe_load(valor)
    return cfg


def cargar(cambios=None, archivo=ARCHIVO):
    with open(archivo, encoding="utf-8") as f:
        return aplicar(yaml.safe_load(f), cambios)


def argumentos(parser=None):
    """Agrega --set y --config a un parser."""
    parser = parser or argparse.ArgumentParser()
    parser.add_argument("--set", action="append", default=[], metavar="CLAVE=VALOR",
                        help="cambia un parámetro de config/modelos.yaml")
    parser.add_argument("--config", default=str(ARCHIVO), help="archivo de configuración")
    return parser


def cuantiles(cfg):
    c = cfg["cuantiles_guardados"]
    n = int(round((c["hasta"] - c["desde"]) / c["paso"])) + 1
    return [round(c["desde"] + i * c["paso"], 4) for i in range(n)]
