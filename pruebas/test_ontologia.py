"""La ontología y el código dicen lo mismo."""
import importlib
import os
import re
import numpy as np
import pandas as pd
import pytest
import yaml
from teo.app import ejemplo
from teo.app.formulario import a_config
from teo.funciones import FUNCIONES, Medir
from teo.imagen.abrir import guardar
from teo.mundo3d import analizar as a3, extraer as e3
from teo.tabla import leer_objetos

with open(os.path.join(os.path.dirname(__file__), "..", "ontologia.yaml"), encoding="utf8") as f:
    O = yaml.safe_load(f)


def sin_definir(columnas, entidad):
    patrones = [re.sub(r"<\w+>", ".+", re.escape(c).replace(r"\<", "<").replace(r"\>", ">")) for m in O["medidas"][entidad].values() for c in m.get("columnas", [])]
    return [c for c in columnas if not any(re.fullmatch(p, c) for p in patrones)]


def test_cada_proceso_existe():
    rutas = [r for mundo in O["procesos"].values() for etapa in mundo.values() for r in etapa] + [r["funcion"] for r in O["relaciones"].values() if "funcion" in r]
    for r in rutas:
        modulo, funcion = r.rsplit(".", 1)
        assert callable(getattr(importlib.import_module("teo." + modulo), funcion)), r


def test_cada_columna_esta_definida(tmp_path):
    c = a_config(ejemplo.tabla(str(tmp_path)))
    n = leer_objetos(c)
    n = n[n.t == 0].reset_index(drop=True)
    n["es_negativas"] = 1 - n.es_positivas
    n[["eje_x", "eje_y", "eje_z"]] = np.random.default_rng(0).normal(size=(len(n), 3))
    n = e3.medir(n, 5, 20, "positivas", None)
    assert sin_definir(n, "objeto") == []
    inst = a3.resumir(n, {"fuera": [0, 10]}, ["positivas", "negativas"])
    assert sin_definir(inst, "instante") == [] and "segregacion" in inst and "desorden" in inst
    assert sin_definir(["inventada"], "instante") == ["inventada"]


def test_las_funciones_teo_estan_definidas(tmp_path):
    assert list(O["funciones"]) == list(FUNCIONES)
    m = np.zeros((1, 1, 2, 30, 30), np.uint8)
    m[0, 0, 1, 5:15, 5:12] = 255
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        guardar(tmp_path / d / "x.tif", m)
    Medir(str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path))
    s = pd.read_csv(tmp_path / "secciones.csv")
    assert sin_definir(s, "seccion") == [] and s.area.tolist() == [70] and s.media_c1.tolist() == [255]
