"""Tamaño típico de los objetos y control de calidad. La escala sale de la muestra, no se fija a mano."""
import os
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from ..funcion import Carpeta, canal_de, funcion, imagenes, sin_extension
from .abrir import leer
from .cuenca import distancia, maximos, separar
from .limpiar import filtrar, nivel, restar

OCHO = np.ones((3, 3), int)


def _media_senal(p):
    """Media de lo que no es cero; 0 si solo hay un nivel de gris, porque entonces ya es una máscara."""
    v = nivel(p, "media")
    return int(v) if p.min() > 0 or v < p.max() else 0


def _dos(v):
    return tuple(sorted((float(np.mean(v)), float(np.median(v))))) if len(v) else (np.nan, np.nan)


def radio_tipico(vol):
    """(menor, mayor) entre media y mediana de la distancia al borde en el centro de cada objeto, en la proyección máxima."""
    p = vol.max(axis=0)
    m = restar(p, _media_senal(p)) > 0
    if not m.any():
        return np.nan, np.nan
    m = filtrar(m.astype(np.uint8), 1, "median") > 0
    if m.all() or not m.any():
        return np.nan, np.nan
    d = np.clip(distancia(m) + np.float32(0.5), 0, 255).astype(np.uint8)
    return _dos(maximos(d, 1, False)[0])


def _cajas(M):
    """Alto y ancho de cada objeto de una pila de máscaras 2D."""
    r = [(s[0].stop - s[0].start, s[1].stop - s[1].start) for m in M for s in ndi.find_objects(ndi.label(m, OCHO)[0])]
    return np.array(r, float).reshape(-1, 2)


def altura_tipica(vol):
    """(minZ, desviación, maxZ, desviación) en los cortes XZ: tras separar los que se tocan, y quitando además los fragmentos con una apertura."""
    if len(vol) < 2:
        return (np.nan,) * 4
    M = [separar(restar(p, _media_senal(p)) > 0) for p in vol.transpose(1, 0, 2)]
    a = _cajas(M)
    if not len(a):
        return (np.nan,) * 4
    de = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    r = int(min(a[:, 0].mean(), a[:, 1].mean()) / 2)                       # medio objeto: con el tamaño entero la apertura lo borraría todo
    b = _cajas([filtrar(filtrar(m.astype(np.uint8), r, "minimum"), r, "maximum") for m in M])[:, 0]
    return float(a[:, 0].mean()), de(a[:, 0]), float(b.mean()) if len(b) else np.nan, de(b) if len(b) else np.nan


@funcion("Escala", entrada="Carpeta de imágenes", salida="Guardar escala.csv en", canal="Canal de los objetos")
def Escala(entrada: Carpeta, salida: Carpeta, canal: int = 1):
    """Tamaño típico de los objetos de cada imagen, en píxeles y planos: escala.csv. Mejor sobre imágenes ya limpias.

    Radio: distancia al borde en el centro de cada objeto, en la proyección máxima. Altura: alto de los objetos en los cortes XZ.
    """
    lista, filas = imagenes(entrada), []
    os.makedirs(salida, exist_ok=True)
    for i, f in enumerate(lista, 1):
        img = leer(os.path.join(entrada, f))
        vol = img[0, canal_de(img, canal, f)]
        if vol.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"{f} es {vol.dtype}: conviértela antes a 8 o 16 bits")
        filas.append([sin_extension(f), *radio_tipico(vol), *altura_tipica(vol)])
        print(f"{i} de {len(lista)}: {f}", flush=True)
    pd.DataFrame(filas, columns=["imagen", "minR", "maxR", "minZ", "de_minZ", "maxZ", "de_maxZ"]).round(4).to_csv(os.path.join(salida, "escala.csv"), index=False, na_rep="NaN")
    return f"{len(lista)} imágenes"


def escala(secciones, cuantil=0.1):
    """Radio de las secciones en píxeles. Sirve para elegir el radio de la segmentación."""
    r = np.sqrt(secciones.area / np.pi)
    return {"r_min": float(r.quantile(cuantil)), "r_mediana": float(r.median()), "r_max": float(r.quantile(1 - cuantil))}


def calidad_por_plano(secciones, canal=None):
    """Recuento, tamaño y señal por plano: enseña la pérdida en profundidad antes de reconstruir nada."""
    g = secciones.groupby(["t", "z"])
    q = pd.DataFrame({"n": g.size(), "area_mediana": g.area.median()})
    if canal:
        q["intensidad"] = g["suma_" + canal].sum() / g.area.sum()
    return q.reset_index()
