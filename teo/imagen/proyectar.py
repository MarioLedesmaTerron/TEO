"""Proyecciones XY y XZ."""
import os
from typing import Literal
import numpy as np
from scipy import ndimage as ndi
from ..funcion import Carpeta, canal_de, funcion, imagenes
from .abrir import guardar, leer


def proyecciones(vol, dxy=1.0, dz=1.0):
    """Máximos XY y XZ; la XZ se repite en Z para que se vea con proporciones reales."""
    return vol.max(axis=0), ndi.zoom(vol.max(axis=1), (dz / dxy, 1), order=0)


def proyectar(vol, vista, metodo="Max Intensity"):
    """ZYX -> 2D. En XZ, cada fila es un plano, sin interpolar."""
    eje = {"XY": 0, "XZ": 1}[vista]
    if metodo == "Max Intensity" or vol.shape[eje] == 1:
        return vol.max(axis=eje)
    s = vol.sum(axis=eje, dtype=float)
    if metodo == "Sum Slices" or vol.dtype.kind == "f":
        return (s if metodo == "Sum Slices" else s / vol.shape[eje]).astype(np.float32)
    return np.floor((s / vol.shape[eje]).astype(np.float32) + 0.5).astype(vol.dtype)       # la media conserva los bits de la imagen, como en Fiji


@funcion("Proyectar", entrada="Carpeta de imágenes", salida="Guardar en", contiene="Solo las que contienen", canal="Canal", metodo="Proyección")
def Proyectar(entrada: Carpeta, salida: Carpeta, contiene: str = "", canal: int = 1, metodo: Literal["Max Intensity", "Average Intensity", "Sum Slices"] = "Max Intensity"):
    """Proyecciones XY y XZ de todas las imágenes de una carpeta, una por plano y con su nombre: para revisar la serie de un vistazo."""
    lista, P = imagenes(entrada, contiene), {"XY": [], "XZ": []}
    os.makedirs(salida, exist_ok=True)
    for f in lista:
        img = leer(os.path.join(entrada, f), sin_cargar=True)
        for v in P:
            P[v].append(proyectar(img[0, canal_de(img, canal, f)], v, metodo))
    for v, L in P.items():
        junta = np.zeros((len(L), max(p.shape[0] for p in L), max(p.shape[1] for p in L)), max((p.dtype.newbyteorder("=") for p in L), key=lambda d: d.itemsize))
        for k, p in enumerate(L):                                   # cada una arriba a la izquierda: las coordenadas valen para la imagen original
            junta[k, :p.shape[0], :p.shape[1]] = p
        guardar(os.path.join(salida, f"proyeccion_{v}.tif"), junta[None, None], unidad="pixel", nombres=lista)
    return f"{len(lista)} imágenes"
