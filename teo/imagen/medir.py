"""Imagen -> tabla de secciones 2D (un corte de un objeto en un plano)."""
import os
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from ..funcion import Carpeta, funcion, imagenes, sin_extension
from .abrir import leer


def medir_secciones(etiquetas, canales=None, umbral=0, t=0):
    """Una fila por sección y plano: área, centro, ejes de la elipse, ángulo y señal de cada canal.

    etiquetas ZYX (0 = fondo); canales {nombre: ZYX}; `umbral` es el fondo de cada canal: un número o {nombre: número}.
    Los ejes son los de la elipse con los mismos momentos de segundo orden, como en scikit-image.
    """
    filas = []
    for z, E in enumerate(etiquetas):
        y, x = np.nonzero(E)
        if not len(y):
            continue
        ids, k = np.unique(E[y, x], return_inverse=True)
        s = lambda w=None: np.bincount(k, weights=w, minlength=len(ids))
        a = s()
        cx, cy = s(x) / a, s(y) / a
        xx = s((x - cx[k]) ** 2) / a + 1 / 12
        yy = s((y - cy[k]) ** 2) / a + 1 / 12
        xy = s((x - cx[k]) * (y - cy[k])) / a
        raiz = np.sqrt((xx - yy) ** 2 / 4 + xy ** 2)
        f = {"t": t, "z": z, "seccion": ids, "area": a, "x": cx, "y": cy,
             "A": 4 * np.sqrt((xx + yy) / 2 + raiz), "B": 4 * np.sqrt(np.maximum((xx + yy) / 2 - raiz, 0)),
             "angulo": np.degrees(np.arctan2(2 * xy, xx - yy) / 2) % 180}
        for nombre, C in (canales or {}).items():
            v = C[z][y, x].astype(float)
            corte = umbral.get(nombre, 0) if isinstance(umbral, dict) else umbral
            f["senal_" + nombre], f["suma_" + nombre] = s(v > corte), s(v)
        filas.append(pd.DataFrame(f))
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


@funcion("Medir", entrada="Carpeta de imágenes", mascaras="Carpeta de máscaras (de Segmentar)", salida="Guardar secciones.csv en", minimo="Área mínima (píxeles)")
def Medir(entrada: Carpeta, mascaras: Carpeta, salida: Carpeta, minimo: int = 0):
    """Una fila por sección y plano: área, centro, elipse (con el área de la sección, como en Fiji) e intensidad media de cada canal. Sale secciones.csv.

    La máscara tiene que llamarse igual que su imagen. El ángulo va del eje x hacia abajo, en grados.
    """
    hay, partes, lista = {sin_extension(f): f for f in imagenes(mascaras)}, [], imagenes(entrada)
    os.makedirs(salida, exist_ok=True)
    for f in lista:
        nombre = sin_extension(f)
        if nombre not in hay:
            print(f"Sin máscara: {f}", flush=True)
            continue
        img, M = leer(os.path.join(entrada, f)), leer(os.path.join(mascaras, hay[nombre]))[:, 0] > 0
        if M.shape != (img.shape[0], *img.shape[2:]):
            raise ValueError(f"{nombre}: la máscara y la imagen no tienen el mismo tamaño")
        for t in range(len(M)):
            E = np.stack([ndi.label(ndi.binary_fill_holes(m), np.ones((3, 3)))[0] for m in M[t]])
            s = medir_secciones(E, {f"c{c + 1}": img[t, c] for c in range(img.shape[1])}, t=t)
            if len(s):
                s = s[s.area >= minimo].copy()
                s["seccion"] = s.groupby("z").cumcount() + 1
                k = np.sqrt(4 * s.area / (np.pi * s.A * s.B))
                s["A"], s["B"] = s.A * k, s.B * k
                for c in range(img.shape[1]):
                    s[f"media_c{c + 1}"] = s[f"suma_c{c + 1}"] / s.area
                partes.append(s[[c for c in s if not c.startswith(("senal_", "suma_"))]].assign(imagen=nombre))
        print(f"{nombre}: {sum(len(p) for p in partes if len(p) and p.imagen.iat[0] == nombre)} secciones", flush=True)
    if not partes:
        raise ValueError("no hay nada que medir: ninguna imagen tiene una máscara con objetos y el mismo nombre")
    d = pd.concat(partes, ignore_index=True)
    d["area"] = d.area.astype(int)
    d = d[["imagen", *(c for c in d if c != "imagen")]]
    d.round(4).to_csv(os.path.join(salida, "secciones.csv"), index=False)
    return f"{len(d)} secciones"
