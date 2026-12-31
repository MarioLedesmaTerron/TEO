"""Datos SINTÉTICOS para probar la app sin tener datos."""
import os
import numpy as np
import pandas as pd
from ..imagen.abrir import guardar


def _bola(n, radio, g):
    P = g.normal(size=(n, 3))
    return P / np.linalg.norm(P, axis=1, keepdims=True) * radio * g.random((n, 1)) ** (1 / 3)


def tabla(carpeta):
    """Time-lapse de 10 esferoides: el tratado crece más despacio."""
    g, partes = np.random.default_rng(0), []
    for k in range(10):
        cond, tasa = ("control", 0.10) if k < 5 else ("tratado", 0.05)
        for t in range(8):
            n = int(g.normal(220, 12) * np.exp((tasa + 0.004 * (k % 5)) * t))
            P = _bola(n, 45 * (n / 220) ** (1 / 3), g) * [1.15, 1, 0.85] + 100
            partes.append(pd.DataFrame(P, columns=list("xyz")).assign(esferoide=f"{cond}_{k % 5 + 1}", frame=t, tratamiento=cond,
                                                                      volumen=g.lognormal(6, 0.25, n), marcador=g.gamma(3, 30 if cond == "control" else 45, n)))
    ruta = os.path.join(carpeta, "sintetico_timelapse.csv")
    pd.concat(partes).round(3).to_csv(ruta, index=False)
    return {"fuente": "tabla", "ruta": ruta, "nombre": "Ejemplo sintético, time-lapse", "tipo": "timelapse", "objeto": "células", "x": "x", "y": "y", "z": "z", "volumen": "volumen",
            "muestra": "esferoide", "tiempo": "frame", "tiempo_factor": 0.5, "unidad_tiempo": "h", "condicion": "tratamiento", "referencia": "control",
            "grupos": [{"nombre": "positivas", "via": "valor", "de": "marcador", "min": 120}], "medidas": ["marcador"]}


def imagenes(carpeta):
    """8 volúmenes de dos canales: el tratado tiene más núcleos positivos en el segundo canal."""
    carpeta = os.path.join(carpeta, "sintetico_imagenes")
    os.makedirs(carpeta, exist_ok=True)
    g = np.random.default_rng(1)
    z, y, x = np.indices((9, 15, 15)) - np.array([4, 7, 7])[:, None, None, None]
    nucleo = np.clip(1.6 - np.sqrt((2 * z) ** 2 + y ** 2 + x ** 2) / 6, 0, 1)
    for k in range(8):
        cond, frac = ("control", 0.25) if k < 4 else ("tratado", 0.6)
        img = np.zeros((2, 40, 150, 150))
        for c in np.argwhere(np.ones((4, 8, 8))) * [9, 17, 17] + [6, 15, 15]:
            if (((c - [20, 75, 75]) / [18, 66, 66]) ** 2).sum() > 1:
                continue
            c = c + g.integers(-1, 2, 3)
            s = tuple(slice(a - b, a + b + 1) for a, b in zip(c, (4, 7, 7)))
            img[0][s] = np.maximum(img[0][s], nucleo * g.normal(180, 15))
            if g.random() < frac:
                img[1][s] = np.maximum(img[1][s], nucleo * g.normal(150, 15))
        img += g.normal(8, 3, img.shape)
        guardar(os.path.join(carpeta, f"{cond}_{k % 4 + 1}.tif"), np.clip(img, 0, 255).astype(np.uint8)[None], 0.65, 1.3)
    return {"fuente": "imagenes", "ruta": carpeta, "nombre": "Ejemplo sintético, imágenes", "tipo": "fijadas", "objeto": "núcleos", "escala": [0.65, 0.65, 1.3],
            "imagen": {"canal": 1, "metodo": "umbral", "radio": 6, "senales": [{"nombre": "marcador", "canal": 2, "umbral": 60}]},
            "condicion": "archivo", "condicion_extrae": "^([a-z]+)", "referencia": "control",
            "grupos": [{"nombre": "positivos", "via": "valor", "de": "ocupacion_marcador", "min": 0.5}], "medidas": []}
