"""De la tabla a la imagen, y control visual de la segmentación."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from ..funcion import Archivo, Carpeta, destino, funcion, imagenes, sin_extension
from .abrir import guardar, leer, leer_escala
from .proyectar import proyecciones


def pintar(s, forma, valores):
    """Elipses de una tabla de secciones (t, z, x, y, A, B, angulo) -> TZYX en 16 bits. Donde dos se pisan, manda la última."""
    sal = np.zeros(forma, np.uint16)
    for t, z, x, y, A, B, ang, v in zip(s.t, s.z, s.x, s.y, s.A, s.B, np.radians(s.angulo), valores):
        r = A / 2
        ya, yb = max(int(np.floor(y - r)), 0), min(int(np.ceil(y + r)), forma[2] - 1) + 1
        xa, xb = max(int(np.floor(x - r)), 0), min(int(np.ceil(x + r)), forma[3] - 1) + 1
        dy, dx = np.ogrid[ya:yb, xa:xb]
        dy, dx = dy - y, dx - x
        c, n = np.cos(ang), np.sin(ang)
        sal[int(t), int(z), ya:yb, xa:xb][(2 * (dx * c + dy * n) / A) ** 2 + (2 * (dy * c - dx * n) / B) ** 2 <= 1] = v
    return sal


@funcion("Dibujar", entrada="Carpeta de imágenes", tabla="secciones.csv (de Medir)", salida="Guardar en", valor="Columna que da el color")
def Dibujar(entrada: Carpeta, tabla: Archivo, salida: Carpeta, valor: str = "seccion"):
    """Pinta cada sección de la tabla como una elipse, en una imagen del mismo tamaño que la original: para comparar lo medido con lo real."""
    d, lista = pd.read_csv(tabla), imagenes(entrada)
    faltan = [c for c in ("imagen", "t", "z", "x", "y", "A", "B", "angulo", valor) if c not in d]
    if faltan:
        raise ValueError(f"la tabla no tiene la columna {faltan[0]}")
    destino(entrada, salida)
    hechas = 0
    for f in lista:
        s = d[d.imagen.astype(str) == sin_extension(f)]
        if not len(s):
            print(f"Sin objetos en la tabla: {f}", flush=True)
            continue
        ruta = os.path.join(entrada, f)
        nt, _, nz, h, w = leer(ruta, sin_cargar=True).shape
        if s.t.max() >= nt or s.z.max() >= nz:
            raise ValueError(f"{f}: la tabla tiene planos o tiempos que la imagen no tiene")
        guardar(os.path.join(salida, sin_extension(f) + ".tif"), pintar(s, (nt, nz, h, w), np.clip(np.floor(s[valor] + 0.5), 0, 65535))[:, None], *leer_escala(ruta))
        hechas += 1
    return f"{hechas} imágenes"


def control(vol, etiquetas, ruta, dxy=1.0, dz=1.0):
    """Proyecciones XY y XZ y el plano con más núcleos con sus contornos."""
    z = int(np.argmax([len(np.unique(e)) for e in etiquetas]))
    xy, xz = proyecciones(vol, dxy, dz)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for a, im, tit in zip(ax, (xy, xz, vol[z]), ("Máximo XY", "Máximo XZ (escala real)", f"Plano {z}: contornos")):
        a.imshow(im, cmap="gray", vmax=np.percentile(im, 99.8) or None)
        a.set_title(tit, loc="left", fontsize=10)
        a.axis("off")
    E = etiquetas[z]
    borde = np.zeros(E.shape, bool)
    borde[:, 1:] |= E[:, 1:] != E[:, :-1]
    borde[1:] |= E[1:] != E[:-1]
    ax[2].imshow(np.ma.masked_where(~borde, borde), cmap=ListedColormap(["#f47230"]), interpolation="nearest")
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
