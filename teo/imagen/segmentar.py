"""Imagen -> objetos, plano a plano."""
import os
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from ..funcion import Carpeta, canal_de, destino, funcion, imagenes, sin_extension
from .abrir import guardar, leer, leer_escala
from .cuenca import separar


@funcion("Segmentar", entrada="Carpeta de imágenes, ya limpias", salida="Guardar en", canal="Canal de los objetos", umbral="Umbral: intensidad mayor que", rellenar="Rellenar agujeros")
def Segmentar(entrada: Carpeta, salida: Carpeta, canal: int = 1, umbral: int = 0, rellenar: bool = True):
    """Máscara de los objetos (todo lo que supera el umbral), con un corte de cuenca (Watershed) entre los que se tocan. Sale en 8 bits: 0 y 255."""
    lista = imagenes(entrada)
    destino(entrada, salida)
    for i, f in enumerate(lista, 1):
        ruta = os.path.join(entrada, f)
        img = leer(ruta)
        m = img[:, canal_de(img, canal, f)] > umbral
        sal = np.zeros(m.shape, np.uint8)
        for q in np.ndindex(m.shape[:2]):
            sal[q] = separar(ndi.binary_fill_holes(m[q]) if rellenar else m[q]) * 255
        guardar(os.path.join(salida, sin_extension(f) + ".tif"), sal[:, None], *leer_escala(ruta))
        print(f"{i} de {len(lista)}: {f}", flush=True)
    return f"{len(lista)} imágenes"


def segmentar_cellpose(vol, modelo=None, diametro=None, gpu=True):
    """Cellpose plano a plano, sin unir en Z. Requiere `pip install cellpose`."""
    try:
        from cellpose import models
    except ImportError as e:
        raise ValueError("Cellpose no está instalado en este entorno: `pip install cellpose`, o usa el método 'umbral'") from e
    red = models.CellposeModel(gpu=gpu, **({"pretrained_model": modelo} if modelo else {}))
    return np.stack([red.eval(p, diameter=diametro)[0] for p in vol])


def segmentar_umbral(vol, radio):
    """Umbral + distancia al borde, plano a plano. Sirve para objetos redondeados y bien contrastados; no sustituye a Cellpose.

    Cada píxel va al centro de su misma mancha que tiene más cerca, descontando el radio de cada centro.
    """
    sal = np.zeros(vol.shape, np.int32)
    for z, p in enumerate(vol.astype(float)):
        pos = p[p > 0]
        if not len(pos):
            continue
        m = p > (pos.mean() if pos.min() < pos.max() else 0)
        d = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        s = ndi.gaussian_filter(d, max(radio / 3, 0.5))
        marcas, n = ndi.label((s == ndi.maximum_filter(s, size=2 * int(np.ceil(radio)) + 1)) & (d > radio / 2), np.ones((3, 3)))
        if not n:
            continue
        manchas, nm = ndi.label(m)
        centros = np.array(ndi.center_of_mass(marcas > 0, marcas, range(1, n + 1)))
        r = ndi.maximum(d, marcas, range(1, n + 1))
        suya = ndi.maximum(manchas, marcas, range(1, n + 1)).astype(int)      # mancha de cada centro
        unico = np.zeros(nm + 1, int)
        unico[suya] = np.arange(1, n + 1)
        q = np.argwhere(m & (unico[manchas] > 0))
        mia = manchas[q[:, 0], q[:, 1]]
        k = min(n, 8)
        dist, cual = cKDTree(centros).query(q, k=k)
        dist, cual = dist.reshape(-1, k), cual.reshape(-1, k)
        coste = np.where(suya[cual] == mia[:, None], dist - r[cual], np.inf)
        mejor = coste.argmin(axis=1)
        fila = np.arange(len(q))
        sal[z][q[:, 0], q[:, 1]] = np.where(np.isfinite(coste[fila, mejor]), cual[fila, mejor] + 1, unico[mia])
    return sal
