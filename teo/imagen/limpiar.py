"""Limpiar: mismos filtros, contraste y fondo que Fiji, plano a plano. Trabaja en 8 o 16 bits, sin pasar a decimales."""
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
import numpy as np
from scipy import ndimage as ndi
from ..funcion import Carpeta, canal_de, destino, funcion, imagenes, sin_extension
from .abrir import guardar, leer, leer_escala


def disco(radio):
    """Vecindad circular de Fiji (RankFilters): algo mayor que el círculo exacto."""
    radio = 1.75 if 1.5 <= radio < 1.75 else 2.85 if 2.5 <= radio < 2.85 else radio
    r2 = int(radio * radio) + 1
    r = int(np.sqrt(r2 + 1e-10))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return y * y + x * x <= r2


def filtrar(p, radio, cual):
    """cual: median, minimum o maximum. Fuera de la imagen se repite el borde."""
    return getattr(ndi, cual + "_filter")(p, footprint=disco(radio), mode="nearest") if radio > 0 else p


def estirar(p, saturado):
    """Contraste: el `saturado` % de los píxeles, repartido entre los dos extremos, queda en 0 o en el máximo."""
    tope = np.iinfo(p.dtype).max
    h = np.bincount(p.ravel(), minlength=tope + 1)
    corte = int(p.size * saturado / 200)
    lo, hi = int(np.argmax(np.cumsum(h) > corte)), int(tope - np.argmax(np.cumsum(h[::-1]) > corte))
    if hi <= lo:
        return p
    v = np.arange(tope + 1, dtype=float)
    return np.where(v <= lo, 0, np.where(v >= hi, tope, (v - lo) / (hi - lo) * tope)).astype(p.dtype)[p]


def nivel(p, tipo):
    """Nivel del fondo contando solo los píxeles con señal. 'debil' es la media de los que quedan por debajo de la media."""
    h = np.bincount(p.ravel())
    v = np.arange(len(h), dtype=float)
    h[0] = 0
    if not h.sum():
        return 0.0
    if tipo == "mediana":
        return float(np.argmax(np.cumsum(h) > h.sum() / 2))
    m = (h * v).sum() / h.sum()
    if tipo == "debil":
        k = max(1, int(m)) + 1
        m = (h[:k] * v[:k]).sum() / h[:k].sum() if h[:k].sum() else 0.0
    return float(m)


def restar(p, v):
    v = int(np.floor(v + 0.5))
    return np.where(p > v, p - np.minimum(p, v).astype(p.dtype), 0).astype(p.dtype) if v > 0 else p


def limpiar(vol, mediana=3, apertura=0, saturado=0.1, fondo="media", tramos=0):
    """ZYX -> ZYX. Contraste y fondo cambian cada plano por separado: sirve para segmentar, no para comparar intensidades."""
    if vol.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"la imagen es {vol.dtype}: conviértela antes a 8 o 16 bits")

    def plano(p):
        p = filtrar(p, mediana, "median")
        p = filtrar(filtrar(p, apertura, "minimum"), apertura, "maximum")
        p = estirar(p, saturado) if saturado > 0 else p
        return restar(p, nivel(p, fondo)) if fondo != "nada" and not tramos else p
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as hilos:
        sal = np.stack(list(hilos.map(plano, vol)))
    for k in range(tramos if fondo != "nada" else 0):              # un nivel por tramo de Z, sacado de su proyección máxima
        a, b = k * len(sal) // tramos, (k + 1) * len(sal) // tramos
        if b > a:
            v = nivel(sal[a:b].max(axis=0), fondo)
            sal[a:b] = restar(sal[a:b], v)
    return sal


@funcion("Limpiar", entrada="Carpeta de imágenes", salida="Guardar en", canal="Canal que se limpia (0 = todos)", mediana="Mediana: radio", apertura="Apertura: radio",
         saturado="Contraste: % saturado", fondo="Fondo que se resta", tramos="Tramos de Z para el fondo (0 = cada plano el suyo)")
def Limpiar(entrada: Carpeta, salida: Carpeta, canal: int = 0, mediana: float = 3, apertura: float = 0, saturado: float = 0.1,
            fondo: Literal["media", "mediana", "debil", "nada"] = "media", tramos: int = 0):
    """Mediana, apertura (mínimo y máximo), contraste y fondo, plano a plano. Poner 0 o 'nada' quita ese paso. Sirve para segmentar, no para comparar intensidades."""
    lista = imagenes(entrada)
    destino(entrada, salida)
    for i, f in enumerate(lista, 1):
        ruta = os.path.join(entrada, f)
        img = leer(ruta).copy()
        cs = [canal_de(img, canal, f)] if canal else range(img.shape[1])
        for t in range(img.shape[0]):
            for c in cs:
                img[t, c] = limpiar(img[t, c], mediana, apertura, saturado, fondo, tramos)
        guardar(os.path.join(salida, sin_extension(f) + ".tif"), img, *leer_escala(ruta))
        print(f"{i} de {len(lista)}: {f}", flush=True)
    return f"{len(lista)} imágenes"


@funcion("Limpiar", entrada="Carpeta de imágenes", salida="Guardar en", canal="Canal que se corrige", otro="Canal que se resta", factor="Factor")
def Limpiar_restar_canal(entrada: Carpeta, salida: Carpeta, canal: int = 1, otro: int = 2, factor: float = 1):
    """Quita de un canal lo que otro deja en él: canal - factor × otro. Los demás canales no cambian."""
    if canal == otro:
        raise ValueError("los dos canales tienen que ser distintos")
    lista = imagenes(entrada)
    destino(entrada, salida)
    for f in lista:
        ruta = os.path.join(entrada, f)
        img = leer(ruta).copy()
        if img.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"{f} es {img.dtype}: conviértela antes a 8 o 16 bits")
        a, b = canal_de(img, canal, f), canal_de(img, otro, f)
        resta = np.minimum(np.floor(img[:, b] * float(factor) + 0.5), np.iinfo(img.dtype).max)
        img[:, a] = np.maximum(img[:, a] - resta, 0).astype(img.dtype)
        guardar(os.path.join(salida, sin_extension(f) + ".tif"), img, *leer_escala(ruta))
    return f"{len(lista)} imágenes"
