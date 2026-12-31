"""Abrir, guardar, separar y juntar imágenes. Los ejes son siempre T, C, Z, Y, X."""
import os
import numpy as np
import tifffile
from ..funcion import Archivo, Carpeta, destino, funcion, imagenes, sin_extension


def leer(ruta, ejes=None, sin_cargar=False):
    """Lee un TIFF y lo devuelve como TCZYX. `ejes` manda si el archivo no los declara (p. ej. 'ZCYX').

    Una pila sin ejes declarados se toma como planos de Z, igual que hace Fiji. `sin_cargar` la deja en el disco, si el archivo lo permite.
    """
    with tifffile.TiffFile(ruta) as f:
        s = f.series[0]
        ax = (ejes or s.axes).upper().replace("S", "C")
        if not ejes and "Z" not in ax:
            ax = ax.replace("Q", "Z", 1).replace("I", "Z", 0 if "Q" in s.axes.upper() else 1)
        img = tifffile.memmap(ruta, mode="r") if sin_cargar and s.dataoffset is not None and not s.is_multifile else s.asarray()
        img = img.reshape(s.shape)
    if len(ax) != img.ndim or not set(ax) <= set("TCZYX") or len(set(ax)) != len(ax):
        raise ValueError(f"ejes '{ax}' no reconocidos para una imagen {img.shape}; indícalos con ejes=")
    for falta in [e for e in "TCZYX" if e not in ax]:
        img, ax = img[None], falta + ax
    return img.transpose([ax.index(e) for e in "TCZYX"])


def leer_escala(ruta):
    """(dxy, dz, dt, unidad) que guarda el TIFF de ImageJ; 1, 1, None y 'pixel' si no dice nada."""
    with tifffile.TiffFile(ruta) as t:
        ij, res = t.imagej_metadata or {}, t.pages[0].tags.get("XResolution")
        unidad = str(ij.get("unit", "pixel"))
        a, b = res.value if res else (0, 1)
        dxy = b / a if a and ij else 1.0
        return dxy, float(ij.get("spacing", 1.0)), ij.get("finterval"), "um" if unidad.lower() in ("um", "µm", "\\u00b5m", "micron", "microns") else unidad


def guardar(ruta, img, dxy=1.0, dz=1.0, dt=None, unidad="um", nombres=None):
    """TCZYX -> TIFF de ImageJ con su escala."""
    meta = {"axes": "TZCYX", "unit": unidad, "spacing": dz}
    if dt:
        meta["finterval"] = dt
    if nombres:
        meta["Labels"] = nombres
    img = np.ascontiguousarray(img.transpose(0, 2, 1, 3, 4), img.dtype.newbyteorder("="))
    tifffile.imwrite(ruta, img, imagej=True, resolution=(1 / dxy, 1 / dxy), metadata=meta)


@funcion("Abrir", archivo="Archivo", salida="Guardar en", canales="Nombres de los canales, en orden y con comas", desde="Primer tiempo")
def Abrir_separar(archivo: Archivo, salida: Carpeta, canales: str = "", desde: int = 1):
    """Un archivo por tiempo y canal: <nombre>_t001_<canal>.tif, y metadatos.csv con las dimensiones y la escala. Si se interrumpe, al repetirla sigue donde estaba."""
    img, (dxy, dz, dt, unidad), nombre = leer(archivo, sin_cargar=True), leer_escala(archivo), sin_extension(archivo)
    nt, nc, nz, h, w = img.shape
    C = [c.strip() for c in canales.split(",")] if canales.strip() else [f"c{c + 1}" for c in range(nc)]
    if len(C) != nc:
        raise ValueError(f"la imagen tiene {nc} canales y has dado {len(C)} nombres")
    os.makedirs(salida, exist_ok=True)
    f = os.path.join(salida, "metadatos.csv")
    nuevo = not os.path.exists(f)
    with open(f, "a", encoding="utf8", newline="\n") as g:
        if nuevo:
            g.write("nombre,ancho,alto,planos,canales,tiempos,bits,dx,dy,dz,unidad,dt\n")
        g.write(",".join(map(str, [nombre, w, h, nz, " ".join(C), nt, img.dtype.itemsize * 8, round(dxy, 4), round(dxy, 4), round(dz, 4), unidad, round(dt or 0, 4)])) + "\n")
    hechos = 0
    for t in range(max(desde, 1) - 1, nt):
        for c in range(nc):
            sale = os.path.join(salida, f"{nombre}_t{t + 1:03d}_{C[c]}.tif")
            if not os.path.exists(sale):
                guardar(sale, img[t:t + 1, c:c + 1], dxy, dz, None, unidad)
                hechos += 1
        print(f"tiempo {t + 1} de {nt}", flush=True)
    return f"{hechos} archivos nuevos en {salida}"


@funcion("Abrir", entrada="Carpeta de imágenes", salida="Guardar en", canales="Canales, en orden y con comas")
def Abrir_juntar(entrada: Carpeta, salida: Carpeta, canales: str = ""):
    """Junta <nombre>_<canal>.tif en una sola imagen con canales. Es lo contrario de Abrir_separar, tiempo a tiempo."""
    C = [c.strip() for c in canales.split(",") if c.strip()]
    if not 2 <= len(C) <= 7:
        raise ValueError("escribe entre 2 y 7 canales, separados por comas")
    lista = imagenes(entrada)
    destino(entrada, salida)
    hechas, fin = 0, f"_{C[0]}.tif"
    for f in lista:
        if not f.endswith(fin):
            continue
        nombre = f[:-len(fin)]
        rutas = [os.path.join(entrada, f"{nombre}_{c}.tif") for c in C]
        falta = [c for c, r in zip(C, rutas) if not os.path.exists(r)]
        if falta:
            print(f"Sin juntar {nombre}: falta el canal {falta[0]}", flush=True)
            continue
        I = [leer(r) for r in rutas]
        if len({(i.shape, i.dtype) for i in I}) > 1:
            print(f"Sin juntar {nombre}: los canales no coinciden en tamaño o en bits", flush=True)
            continue
        guardar(os.path.join(salida, nombre + ".tif"), np.concatenate(I, axis=1), *leer_escala(rutas[0]))
        hechas += 1
    return f"{hechas} imágenes"
