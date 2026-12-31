"""Recortar: por la señal o por una región dibujada a mano."""
import csv
import math
import os
import re
from typing import Literal
import numpy as np
from ..funcion import Archivo, Carpeta, destino, funcion, imagenes, sin_extension
from .abrir import guardar, leer, leer_escala


def recortar(img, umbral=0, margen=0, canal=0):
    """Recorta por las proyecciones XY y XZ del canal de referencia. El recorte es común a todos los tiempos."""
    m = img[:, canal].max(axis=0) > umbral
    if not m.any():
        return img, (slice(None),) * 3
    caja = []
    for eje in range(3):
        i = np.flatnonzero(m.any(axis=tuple(e for e in range(3) if e != eje)))
        caja.append(slice(max(i[0] - margen, 0), min(i[-1] + 1 + margen, m.shape[eje])))
    return img[(slice(None), slice(None), *caja)], tuple(caja)


def dentro(xs, ys, alto, ancho):
    """Máscara de un polígono de vértices enteros, con el mismo criterio de borde que Fiji."""
    m = np.zeros((alto, ancho), bool)
    lados = [(a, b, c, d) if b < d else (c, d, a, b) for a, b, c, d in zip(xs, ys, [*xs[1:], xs[0]], [*ys[1:], ys[0]]) if b != d]
    for y in range(max(min(ys), 0), min(max(ys), alto)):
        cruces = sorted(x1 + (y - y1 + 0.5) * (x2 - x1) / (y2 - y1) + 1e-8 for x1, y1, x2, y2 in lados if y1 <= y < y2)
        for a, b in zip(cruces[::2], cruces[1::2]):
            m[y, min(max(math.floor(a + 0.5), 0), ancho):min(max(math.floor(b + 0.5), 0), ancho)] = True
    return m


def leer_regiones(ruta):
    """regiones.csv -> [(imagen, vista, borrar, xs, ys)]"""
    R = []
    with open(ruta, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = [math.floor(float(v) + 0.5) for v in r["puntos"].split()]
            R.append((r["imagen"], r["vista"], r["borrar"], p[::2], p[1::2]))
    return R


def region_de(R, nombre, vista):
    """La región más específica cuyo nombre es el principio del de la imagen (img_t1 no vale para img_t10)."""
    v = [r for r in R if r[1] == vista and nombre.startswith(r[0]) and not re.match(r"[A-Za-z0-9]", nombre[len(r[0]):])]
    return max(v, key=lambda r: len(r[0]), default=None)


def clave(nombre, contiene):
    """Nombre con el que se guarda una región: sin el sufijo del canal, para que valga en todos."""
    s = contiene.replace(".tif", "")
    return nombre[:-len(s)] if s and nombre.endswith(s) else nombre


def apuntar_region(salida, imagen, vista, borrar, puntos):
    """Guarda o cambia la región de una imagen en regiones.csv. puntos: [[x, y], ...]"""
    if vista not in ("XY", "XZ") or borrar not in ("fuera", "dentro") or "," in imagen or len(puntos) < 3:
        raise ValueError("la región necesita al menos tres puntos, una vista (XY o XZ) y qué se borra (fuera o dentro)")
    os.makedirs(salida, exist_ok=True)
    f, filas = os.path.join(salida, "regiones.csv"), []
    if os.path.exists(f):
        with open(f, encoding="utf-8-sig") as g:
            filas = [x for x in g.read().splitlines()[1:] if x and x.split(",")[:2] != [imagen, vista]]
    filas.append(",".join([imagen, vista, borrar, " ".join(str(math.floor(float(v) + 0.5)) for p in puntos for v in p)]))
    with open(f, "w", encoding="utf8", newline="\n") as g:
        g.write("\n".join(["imagen,vista,borrar,puntos", *filas]) + "\n")
    return f


@funcion("Recortar", entrada="Carpeta de imágenes", salida="Guardar regiones.csv en", contiene="Dibujar solo en las que contienen (p. ej. _nucleos)", canal="Canal",
         vistas="Dibujar en", borrar="Borrar lo que queda")
def Recortar_dibujar(entrada: Carpeta, salida: Carpeta, contiene: str = "", canal: int = 1, vistas: Literal["XY y XZ", "XY", "XZ"] = "XY y XZ", borrar: Literal["fuera", "dentro"] = "fuera"):
    """Dibuja a mano la región de cada imagen, en XY y/o en XZ. No toca las imágenes: guarda las regiones en regiones.csv."""
    raise ValueError("esta función necesita el ratón: ábrela en la app o en Fiji")


@funcion("Recortar", entrada="Carpeta de imágenes", regiones="regiones.csv", salida="Guardar en", comun="Misma caja para toda la carpeta (series temporales)", margen="Margen (píxeles)")
def Recortar_aplicar(entrada: Carpeta, regiones: Archivo, salida: Carpeta, comun: bool = True, margen: int = 0):
    """Aplica regiones.csv a una carpeta: borra lo que sobra y recorta a la caja. Guarda cajas.csv para poder volver a las coordenadas originales.

    Una región vale para todas las imágenes cuyo nombre empieza por ella, es decir, para todos los canales del mismo tiempo.
    """
    R, lista, plan, sin = leer_regiones(regiones), imagenes(entrada), [], 0
    destino(entrada, salida)
    for f in lista:
        nombre = sin_extension(f)
        r = [region_de(R, nombre, v) for v in ("XY", "XZ")]
        if r == [None, None]:
            print(f"Sin región: {f}", flush=True)
            sin += 1
            continue
        forma = leer(os.path.join(entrada, f), sin_cargar=True).shape[:1:-1]          # x, y, z
        lo, hi = [0, 0, 0], list(forma)
        for reg, ejes in zip(r, ((0, 1), (0, 2))):
            if reg and reg[2] == "fuera":
                for e, v in zip(ejes, reg[3:]):
                    lo[e], hi[e] = max(lo[e], min(v)), min(hi[e], max(v))
        if any(b <= a for a, b in zip(lo, hi)):
            raise ValueError(f"la región de {nombre} queda fuera de la imagen")
        plan.append((f, nombre, r, lo, hi))
    if comun and plan:
        lo, hi = [min(p[3][e] for p in plan) for e in range(3)], [max(p[4][e] for p in plan) for e in range(3)]
        plan = [(*p[:3], lo, hi) for p in plan]
    cajas = ["imagen,x,y,z,ancho,alto,planos"]
    for f, nombre, r, lo, hi in plan:
        ruta = os.path.join(entrada, f)
        img = leer(ruta).copy()
        forma = img.shape[:1:-1]
        for reg, mascara in ((r[0], lambda m: m[None, None, None]), (r[1], lambda m: m[None, None, :, None])):
            if reg:
                m = dentro(*reg[3:], forma[1] if reg is r[0] else forma[2], forma[0])
                img *= mascara(m if reg[2] == "fuera" else ~m)
        a = [max(0, lo[e] - margen * (e < 2)) for e in range(3)]
        b = [min(forma[e], hi[e] + margen * (e < 2)) for e in range(3)]
        guardar(os.path.join(salida, nombre + ".tif"), img[:, :, a[2]:b[2], a[1]:b[1], a[0]:b[0]], *leer_escala(ruta))
        cajas.append(",".join(map(str, [nombre, *a, *(q - p for p, q in zip(a, b))])))
        print(f"{len(cajas) - 1} de {len(plan)}: {nombre}", flush=True)
    with open(os.path.join(salida, "cajas.csv"), "w", encoding="utf8", newline="\n") as g:
        g.write("\n".join(cajas) + "\n")
    return f"{len(plan)} imágenes recortadas, {sin} sin región"
