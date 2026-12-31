"""Medidas que solo existen porque hay tiempo: cambio respecto al propio inicio y contorno de cada instante."""
import contourpy
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, gaussian_filter


def respecto_al_inicio(instantes, medidas):
    """Cada muestra dividida por su propio primer instante (no por la media del grupo)."""
    d = instantes.sort_values(["muestra", "t"]).copy()
    for m in medidas:
        ini = d.groupby("muestra")[m].transform("first")
        d[m + "_rel"] = (d[m] / ini).where(ini > 0)
    return d


def fourier_cerrado(C, orden=10, puntos=80):
    """Contorno cerrado y suave con los primeros armónicos. Devuelve puntos y normales hacia fuera."""
    if np.allclose(C[0], C[-1]):
        C = C[:-1]
    # Mismo punto de partida y mismo sentido en todos los contornos: si no, los puntos no se corresponden.
    x, y = np.roll(C, -1, axis=0).T
    if (C[:, 0] * y - x * C[:, 1]).sum() < 0:
        C = C[::-1]
    c = C.mean(axis=0)
    C = np.roll(C, -np.argmin(np.abs(np.arctan2(*(C - c).T[::-1]))), axis=0)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1))]
    s = np.linspace(0, L[-1], 256, endpoint=False)
    z = np.interp(s, L, np.r_[C[:, 0], C[0, 0]]) + 1j * np.interp(s, L, np.r_[C[:, 1], C[0, 1]])
    k = np.fft.fftfreq(256, 1 / 256)
    F = np.fft.fft(z) / 256 * (np.abs(k) <= orden)
    E = np.exp(2j * np.pi * np.outer(np.arange(puntos) / puntos, k))
    p, d = E @ F, E @ (F * 2j * np.pi * k)
    nrm = -1j * d / np.maximum(np.abs(d), 1e-12)
    return np.c_[p.real, p.imag], np.c_[nrm.real, nrm.imag]


def contorno(x, y, paso, nivel=0.2, suavizado=1.0):
    """Borde exterior de la proyección, al `nivel` del máximo, con los huecos rellenos.

    Un nivel más alto (50 %) vale para la media de muchas muestras; en una sola, corta por las cavidades del tejido.
    La malla sigue al tejido: el paso (µm) es constante.
    """
    bx, by = (np.arange(v.min() - 4 * paso, v.max() + 5 * paso, paso) for v in (x, y))
    H = gaussian_filter(np.histogram2d(x, y, bins=[bx, by])[0], suavizado)
    corte = nivel * H.max()
    H = np.where(binary_fill_holes(H > corte) & (H <= corte), H.max(), H)
    lineas = contourpy.contour_generator((bx[:-1] + bx[1:]) / 2, (by[:-1] + by[1:]) / 2, H.T).lines(corte)
    L = max(lineas, key=lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    return L if len(L) >= 12 else None


def contornos(n, x="u", y="v", paso=None, nivel=0.2):
    """{(muestra, t): (puntos, normales)}. Sin `paso`, 1,5 veces la distancia mediana entre vecinos."""
    paso, r = paso or 1.5 * float(n.knn_um.median()), {}
    for llave, g in n.groupby(["muestra", "t"]):
        C = contorno(g[x].to_numpy(), g[y].to_numpy(), paso, nivel)
        if C is not None:
            r[llave] = fourier_cerrado(C)
    return r
