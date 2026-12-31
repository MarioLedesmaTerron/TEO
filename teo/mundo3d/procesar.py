"""Secciones -> objetos 3D, y objetos -> sistema de coordenadas del propio tejido."""
import numpy as np
from ..tabla import leer_tabla


def leer_secciones(ruta, objeto, **nombres):
    """Tabla de secciones 2D ya unidas en 3D por otro programa (OSCAR, Cellpose, TrackMate...).

    objeto: columna con el objeto 3D de cada sección. nombres: las demás, p. ej. angulo="Angle", x="xc".
    """
    d = leer_tabla(ruta).rename(columns={objeto: "objeto", **{v: k for k, v in nombres.items()}})
    return d[d.objeto > 0]


def unir_por_solape(etiquetas, solape=0.5):
    """Etiquetas 2D por plano -> etiquetas 3D: enlaza secciones de planos seguidos que se prefieren mutuamente.

    `solape` se mide sobre la sección menor: así los casquetes finos de arriba y abajo no se separan de su objeto.

    Es la vía incorporada. Con núcleos apretados o saltos de plano grandes conviene un reconstructor dedicado.
    """
    sal, siguiente = np.zeros_like(etiquetas), 1
    for z, E in enumerate(etiquetas):
        ids, inv = np.unique(E, return_inverse=True)
        inv = inv.reshape(E.shape)
        nuevo = np.zeros(len(ids), sal.dtype)
        if z:
            antes, ia = np.unique(sal[z - 1], return_inverse=True)
            C = np.bincount(ia.ravel() * len(ids) + inv.ravel(), minlength=len(antes) * len(ids)).reshape(len(antes), len(ids)).astype(float)
            U = C.sum(1, keepdims=True) + C.sum(0, keepdims=True) - C
            J = np.where((antes[:, None] > 0) & (ids[None] > 0), C / U, 0)
            mejor = J.argmax(axis=0)
            cubre = C / np.minimum(C.sum(1, keepdims=True), C.sum(0, keepdims=True))
            j = np.arange(len(ids))
            ok = (J.max(axis=0) > 0) & (cubre[mejor, j] >= solape) & (J.argmax(axis=1)[mejor] == j)
            nuevo[ok] = antes[mejor[ok]]
        libres = (nuevo == 0) & (ids > 0)
        nuevo[libres] = np.arange(siguiente, siguiente + libres.sum())
        siguiente += int(libres.sum())
        sal[z] = nuevo[inv]
    return sal


def ejes_tejido(P):
    """Centro y ejes principales. El signo de cada eje va hacia la cola más larga de la distribución.

    Es una orientación reproducible, no anatómica: si hay una referencia biológica, manda ella.
    """
    c = P.mean(axis=0)
    _, V = np.linalg.eigh(np.cov((P - c).T))
    V = V[:, ::-1]
    s = np.sign((((P - c) @ V) ** 3).sum(axis=0))
    V = V * np.where(s == 0, 1, s)
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return c, V


def a_coordenadas(P, c, V):
    """u, v, w en µm desde el centro; rho, theta (acimut) y phi (polar) en grados."""
    Q = (P - c) @ V
    rho = np.linalg.norm(Q, axis=1)
    return {"u": Q[:, 0], "v": Q[:, 1], "w": Q[:, 2], "rho": rho, "theta": np.degrees(np.arctan2(Q[:, 1], Q[:, 0])),
            "phi": np.degrees(np.arccos(np.clip(Q[:, 2] / np.maximum(rho, 1e-9), -1, 1)))}
