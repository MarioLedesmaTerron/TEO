"""Tejidos sintéticos: células -> imagen de microscopio -> errores. Se sabe dónde está cada núcleo, porque se ha puesto ahí.

Los usan los dos cuadernos de `data/`. Todo sale de un generador aleatorio `g`: con la misma semilla, los mismos datos.
Las posiciones van en micras y en orden x, y, z; las imágenes, en TCZYX, como en el resto de TEO.
"""
import os
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from .imagen.abrir import guardar

VOL_CELULA = 1400.0            # µm³
SEMIEJES = (5.4, 4.6, 4.2)     # µm: dos en el plano del epitelio y uno hacia fuera


# ---------------------------------------------------------------- 1. El tejido

@dataclass
class Forma:
    """Quiste hueco: una pared de grosor `pared` alrededor de una luz, con bultos y una zona más gruesa."""
    R: float
    pared: float
    bultos: np.ndarray         # direcciones (k, 3)
    altura: np.ndarray         # cuánto sale cada bulto, en fracción del radio
    gruesa: np.ndarray         # dirección de la zona gruesa
    extra: float               # grosor añadido ahí, en veces la pared

    def radios(self, u):
        """Radio interior y exterior en cada dirección u."""
        fuera = self.R * (1 + (np.clip(u @ self.bultos.T, 0, 1) ** 3) @ self.altura)
        grosor = self.pared * (1 + self.extra * np.clip(u @ self.gruesa, 0, 1) ** 4)
        return np.maximum(fuera - grosor, 0), fuera

    def girar(self, Q):
        return replace(self, bultos=self.bultos @ Q.T, gruesa=Q @ self.gruesa)


def unitarios(n, g):
    v = g.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def forma_nueva(g, pared=12.0, extra=1.2, bultos=0.2):
    return Forma(30.0, pared, unitarios(4, g), g.uniform(-bultos, 2 * bultos, 4), unitarios(1, g)[0], extra)


def ajustar(forma, n):
    """El radio con el que caben n células en la pared."""
    u = unitarios(4000, np.random.default_rng(0))
    a, b = 5.0, 400.0
    for _ in range(40):
        f = replace(forma, R=(a + b) / 2)
        dentro, fuera = f.radios(u)
        a, b = (a, f.R) if 4 * np.pi / 3 * (fuera ** 3 - dentro ** 3).mean() > n * VOL_CELULA else (f.R, b)
    return f


def colocar(forma, P, pasos=60):
    """Empuja los centros que están demasiado cerca, sin salirse de la pared."""
    d0 = 1.12 * VOL_CELULA ** (1 / 3)
    for _ in range(pasos):
        d, i = cKDTree(P).query(P, k=min(9, len(P)))
        v = P[:, None] - P[i[:, 1:]]
        P = P + 0.3 * (np.clip(d0 - d[:, 1:], 0, None)[..., None] * v / np.maximum(d[:, 1:], 1e-6)[..., None]).sum(axis=1)
        r = np.linalg.norm(P, axis=1, keepdims=True)
        u = P / np.maximum(r, 1e-9)
        dentro, fuera = forma.radios(u)
        lo, hi = dentro + 5, fuera - 5
        medio = (dentro + fuera) / 2
        P = u * np.clip(r[:, 0], np.minimum(lo, medio), np.maximum(hi, medio))[:, None]
    return P


def tejido(forma, n, g):
    """n células repartidas por la pared."""
    u = unitarios(n, g)
    dentro, fuera = forma.radios(u)
    return colocar(forma, u * (dentro + (fuera - dentro) * g.random(n))[:, None])


def nucleos(P, g):
    """Tamaño, orientación y brillo de cada núcleo. El eje corto mira hacia fuera, con algo de desorden."""
    n = len(P)
    w = P / np.linalg.norm(P, axis=1, keepdims=True) + g.normal(0, 0.25, (n, 3))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    a = np.cross(w, unitarios(n, g))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return {"ejes": np.stack([a, np.cross(w, a), w], axis=1), "semi": np.array(SEMIEJES) * g.lognormal(0, 0.10, (n, 3)),
            "brillo": g.lognormal(0, 0.25, n), "fase": g.uniform(0, 2 * np.pi, (n, 2))}


# ---------------------------------------------------------------- 2. Las células, pintadas en una rejilla

def pintar(forma, P, nuc, origen, campo, dxy, dz, g):
    """Rejilla con Z más fina que la imagen. Devuelve de quién es cada punto (celula, nucleo; 0 = de nadie), la membrana, la cromatina y el paso en Z.

    Cada célula es la zona más cercana a su centro que a los demás; su núcleo es un elipsoide irregular que no sale de ella. Por eso
    dos núcleos nunca se pisan y la máscara es exacta.
    """
    fino = int(np.ceil(dz / 1.25))
    nz, h, w = campo
    forma_f = ((nz - 1) * fino + 1, h, w)
    celula, nucleo = np.zeros(forma_f, np.int32), np.zeros(forma_f, np.int32)
    membrana = np.zeros(forma_f, np.float32)
    arbol = cKDTree(P)
    y, x = np.mgrid[:h, :w] * dxy
    for k in range(forma_f[0]):
        X = np.stack([x + origen[0], y + origen[1], np.full_like(x, k * dz / fino + origen[2])], axis=-1).reshape(-1, 3)
        r = np.linalg.norm(X, axis=1)
        dentro, fuera = forma.radios(X / np.maximum(r, 1e-9)[:, None])
        q = np.flatnonzero((r > dentro - 1.5) & (r < fuera + 1.5))
        if not len(q):
            continue
        X, r, dentro, fuera = X[q], r[q], dentro[q], fuera[q]
        d, i = arbol.query(X, k=2)
        borde = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(P[i[:, 0]] - P[i[:, 1]], axis=1))      # µm hasta la célula vecina
        c = i[:, 0]
        pared = (r > dentro) & (r < fuera)
        e = np.einsum("nij,nj->ni", nuc["ejes"][c], X - P[c]) / nuc["semi"][c]
        ondas = 1 + 0.07 * np.sin(3 * e[:, 0] + nuc["fase"][c, 0]) + 0.07 * np.sin(3 * e[:, 1] + nuc["fase"][c, 1])
        es = pared & (np.linalg.norm(e, axis=1) * ondas < 1) & (borde > 0.5)
        celula[k].flat[q] = np.where(pared, c + 1, 0)
        nucleo[k].flat[q] = np.where(es, c + 1, 0)
        membrana[k].flat[q] = np.maximum(np.where(pared, np.exp(-(borde / 0.6) ** 2), 0), np.exp(-(np.minimum(abs(r - dentro), abs(r - fuera)) / 0.6) ** 2))
    grano = ndi.gaussian_filter(g.normal(size=forma_f).astype(np.float32), (0.8 / (dz / fino), 0.8 / dxy, 0.8 / dxy))
    return {"celula": celula, "nucleo": nucleo, "membrana": membrana, "cromatina": np.clip(1 + 0.25 * grano / grano.std(), 0.2, 2), "fino": fino}


def bola(vol, centro, radio, valor, dxy, dzf):
    """Suma a `vol` una bola borrosa; centro en µm desde la esquina de la imagen."""
    z, y, x = np.ogrid[tuple(slice(n) for n in vol.shape)]
    d2 = ((x * dxy - centro[0]) ** 2 + (y * dxy - centro[1]) ** 2 + (z * dzf - centro[2]) ** 2) / radio ** 2
    vol += (valor * np.exp(-d2 ** 2)).astype(vol.dtype)


# ---------------------------------------------------------------- 3. El microscopio y sus defectos

@dataclass
class Microscopio:
    dxy: float
    dz: float
    borroso: tuple             # µm, en XY y en Z
    caida: float               # µm en los que la señal baja a 1/e al entrar en la muestra
    ganancia: tuple            # cuentas por fotón, en cada canal
    fondo: float               # cuentas sin luz
    lectura: float             # desviación del ruido de lectura, en cuentas
    tope: int                  # a partir de aquí satura
    oscuros: float = 0.02      # fotones por píxel sin señal
    niebla: float = 0.12       # luz de fuera de foco
    sangrado: tuple = ()       # (de, a, fracción), canales contados desde 1
    cuadrantes: float = 0.0    # diferencia entre los cuatro trozos del sensor, y entre filas y columnas, en cuentas


CONFOCAL = Microscopio(0.65, 2.5, (0.25, 1.0), 32, (25, 60, 35), 0, 0, 4095, sangrado=((1, 2, 0.006),))
CAMARA = Microscopio(0.62, 4.9, (0.35, 1.8), 45, (2, 2, 2), 108, 5.8, 65535, oscuros=0.5, sangrado=((3, 1, 0.05),), cuadrantes=1.0)

FALLOS = {
    "plano_perdido": "un plano sin señal",
    "plano_movido": "un plano desplazado en XY",
    "saturada": "ganancia triple: las zonas brillantes llegan al tope",
    "sombra": "una banda oscura cruza la imagen",
    "cortada": "parte del tejido queda fuera del campo",
    "desenfocada": "tres veces más borrosa",
    "salto": "la muestra se mueve de golpe",
}


def fotografiar(canales, m, fino, g, fallos=(), brillo=1.0):
    """Canales ideales, en fotones y con Z fina -> imagen CZYX con cuentas. Devuelve también lo que ha pasado en cada fallo."""
    mal = 3 if "desenfocada" in fallos else 1
    s = (m.borroso[1] * mal / (m.dz / fino), m.borroso[0] * mal / m.dxy, m.borroso[0] * mal / m.dxy)
    luz = []
    for c in canales:
        nitida = ndi.gaussian_filter(c.astype(np.float32), s)
        luz.append(((1 - m.niebla) * nitida + m.niebla * ndi.gaussian_filter(nitida, (4 / (m.dz / fino), 5 / m.dxy, 5 / m.dxy)))[::fino])
    luz = np.stack(luz) * brillo
    nc, nz, h, w = luz.shape
    hay = np.flatnonzero(luz.max(axis=(0, 2, 3)) > 0.05 * luz.max())
    luz *= np.exp(-np.maximum(np.arange(nz) - hay[0], 0) * m.dz / m.caida)[None, :, None, None]
    limpia = luz.copy()
    for de, a, f in m.sangrado:
        luz[a - 1] += f * limpia[de - 1]
    pasado, plano = {}, int(g.integers(hay[0] + len(hay) // 4, hay[0] + max(len(hay) // 2, len(hay) // 4 + 1)))
    if "sombra" in fallos:
        y, x = np.mgrid[:h, :w]
        a, c = g.uniform(0, np.pi), g.uniform(-0.15, 0.15) * w
        luz *= 1 - 0.7 * np.exp(-((((x - w / 2) * np.cos(a) + (y - h / 2) * np.sin(a)) - c) / (0.08 * w)) ** 2)
        pasado["sombra"] = f"banda a {np.degrees(a):.0f} grados"
    if "plano_perdido" in fallos:
        luz[:, plano] = 0
        pasado["plano_perdido"] = f"z={plano}"
    if "plano_movido" in fallos:
        dy, dx = (int(v) for v in g.choice([-1, 1], 2) * g.integers(4, 8, 2))
        luz[:, plano] = ndi.shift(luz[:, plano], (0, dy, dx), order=0)
        pasado["plano_movido"] = f"z={plano} dy={dy} dx={dx}"
    if "saturada" in fallos:
        luz *= 3
    I = np.reshape(m.ganancia, (-1, 1, 1, 1)) * g.poisson(luz + m.oscuros) + m.fondo + g.normal(0, m.lectura, luz.shape)
    if m.cuadrantes:
        trozo = g.normal(0, m.cuadrantes, (nc, 1, 2, 2)).repeat(h - h // 2, axis=2)[:, :, :h].repeat(w - w // 2, axis=3)[..., :w]
        I += trozo + g.normal(0, m.cuadrantes, (nc, 1, h, 1)) + g.normal(0, m.cuadrantes, (nc, 1, 1, w))
    I = np.clip(np.rint(I), 0, m.tope).astype(np.uint16)
    if "saturada" in fallos:
        pasado["saturada"] = "píxeles en el tope por canal: " + ", ".join(f"{100 * (c == m.tope).mean():.1f} %" for c in I)
    if "desenfocada" in fallos:
        pasado["desenfocada"] = "toda la imagen"
    return I, pasado


def mover_mascara(E, pasado):
    """La máscara sigue a lo que se ve: si un plano sale desplazado, la suya también."""
    if "plano_movido" in pasado:
        z, dy, dx = (int(v.split("=")[1]) for v in pasado["plano_movido"].split())
        E[z] = ndi.shift(E[z], (dy, dx), order=0)
    return E


def _tabla(P, origen, L, ids, m, fino, **mas):
    vol = np.bincount(L["nucleo"].ravel(), minlength=len(P) + 1)[1:] * m.dxy ** 2 * m.dz / fino
    t = pd.DataFrame({"id": ids, "x": P[:, 0] - origen[0], "y": P[:, 1] - origen[1], "z": P[:, 2] - origen[2], "volumen": vol, **mas})
    return t[t.volumen > 0].round(3)


# ---------------------------------------------------------------- 4. Una muestra fijada

def fijada(g, n, positivas, fallos=(), brillo=1.0, m=CONFOCAL):
    """Canales: 1 núcleos, 2 marcador nuclear débil, 3 membranas. -> imagen TCZYX, máscara ZYX con el id de cada núcleo, tabla de núcleos, fallos."""
    forma = ajustar(forma_nueva(g), n)
    P = tejido(forma, n, g)
    nuc = nucleos(P, g)
    es = g.random(n) < positivas
    lo, hi = P.min(axis=0) - 14, P.max(axis=0) + 14
    if "cortada" in fallos:
        lo[0] += 0.3 * (hi[0] - lo[0])
    campo = tuple(int(np.ceil(v)) for v in ((hi - lo) / [m.dxy, m.dxy, m.dz])[::-1])
    L = pintar(forma, P, nuc, lo, campo, m.dxy, m.dz, g)
    de = lambda v, donde: np.r_[0, v][L[donde]]
    canales = [95 * de(nuc["brillo"], "nucleo") * L["cromatina"],
               4 * de(np.where(es, g.lognormal(0, 0.3, n), 0.06), "nucleo") + 0.25 * (L["celula"] > 0),
               70 * L["membrana"] * de(g.lognormal(0, 0.35, n), "celula") + 35 * L["membrana"] * (L["celula"] == 0) + 3 * (L["celula"] > 0)]
    dzf = m.dz / L["fino"]
    for _ in range(g.integers(2, 6)):                       # restos dentro de la luz
        c = unitarios(1, g)[0] * forma.R * 0.4 * g.random() - lo
        for k, v in enumerate((14, 3, 14)):
            bola(canales[k], c, g.uniform(1.5, 3), v, m.dxy, dzf)
    I, pasado = fotografiar(canales, m, L["fino"], g, fallos, brillo)
    if "cortada" in fallos:
        pasado["cortada"] = "falta un 30 % del ancho por la izquierda"
    E = mover_mascara(L["nucleo"][::L["fino"]].astype(np.uint16), pasado)
    return I[None], E, _tabla(P, lo, L, np.arange(1, n + 1), m, L["fino"], positivo=es), pasado


# ---------------------------------------------------------------- 5. Una serie de tiempo

def giro(eje, grados):
    a = np.radians(grados)
    K = np.array([[0, -eje[2], eje[1]], [eje[2], 0, -eje[0]], [-eje[1], eje[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def serie(g, n, instantes, divide, muere, fallos={}, blanqueo=0.03, deriva=1.0, m=CAMARA):
    """Canales: 1 células muertas, 2 membranas, 3 núcleos. -> imagen TCZYX, máscara TZYX, tabla de núcleos por instante, fallos por instante.

    divide y muere: probabilidad de cada célula entre un instante y el siguiente. fallos: {instante: [nombres]}, contando desde 0.
    La máscara lleva el mismo id a lo largo del tiempo; al dividirse, las dos hijas estrenan id y guardan el de la madre.
    """
    forma = ajustar(forma_nueva(g, extra=0.3, bultos=0.1), n)
    P, ids, madre, tinte = tejido(forma, n, g), np.arange(1, n + 1), np.zeros(n, int), g.lognormal(0, 0.45, n)
    eje, siguiente, restos, pasos = unitarios(1, g)[0], n + 1, [], []
    for t in range(instantes):                              # primero la historia; después las fotos, con un campo en el que quepa todo
        if t:
            u = g.random(len(P))
            mueren, parten = u < muere, (u >= muere) & (u < muere + divide)
            restos = [(p, v * 0.55) for p, v in restos if v > 0.15] + [(p * 0.45, 1.0) for p in P[mueren]]
            hijas = np.repeat(np.flatnonzero(parten), 2)
            sigue = ~mueren & ~parten
            lado = np.cross(P[parten], unitarios(int(parten.sum()), g))
            lado = (lado / np.maximum(np.linalg.norm(lado, axis=1, keepdims=True), 1e-9)).repeat(2, axis=0) * np.tile([1, -1], len(hijas) // 2)[:, None]
            P = np.r_[P[sigue], P[hijas] + 4 * lado]
            madre, tinte = np.r_[madre[sigue], ids[hijas]], np.r_[tinte[sigue], tinte[hijas]]
            ids = np.r_[ids[sigue], np.arange(siguiente, siguiente + len(hijas))]
            siguiente += len(hijas)
            Q = giro(eje, g.normal(6, 2))
            forma = ajustar(forma.girar(Q), len(P))
            P = colocar(forma, P @ Q.T, 25)
            restos = [(Q @ p, v) for p, v in restos]
        pasos.append((forma, P, ids, madre, tinte, list(restos)))
    mueve = np.cumsum(np.r_[np.zeros((1, 3)), g.normal(0, deriva, (instantes - 1, 3))], axis=0)
    for t, f in fallos.items():
        if "salto" in f:
            mueve[t:] += np.r_[g.choice([-1, 1], 2) * g.uniform(6, 9, 2), 0]
    lo = np.min([p[1].min(axis=0) + d for p, d in zip(pasos, mueve)], axis=0) - 13
    hi = np.max([p[1].max(axis=0) + d for p, d in zip(pasos, mueve)], axis=0) + 13
    campo = tuple(int(np.ceil(v)) for v in ((hi - lo) / [m.dxy, m.dxy, m.dz])[::-1])
    I, E, T, F = [], [], [], {}
    for t, (forma, P, ids, madre, tinte, restos) in enumerate(pasos):
        o = lo - mueve[t]
        L = pintar(forma, P, nucleos(P, g), o, campo, m.dxy, m.dz, g)
        de = lambda v, donde: np.r_[0, v][L[donde]]
        canales = [1.0 * (L["celula"] > 0),
                   190 * L["membrana"] + 14 * (L["celula"] > 0),
                   55 * de(tinte, "nucleo") * L["cromatina"] + 2 * (L["celula"] > 0)]
        for p, v in restos:
            for k, luz in enumerate((90, 30, 90)):
                bola(canales[k], p - o, 3, luz * v, m.dxy, m.dz / L["fino"])
        i, pasado = fotografiar(canales, m, L["fino"], g, fallos.get(t, ()), (1 - blanqueo) ** t)
        if "salto" in fallos.get(t, ()):
            pasado["salto"] = f"{np.linalg.norm(mueve[t] - mueve[t - 1]):.1f} µm"
        I.append(i)
        E.append(mover_mascara(np.r_[0, ids][L["nucleo"][::L["fino"]]].astype(np.uint16), pasado))
        T.append(_tabla(P, o, L, ids, m, L["fino"], madre=madre).assign(t=t, movido_x=mueve[t, 0], movido_y=mueve[t, 1], movido_z=mueve[t, 2], muertas=len(restos)).round(3))
        if pasado:
            F[t] = pasado
    return np.stack(I), np.stack(E), pd.concat(T, ignore_index=True), F


# ---------------------------------------------------------------- 6. Errores de segmentación

ERRORES = {"fusion": 0.05, "particion": 0.05, "perdida": 0.05, "contorno": 0.30, "falsa": 0.03}      # probabilidad por sección; falsa: por cada sección real


def estropear(E, g, errores=ERRORES):
    """Máscara 3D correcta (ZYX) -> la que daría un segmentador 2D que se equivoca, y la verdad de cada sección.

    La máscara nueva lleva etiquetas por plano (1, 2, 3... en cada z), que no dicen nada de la identidad 3D. La tabla sí: z, etiqueta, true_ids
    (varios, con ';', si es una fusión; vacío si es falsa) y error. Las perdidas salen con etiqueta 0.
    """
    p = {**dict.fromkeys(ERRORES, 0), **errores}
    sal, filas, disco = np.zeros_like(E), [], ndi.generate_binary_structure(2, 1)
    for z, plano in enumerate(E):
        ids = [int(i) for i in np.unique(plano) if i]
        if not ids:
            continue
        trozos, usados = [], set()
        for i in g.permutation(ids).tolist():
            if i in usados:
                continue
            usados.add(i)
            M, u = plano == i, g.random()
            if u < p["perdida"]:
                filas.append((z, 0, str(i), "perdida"))
                continue
            if u < p["perdida"] + p["fusion"]:
                cerca = [int(j) for j in np.unique(plano[ndi.binary_dilation(M, disco, 4)]) if j and j not in usados]
                if cerca:
                    j = cerca[g.integers(len(cerca))]
                    usados.add(j)
                    dos = M | (plano == j)
                    junta = np.pad(ndi.binary_closing(np.pad(dos, 6), disco, 5)[6:-6, 6:-6], 0) & ((plano == 0) | dos)
                    trozos.append((junta, f"{i};{j}", "fusion"))
                    continue
            elif u < p["perdida"] + p["fusion"] + p["particion"] and M.sum() >= 30:
                q = np.argwhere(M)
                v = q - q.mean(axis=0)
                largo = v @ np.linalg.eigh(np.cov(v.T))[1][:, 1]
                corte = largo > g.normal(0, 0.3) * largo.std()
                if 8 < corte.sum() < len(q) - 8:
                    for lado in (corte, ~corte):
                        A = np.zeros_like(M)
                        A[tuple(q[lado].T)] = True
                        trozos.append((A, str(i), "particion"))
                    continue
            if g.random() < p["contorno"]:
                N = ndi.binary_dilation(M, disco) & ((plano == 0) | M) if g.random() < 0.5 else ndi.binary_erosion(M, disco)
                if N.any():
                    trozos.append((N, str(i), "contorno"))
                    continue
            trozos.append((M, str(i), ""))
        for _ in range(g.poisson(p["falsa"] * len(ids))):
            c, r = g.random(2) * plano.shape, g.uniform(2, 6)
            y, x = np.ogrid[:plano.shape[0], :plano.shape[1]]
            A = ((y - c[0]) ** 2 + (x - c[1]) ** 2 <= r * r) & (plano == 0)
            if A.any():
                trozos.append((A, "", "falsa"))
        n = 0
        for A, quien, error in trozos:
            A = A & (sal[z] == 0)
            if A.any():
                n += 1
                sal[z][A] = n
                filas.append((z, n, quien, error))
    return sal, pd.DataFrame(filas, columns=["z", "etiqueta", "true_ids", "error"])


# ---------------------------------------------------------------- 7. Puntuar una segmentación, y guardar

def puntuar(S, E, minimo=0.5):
    """Compara plano a plano una segmentación con la verdad. Acierto = la sección y la verdadera comparten más de `minimo` de su unión."""
    ac = ns = ne = 0
    for s, e in zip(S.reshape(-1, *S.shape[-2:]), E.reshape(-1, *E.shape[-2:])):
        a, i = np.unique(s, return_inverse=True)
        b, j = np.unique(e, return_inverse=True)
        C = np.bincount(i.ravel() * len(b) + j.ravel(), minlength=len(a) * len(b)).reshape(len(a), len(b)).astype(float)
        U = C.sum(1, keepdims=True) + C.sum(0, keepdims=True) - C
        ac += int(((C / U)[a > 0][:, b > 0] > minimo).sum())
        ns, ne = ns + int((a > 0).sum()), ne + int((b > 0).sum())
    return {"verdaderas": ne, "detectadas": ns, "aciertos": ac, "recuperadas": ac / max(ne, 1), "correctas": ac / max(ns, 1), "F1": 2 * ac / max(ns + ne, 1)}


def guardar_muestra(carpeta, nombre, I, E, g, m, dt=None, errores=ERRORES):
    """Escribe imagenes/, mascaras/ y mascaras_con_errores/ con el mismo nombre. Devuelve la verdad de cada sección estropeada."""
    for d in ("imagenes", "mascaras", "mascaras_con_errores"):
        os.makedirs(os.path.join(carpeta, d), exist_ok=True)
    E = E if E.ndim == 4 else E[None]
    mal = [estropear(e, g, errores) for e in E]
    for d, v in (("imagenes", I), ("mascaras", E[:, None]), ("mascaras_con_errores", np.stack([s for s, _ in mal])[:, None])):
        guardar(os.path.join(carpeta, d, nombre + ".tif"), v, m.dxy, m.dz, dt)
    return pd.concat([f.assign(muestra=nombre, t=t) for t, (_, f) in enumerate(mal)], ignore_index=True)


def guardar_pares(carpeta, nombre, I, E, canal, cada=3, minimo=4, saltar=()):
    """Pares 2D para entrenar: <nombre>_t_z.tif y <nombre>_t_z_masks.tif, la forma que lee Cellpose. saltar: planos (t, z) que no valen."""
    os.makedirs(carpeta, exist_ok=True)
    E, n = E if E.ndim == 4 else E[None], 0
    for t in range(len(E)):
        for z in range(0, E.shape[1], cada):
            ids, k = np.unique(E[t, z], return_inverse=True)
            if len(ids) - 1 < minimo or (t, z) in saltar:
                continue
            f = os.path.join(carpeta, f"{nombre}_t{t:02d}_z{z:02d}")
            tifffile.imwrite(f + ".tif", I[t, canal - 1, z])
            tifffile.imwrite(f + "_masks.tif", k.reshape(E[t, z].shape).astype(np.uint16))
            n += 1
    return n
