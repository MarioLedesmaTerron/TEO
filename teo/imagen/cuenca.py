"""El Watershed de Fiji, paso a paso, para que separar objetos dé lo mismo aquí y allí.

Traducción de EDM.java y MaximumFinder.java de ImageJ 1.54p (Michael Schmid, dominio público). La dilatación por niveles va con numpy;
la búsqueda de máximos, píxel a píxel, porque su resultado depende del orden.
"""
import numpy as np
from scipy import ndimage as ndi

LISTADO, HECHO, ZONA, IGUAL, FUERA = 2, 4, 8, 16, 64
R2 = np.float32(1.4142135624)
DY, DX = (-1, -1, 0, 1, 1, 1, 0, -1), (0, 1, 1, 1, 0, -1, -1, -1)


def _tabla_de_destinos():
    T = np.zeros(256, np.uint8)
    for k in range(256):
        b = [bool(k >> i & 1) for i in range(8)]
        v = sum(1 << i for i in range(8) if b[(i + 4) % 8])
        for i in range(0, 8, 2):
            if b[i]:
                b[(i + 1) % 8] = b[(i + 7) % 8] = True
        T[k] = 0 if sum(b[i] != b[(i + 1) % 8] for i in range(8)) >= 4 else v
    return T


DESTINO = _tabla_de_destinos()


def distancia(m):
    """Distancia al fondo. El borde de la imagen no cuenta como fondo."""
    return ndi.distance_transform_edt(m).astype(np.float32)


def _altura_real(d):
    """Altura estimada de la cresta: el punto muestreado no tiene por qué ser el más alto."""
    alto = d.copy()
    v = d[1:-1, 1:-1]
    H, W = d.shape
    vec = [d[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx] for dy, dx in zip(DY, DX)]
    t, cresta = v + np.float32(0.5) * R2, np.zeros(v.shape, bool)
    for i in range(4):
        a, b = vec[i], vec[i + 4]
        c = (v >= a) & (v >= b)
        cresta |= c
        t = np.minimum(t, np.where(c, (a + b) / np.float32(2), np.minimum(a, b)) + (np.float32(1) if i % 2 == 0 else R2))
    alto[1:-1, 1:-1] = np.where(cresta & (v > 0), t, v)
    return alto


def maximos(p, tolerancia, es_distancia):
    """Máximos que sobresalen más que `tolerancia`. Devuelve (sus alturas, tipos de píxel, orden de los máximos), con un marco de 1 píxel."""
    H, W = p.shape
    ancho = W + 2
    tipos = np.full((H + 2, ancho), LISTADO, np.uint8)          # el marco cuenta como ya visto: así no hay que comprobar los bordes
    tipos[1:-1, 1:-1] = 0
    minimo, maximo = p.min(), p.max()
    if minimo == maximo:
        tipos[1:-1, 1:-1] = HECHO | ZONA
        return [], tipos.ravel().tolist(), []
    alto = _altura_real(p) if es_distancia and min(H, W) > 2 else p
    P, A = np.pad(p, 1).astype(float), np.pad(alto, 1).astype(float)
    es = P[1:-1, 1:-1] != minimo
    for dy, dx in zip(DY, DX):
        s = (slice(1 + dy, H + 1 + dy), slice(1 + dx, W + 1 + dx))
        es &= ~((P[s] > P[1:-1, 1:-1]) & (A[s] > A[1:-1, 1:-1]))
    q = np.flatnonzero(np.pad(es, 1))
    clave = np.minimum((A.ravel()[q].astype(np.float32) - np.float32(minimo)) * np.float32(2e9 / float(maximo - minimo)), 2147483647.0).astype(np.int64)
    orden = q[np.lexsort((q, clave))][::-1].tolist()
    error = float(np.float32(1.1) * R2 / 2) if es_distancia else 0.0
    vec = [dy * ancho + dx for dy, dx in zip(DY, DX)]
    T, A, fondo, alturas = tipos.ravel().tolist(), A.ravel().tolist(), (P.ravel() <= 0).tolist(), []
    for i0 in orden:
        if T[i0] & HECHO:
            continue
        v0 = A[i0]
        while True:
            lista, posible, repetir = [i0], True, False
            T[i0] |= IGUAL | LISTADO
            for i in lista:                                      # la lista crece mientras se recorre
                for d in vec:
                    j = i + d
                    if T[j] & LISTADO or (es_distancia and fondo[j]):
                        continue
                    if T[j] & HECHO:
                        posible = False
                        break
                    v = A[j]
                    if v > v0 + error:
                        posible = False
                        break
                    if v >= v0 - tolerancia:
                        if v > v0:
                            repetir, i0, v0 = True, j, v
                        lista.append(j)
                        T[j] |= LISTADO
            if not repetir:
                break
            for i in lista:
                T[i] = 0
        for i in lista:
            T[i] = T[i] & ~(LISTADO | IGUAL) | HECHO | (ZONA if posible else 0)
        if posible:
            alturas.append(v0)
    return alturas, T, orden


def separar(m):
    """Corta los objetos que se tocan por su cuello. Entra y sale una máscara 2D."""
    m = np.asarray(m, bool)
    if m.all() or not m.any():
        return m.copy()
    H, W = m.shape
    d = distancia(m)
    _, T, orden = maximos(d, 0.5, True)
    # a 8 bits: 0 fondo, 255 zonas de máximo, y en medio la distancia
    maximo = float(d.max())
    factor = min(253 / (maximo - 1), 1) if maximo > 1 else 1
    b = np.clip(1 + np.floor((d.astype(float) - (1 - (maximo - 1) * (1 / 253 / 2 - 1e-6))) * factor + 0.5), 1, 254)
    zona = (np.array(T, np.uint8).reshape(H + 2, W + 2)[1:-1, 1:-1] & ZONA) > 0
    b = np.pad(np.where(d < 0.5, 0, np.where(zona, 255, b)).astype(np.uint8), 1)
    ancho = W + 2
    vec = [dy * ancho + dx for dy, dx in zip(DY, DX)]
    # los máximos que no llegaban se rebajan hasta el collado que los une a uno bueno
    p = b.ravel().tolist()
    for i0 in orden:
        if T[i0] & (ZONA | FUERA):
            continue
        nivel, lista, collado = p[i0] + 1, [i0], False
        T[i0] |= LISTADO
        while not collado and nivel > 0:
            nivel -= 1
            antes = len(lista)
            for i in lista:
                for dd in vec:
                    j = i + dd
                    if T[j] & LISTADO:
                        continue
                    if T[j] & ZONA or (T[j] & FUERA and p[j] >= nivel):
                        collado = True
                        break
                    if p[j] >= nivel and not T[j] & FUERA:
                        lista.append(j)
                        T[j] |= LISTADO
                if collado:
                    break
        for i in lista:
            T[i] &= ~LISTADO
        for i in lista[:antes]:
            p[i] = nivel
            T[i] |= FUERA
    p = np.array(p, np.uint8)
    # crecer desde los máximos, nivel a nivel, sin dejar que dos objetos se unan
    q = np.flatnonzero((p > 0) & (p < 255))
    q = q[np.argsort(p[q], kind="stable")]
    corte = np.searchsorted(p[q], np.arange(257))
    niveles = {v: q[corte[v]:corte[v + 1]] for v in range(1, 255) if corte[v + 1] > corte[v]}
    for v in range(max(niveles, default=0), 0, -1):
        faltan, parado, k = niveles.get(v, q[:0]), 0, 0
        while len(faltan) and parado <= 8:
            indice = sum((p[faltan + dd] == 255).astype(np.int64) << i for i, dd in enumerate(vec))
            pone = (DESTINO[indice] >> (7, 3, 1, 5, 0, 4, 2, 6)[k % 8] & 1) > 0
            p[faltan[pone]] = 255
            faltan, parado, k = faltan[~pone], 1 if pone.any() else parado + 1, k + 1
        if len(faltan) and v > 1:                                # solo los del borde pasan al nivel siguiente
            sig = max((n for n in niveles if n < v), default=1)
            y, x = np.divmod(faltan, ancho)
            pasa = (x == 1) | (y == 1) | (x == W) | (y == H) | np.any([p[faltan + dd] == 0 for dd in vec], axis=0)
            niveles[sig] = np.concatenate([niveles.get(sig, q[:0]), faltan[pasa]])
    return m & (p.reshape(H + 2, ancho)[1:-1, 1:-1] == 255)
