"""Los datos sintéticos: la verdad que se guarda tiene que ser la de la imagen."""
import numpy as np
import pytest
from teo import sintetico as s
from teo.imagen.abrir import leer


@pytest.fixture(scope="module")
def muestra():
    return s.fijada(np.random.default_rng(3), 60, 0.4)


@pytest.fixture(scope="module")
def pelicula():
    return s.serie(np.random.default_rng(3), 30, 4, 0.2, 0.05, {2: ["salto"]})


def test_misma_semilla_mismos_datos(muestra):
    I, E, n, _ = s.fijada(np.random.default_rng(3), 60, 0.4)
    assert (I == muestra[0]).all() and (E == muestra[1]).all() and n.equals(muestra[2])


def test_la_tabla_dice_donde_esta_cada_nucleo(muestra):
    I, E, n, _ = muestra
    m = s.CONFOCAL
    assert I.shape == (1, 3, *E.shape) and I.dtype == np.uint16 and I.max() <= m.tope
    n = n.set_index("id")
    for i in np.unique(E)[1:]:
        z, y, x = np.nonzero(E == i)
        assert abs(x.mean() * m.dxy - n.x[i]) < 2 and abs(y.mean() * m.dxy - n.y[i]) < 2 and abs(z.mean() * m.dz - n.z[i]) < 4
    dentro, fuera = I[0, 0][E > 0].mean(), I[0, 0][E == 0].mean()
    assert dentro > 5 * fuera


def test_el_marcador_va_donde_dice_la_tabla(muestra):
    I, E, n, _ = muestra
    brillo = lambda ids: I[0, 1][np.isin(E, ids)].mean() / I[0, 0][np.isin(E, ids)].mean()
    assert brillo(n.id[n.positivo]) > 2 * brillo(n.id[~n.positivo])


def test_la_serie_guarda_la_historia(pelicula):
    I, E, n, fallos = pelicula
    assert I.shape[0] == 4 and "salto" in fallos[2]
    for t in range(4):
        assert set(np.unique(E[t])[1:]) <= set(n.id[n.t == t])
    hijas = n[n.madre > 0].drop_duplicates("id")
    assert len(hijas)
    primera, ultima = n.groupby("id").t.min(), n.groupby("id").t.max()
    assert (primera[hijas.id].to_numpy() == ultima[hijas.madre].to_numpy() + 1).all()      # la madre desaparece cuando nacen las hijas


@pytest.mark.parametrize("fallo", ["plano_perdido", "plano_movido", "saturada", "sombra", "cortada"])
def test_los_fallos_se_ven_y_se_apuntan(fallo):
    I, E, _, limpio = s.fijada(np.random.default_rng(3), 60, 0.4)
    J, F, _, pasado = s.fijada(np.random.default_rng(3), 60, 0.4, [fallo])
    assert not limpio and set(pasado) == {fallo}
    if fallo == "cortada":
        assert J.shape[-1] < I.shape[-1] and F[..., 0].any()
        return
    assert (I != J).any()
    if fallo.startswith("plano"):
        z = int(pasado[fallo].split()[0][2:])
        if fallo == "plano_perdido":
            assert J[0, 0, z].mean() < 0.1 * I[0, 0, z].mean()
        else:                                                   # la máscara se mueve con la imagen, y solo en ese plano
            assert (F[z] != E[z]).any() and (np.delete(F, z, 0) == np.delete(E, z, 0)).all()
            assert J[0, 0, z][F[z] > 0].mean() > 0.8 * I[0, 0, z][E[z] > 0].mean()


def test_sin_errores_la_mascara_no_cambia(muestra):
    E = muestra[1]
    D, q = s.estropear(E, np.random.default_rng(0), {})
    assert ((D > 0) == (E > 0)).all() and (q.error == "").all() and s.puntuar(D, E)["F1"] == 1


def test_cada_error_queda_en_la_tabla(muestra):
    E = muestra[1]
    D, q = s.estropear(E, np.random.default_rng(0), {"fusion": 0.3, "particion": 0.2, "perdida": 0.1, "contorno": 0.2, "falsa": 0.2})
    assert set(q.error) == {"", "fusion", "particion", "perdida", "contorno", "falsa"}
    assert (q[q.error == "perdida"].etiqueta == 0).all() and (q[q.error == "falsa"].true_ids == "").all()
    assert (q[q.error == "fusion"].true_ids.str.count(";") == 1).all()
    hay = q[q.etiqueta > 0]
    assert set(zip(hay.z, hay.etiqueta)) == {(z, i) for z in range(len(D)) for i in np.unique(D[z]) if i}
    for f in hay.itertuples():                                  # lo que hay debajo de cada etiqueta es lo que dice la tabla
        debajo = set(np.unique(E[f.z][D[f.z] == f.etiqueta])) - {0}
        assert debajo == {int(i) for i in f.true_ids.split(";") if i}
    for z in range(len(E)):                                     # y ninguna sección de verdad se queda sin apuntar
        assert {int(i) for v in q[q.z == z].true_ids for i in v.split(";") if i} == set(np.unique(E[z])) - {0}


def test_se_guarda_y_se_vuelve_a_leer(muestra, pelicula, tmp_path):
    for nombre, (I, E, _, _), m in (("a", muestra, s.CONFOCAL), ("b", pelicula, s.CAMARA)):
        s.guardar_muestra(str(tmp_path), nombre, I, E, np.random.default_rng(0), m)
        assert (leer(str(tmp_path / "imagenes" / f"{nombre}.tif")) == I).all()
        assert (leer(str(tmp_path / "mascaras" / f"{nombre}.tif"))[:, 0] == (E if E.ndim == 4 else E[None])).all()
    n = s.guardar_pares(str(tmp_path / "entrenar"), "a", muestra[0], muestra[1], 1)
    assert n and len(list((tmp_path / "entrenar").iterdir())) == 2 * n
