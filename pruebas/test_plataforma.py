"""Sintéticos con respuesta conocida."""
import numpy as np
import pandas as pd
import pytest
from teo.estadistica import ajustar_bh, diferencia
from teo.imagen import abrir, escala, limpiar, medir, recortar, segmentar
from teo.mundo3d import analizar as a3, extraer as e3, procesar as p3
from teo.mundo4d import analizar as a4, extraer as e4, procesar as p4
from teo.tabla import agrupar, leer_config, leer_objetos, leer_tabla


def bola(n, radio, semilla=0, ejes=(1.0, 1.0, 1.0)):
    r = np.random.default_rng(semilla)
    v = r.normal(size=(n, 3))
    return radio * r.random(n)[:, None] ** (1 / 3) * v / np.linalg.norm(v, axis=1, keepdims=True) * ejes


def tabla(P, muestra="a", t=0, cond="wt", bloque="1", **mas):
    return pd.DataFrame({"muestra": muestra, "t": float(t), "condicion": cond, "bloque": bloque, "x": P[:, 0], "y": P[:, 1], "z": P[:, 2],
                         "vol": 100.0, "objeto": range(1, len(P) + 1), **mas})


# ---------- imagen ----------
def elipsoides():
    """Tres elipsoides de semiejes 8, 6 (px) y 4 (planos)."""
    E = np.zeros((20, 80, 120), int)
    z, y, x = np.indices(E.shape)
    for i, (cz, cy, cx) in enumerate([(9, 25, 25), (10, 40, 60), (9, 55, 95)], 1):
        E[((x - cx) / 8) ** 2 + ((y - cy) / 6) ** 2 + ((z - cz) / 4) ** 2 <= 1] = i
    return E


def test_de_imagen_a_objeto():
    E = elipsoides()
    s = medir.medir_secciones(E, {"wt": np.where(E == 2, 50, 0)})
    s["objeto"] = s.seccion
    n = e3.objetos_desde_secciones(s, 0.5, 1.5).set_index("objeto")
    assert np.allclose(n.vol, 4 / 3 * np.pi * 8 * 6 * 4 * 0.5 ** 2 * 1.5, rtol=0.04)
    assert np.allclose(n.loc[2, ["x", "y", "z"]].astype(float), [30, 20, 15])
    assert n.ocupacion_wt.tolist() == [0, 1, 0]
    assert (n.eje_z.abs() > 0.99).all()                    # 4 planos x 1,5 µm = 6 > 8 px x 0,5 = 4
    centro = s[(s.seccion == 2) & (s.z == 10)].iloc[0]
    assert centro.A == pytest.approx(16, rel=0.04) and centro.B == pytest.approx(12, rel=0.04)
    assert min(centro.angulo, 180 - centro.angulo) < 1


def test_segmentar_y_escala():
    E = elipsoides()
    S = segmentar.segmentar_umbral((E > 0) * 100.0, 6)
    assert len(np.unique(S[9])) - 1 == 3
    assert 4 < escala.escala(medir.medir_secciones(S))["r_mediana"] < 7.5


def test_leer_recortar_guardar(tmp_path):
    img = np.zeros((2, 1, 20, 80, 120), np.uint16)
    img[:, 0] = elipsoides()
    r, caja = recortar.recortar(img, margen=2)
    assert r.shape[2:] == (13, 47, 91) or all(a <= b for a, b in zip(r.shape[2:], (20, 80, 120)))
    assert (r > 0).sum() == (img > 0).sum()
    abrir.guardar(tmp_path / "a.tif", r, 0.5, 1.5, 5)
    assert np.array_equal(abrir.leer(tmp_path / "a.tif"), r)
    assert limpiar.limpiar(r[0, 0], 1).shape == r[0, 0].shape


# ---------- 3D ----------
def test_vecinos_en_micras_y_sin_uno_mismo():
    P = np.stack(np.meshgrid(*[np.arange(9) * 10.0] * 3), -1).reshape(-1, 3)
    dentro = ((P > 0) & (P < 80)).all(axis=1)
    r = e3.vecindad(P, {}, k=6)
    assert np.allclose(r["knn_um"][dentro], 10)
    assert np.allclose(e3.vecindad(P * 2, {}, k=6)["knn_um"][dentro], 20)      # crecer no es compactarse


def test_profundidad_y_volumen_de_un_cubo():
    P = np.vstack([np.stack(np.meshgrid(*[[0, 100.0]] * 3), -1).reshape(-1, 3), [[50, 50, 50], [50, 50, 10]]])
    c = e3.envolvente(P)
    assert c.volume == pytest.approx(1e6)
    assert np.allclose(e3.profundidad(c, P)[-2:], [50, 10]) and np.allclose(e3.profundidad(c, P)[:8], 0)


def test_medidas_no_dependen_de_girar_la_muestra():
    P = bola(800, 60, ejes=(1.5, 1, 0.7))
    P[:, 0] = np.where(P[:, 0] > 0, P[:, 0] * 1.4, P[:, 0]); P[:, 1] = np.where(P[:, 1] > 0, P[:, 1] * 1.4, P[:, 1])
    G = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    G *= np.sign(np.linalg.det(G))
    a, b = (a3.resumir(e3.medir(tabla(Q))).drop(columns=["muestra", "condicion", "bloque"]) for Q in (P, P @ G.T + 500))
    assert np.allclose(a.astype(float), b.astype(float), equal_nan=True, rtol=1e-6)
    u, v = (e3.medir(tabla(Q))[["u", "v"]].to_numpy() for Q in (P, P @ G.T + 500))
    assert np.allclose(u, v, atol=1e-6)


def test_segregacion():
    P = bola(3000, 100)
    azar = (np.random.default_rng(3).random(3000) < 0.3).astype(float)
    lado = (P[:, 0] > 30).astype(float)
    s = [a3.resumir(e3.medir(tabla(P, es_A=f, es_B=1 - f)), tipos=["A", "B"]).segregacion[0] for f in (azar, lado)]
    assert abs(s[0]) < 0.02 and s[1] > 0.3


def test_desorden():
    assert a3.desorden(np.tile([0, 0, 1.0], (50, 1)) * np.where(np.arange(50) % 2, 1, -1)[:, None]) == pytest.approx(0)
    assert a3.desorden(np.random.default_rng(0).normal(size=(20000, 3))) == pytest.approx(2 / 3, abs=0.02)


def test_no_medido_no_es_negativo():
    n = pd.concat([tabla(bola(100, 50), "a", es_PH3=np.nan), tabla(bola(100, 50), "b", es_PH3=0.0)])
    r = a3.resumir(e3.medir(n)).set_index("muestra")
    assert np.isnan(r.frac_PH3["a"]) and r.frac_PH3["b"] == 0


# ---------- estadística ----------
def test_bloques_quitan_el_efecto_del_experimento():
    r = np.random.default_rng(0)
    bloque = np.repeat([0, 1], 20)
    a = np.r_[np.arange(20) < 16, np.arange(20) < 4]
    x = 10.0 * bloque + r.normal(size=40)                   # solo hay efecto de experimento
    assert diferencia(x, a, np.zeros(40))[1] < 0.01 and diferencia(x, a, bloque)[1] > 0.05
    d, p, *_ = diferencia(x + 3 * a, a, bloque)
    assert d == pytest.approx(3, abs=0.8) and p < 0.001


def test_falsos_positivos():
    r = np.random.default_rng(1)
    a, b = np.tile([True, False], 8), np.repeat([0, 1], 8)
    p = [diferencia(r.normal(size=16), a, b, n=499, semilla=i)[1] for i in range(400)]
    assert 0.02 < np.mean(np.array(p) <= 0.05) < 0.085
    m = [diferencia(r.normal(size=(16, 50)), a, b, n=199, semilla=i)[1].min() <= 0.05 for i in range(200)]
    assert np.mean(m) < 0.10                                # el mapa entero se equivoca ~5 % de las veces, no 92 %


def test_bh():
    assert np.allclose(ajustar_bh([0.01, np.nan, 0.04, 0.03]), [0.03, np.nan, 0.04, 0.04], equal_nan=True)


# ---------- 4D ----------
def test_tasa_y_respecto_al_inicio():
    t = np.arange(8.0)
    d = pd.DataFrame({"muestra": "a", "condicion": "wt", "bloque": "1", "t": t, "n": 100 * np.exp(0.03 * t), "knn_um": 10 - 0.2 * t})
    r = a4.tasas(d, ["n", "knn_um"]).iloc[0]
    assert r.n == pytest.approx(0.03) and r.knn_um == pytest.approx(-0.2)
    assert e4.respecto_al_inicio(d, ["n"]).n_rel.iloc[-1] == pytest.approx(np.exp(0.21))


def test_contorno_que_crece():
    circ = lambda R, f, s: np.c_[R * np.cos(s * np.linspace(f, f + 2 * np.pi, 200)), R * np.sin(s * np.linspace(f, f + 2 * np.pi, 200))]
    p0, n0 = e4.fourier_cerrado(circ(50, 0.0, 1))
    p1, _ = e4.fourier_cerrado(circ(55, 2.0, -1))           # otro punto de partida y otro sentido
    assert np.allclose(((p1 - p0) * n0).sum(axis=1), 5, atol=0.3)


def test_serie_en_marco_comun():
    P = bola(3000, 60, ejes=(1.4, 1, 0.8))
    P[:, 0] = np.where(P[:, 0] > 0, P[:, 0] * 1.3, P[:, 0])
    n = pd.concat([tabla(P * (1 + 0.1 * t) + 30 * t, t=t) for t in range(4)], ignore_index=True)
    m = e3.medir(n, ejes=p4.ejes_iniciales(n))
    q = [g[["u", "v", "w"]].to_numpy() for _, g in m.groupby("t")]
    assert np.allclose(q[3], q[0] * 1.3)
    d = a4.deformacion(e4.contornos(m), a3.resumir(m))
    assert (d.velocidad > 3).all() and p4.revisar_series(n).huecos[0] == 0


# ---------- contrato ----------
def test_config_y_errores(tmp_path):
    d = pd.DataFrame({"ID": ["m-day-1"] * 30 + ["n-day-3"] * 30, "x": np.arange(60.0), "y": 1.0, "z": 2.0, "v": 10.0, "s": [8.0, 1.0] * 30, "g": "wt"})
    d.to_csv(tmp_path / "n.csv", index=False)
    (tmp_path / "c.yaml").write_text("""{nombre: x, tipo: fijadas, tabla: n.csv, muestra: ID, tiempo: {de: {columna: ID, extrae: 'day-(\\d+)'}},
      condicion: g, referencia: wt, coordenadas: [x, y, z], volumen: v, escala_um: [0.5, 0.5, 2], grupos: {WT: {senal: s, min: 0.5}}}""", encoding="utf8")
    n = leer_objetos(leer_config(tmp_path / "c.yaml"))
    assert n.t.unique().tolist() == [1, 3] and n.vol[0] == 5 and n.z[0] == 4 and n.es_WT.mean() == 0.5
    d["ID"] = "m"; d["dia"] = [1, 2] * 30
    d.to_csv(tmp_path / "n.csv", index=False)
    c = leer_config(tmp_path / "c.yaml"); c["tiempo"] = "dia"
    with pytest.raises(ValueError, match="varios tiempos"):
        leer_objetos(c)


def test_contorno_no_cae_en_el_hueco():
    P = bola(6000, 60)
    cup = P[(np.linalg.norm(P, axis=1) > 45) & (P[:, 2] < 20)]                # copa hueca vista desde arriba
    C, _ = e4.fourier_cerrado(e4.contorno(cup[:, 0], cup[:, 1], 5))
    assert np.linalg.norm(C, axis=1).min() > 50


# ---------- agnóstico ----------
def imagen_sintetica(ruta, escala=1.0, canal2=False):
    """27 bolas de radio 6 px en rejilla, con centros conocidos."""
    z, y, x = np.indices((36, 100, 100))
    V = np.zeros(z.shape)
    for i in range(27):
        c = np.array([8 + 10 * (i // 9), 20 + 34 * (i // 3 % 3), 20 + 34 * (i % 3)])
        V[((z - c[0]) * 2) ** 2 + ((y - c[1]) / escala) ** 2 + ((x - c[2]) / escala) ** 2 <= 36] = 200
    img = np.stack([V, np.where(x > 70, V, 0)])[None].astype(np.uint16)
    abrir.guardar(ruta, img, 0.5, 1.0)


def test_de_tiff_a_comparacion(tmp_path):
    from teo.correr import correr
    for cond, e in (("a", 1.0), ("b", 1.25)):
        for k in range(3):
            imagen_sintetica(tmp_path / f"{cond}_{k}.tif", e)
    c = {"tipo": "fijadas", "minimo": 10, "condicion": {"columna": "archivo", "extrae": "^([ab])"}, "referencia": "a",
         "grupos": {"rojas": {"valor": "ocupacion_rojo", "min": 0.5}},
         "imagenes": {"ruta": str(tmp_path), "escala_um": [0.5, 0.5, 1.0], "radio": 6, "senales": {"rojo": {"canal": 2, "umbral": 50}}}}
    inst, comp, _ = correr(c, str(tmp_path / "sal"))
    assert (inst.n == 27).all() and np.allclose(inst.frac_rojas, 1 / 3)
    v = inst.groupby("condicion").vol_objeto_um3.median()
    assert v["a"] == pytest.approx(4 / 3 * np.pi * 6 * 6 * 3 * 0.25, rel=0.1) and v["b"] > 1.4 * v["a"]
    for f in ("comparacion.png", "mapas.png", "proyecto.yaml", "control_a_0.png"):
        assert (tmp_path / "sal" / f).stat().st_size > 0
    otra, *_ = correr(__import__("yaml").safe_load((tmp_path / "sal" / "proyecto.yaml").read_text(encoding="utf8")), str(tmp_path / "sal2"))
    pd.testing.assert_frame_equal(inst, otra)              # el proyecto guardado repite el resultado


@pytest.mark.parametrize("tipo", ["fijadas", "timelapse"])
def test_solo_coordenadas(tmp_path, tipo):
    """Lo mínimo: x, y, z y, si es time-lapse, el tiempo. Una carpeta, un archivo por muestra, coma decimal."""
    from teo.correr import correr
    for k in range(2):
        d = pd.concat([pd.DataFrame(bola(150, 40 + 5 * t, k), columns=["X", "Y", "Z"]).assign(f=t, brillo=k + 1.5) for t in (range(5) if tipo == "timelapse" else [0])])
        d.to_csv(tmp_path / f"m{k}.csv", sep=";", decimal=",", index=False)
    c = {"tipo": tipo, "tabla": str(tmp_path / "*.csv"), "coordenadas": ["X", "Y", "Z"], "medidas": ["brillo"]}
    inst, comp, _ = correr(c | ({"tiempo": "f"} if tipo == "timelapse" else {}), str(tmp_path / "sal"))
    assert sorted(inst.muestra.unique()) == ["m0", "m1"] and len(comp) == 0
    assert inst.groupby("muestra").media_brillo.first().tolist() == [1.5, 2.5]


def test_muchas_condiciones(tmp_path):
    from teo.correr import correr
    d = pd.concat([pd.DataFrame(bola(60, 40, k), columns=list("xyz")).assign(id=k, c=f"c{k % 6}") for k in range(24)])
    d.to_csv(tmp_path / "d.csv", index=False)
    _, comp, _ = correr({"tipo": "fijadas", "tabla": str(tmp_path / "d.csv"), "coordenadas": list("xyz"), "muestra": "id", "condicion": "c", "referencia": "c0"}, str(tmp_path / "s"))
    assert comp.condicion.nunique() == 5 and (comp.n == 4).all()


def test_tres_formas_de_definir_un_grupo():
    d = pd.DataFrame({"e": ["A1", "B2"], "s": [2.0, 8.0], "i": [100, np.nan]})
    vol = pd.Series([10.0, 10.0])
    assert agrupar(d, {"columna": "e", "empieza": "A"}, vol).tolist() == [1, 0]
    assert agrupar(d, {"senal": "s", "min": 0.5}, vol).tolist() == [0, 1]
    assert agrupar(d, {"valor": "i", "min": 50}, None).tolist()[0] == 1 and np.isnan(agrupar(d, {"valor": "i", "min": 50}, None)[1])


def test_unir_por_solape():
    E = elipsoides()
    planos = np.stack([np.where(p > 0, (p * 7 + z) % 5 + 1, 0) for z, p in enumerate(E)])      # etiquetas distintas en cada plano
    U = p3.unir_por_solape(planos)
    assert [len(np.unique(U[E == k])) for k in (1, 2, 3)] == [1, 1, 1] and len(np.unique(U)) == 4


def test_umbral_no_pierde_borde_ni_mezcla(tmp_path):
    y, x = np.indices((60, 90))
    d = [(y - a) ** 2 + (x - b) ** 2 <= 36 for a, b in ((20, 20), (20, 31), (45, 60))]      # dos se tocan, una suelta
    S = segmentar.segmentar_umbral((d[0] | d[1] | d[2])[None] * 200.0, 6)[0]
    assert ((S > 0) == (d[0] | d[1] | d[2])).all() and len(np.unique(S)) == 4
    assert np.unique(S[d[2]]).size == 1 and all((S[k] == np.bincount(S[k]).argmax()).mean() > 0.95 for k in d[:2])
