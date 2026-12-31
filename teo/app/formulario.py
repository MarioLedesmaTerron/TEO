"""Formulario de la app <-> proyecto.yaml. Lo que el formulario no sabe representar se conserva en 'extra' (YAML)."""
import yaml

TEXTO = ["nombre", "tipo", "objeto", "unidad_tiempo", "referencia", "volumen"]
PAPELES = ["muestra", "condicion", "bloque"]
IMAGEN = ["ruta", "canal", "metodo", "radio", "diametro", "modelo", "limpiar", "min_planos", "solape", "ejes"]
VACIO = (None, "", [], {})


def _numero(v):
    if v in (None, ""):
        return None
    try:
        v = float(str(v).replace(",", "."))
    except ValueError:
        raise ValueError(f"'{v}' no es un número") from None
    return int(v) if v == int(v) else v


def _regla(columna, extrae):
    return {"columna": columna, "extrae": extrae} if columna and extrae else columna or None


def _partes(regla):
    """(columna, extrae), o None si la regla es más rica que eso."""
    if isinstance(regla, str):
        return regla, ""
    if isinstance(regla, dict) and "columna" in regla and set(regla) <= {"columna", "extrae"}:
        return regla["columna"], regla.get("extrae", "")
    return None


def a_config(f):
    c = {k: str(f[k]).strip() for k in TEXTO if f.get(k) not in VACIO}
    for p in PAPELES:
        c[p] = _regla(f.get(p), f.get(p + "_extrae"))
    if f.get("tiempo"):
        c["tiempo"] = {"de": _regla(f["tiempo"], f.get("tiempo_extrae"))}
        for k, neutro in (("cero", 0), ("factor", 1)):
            v = _numero(f.get("tiempo_" + k))
            if v not in (None, neutro):
                c["tiempo"][k] = v
    c["minimo"] = _numero(f.get("minimo"))
    c["grupos"] = {}
    for g in f.get("grupos") or []:
        if not g.get("nombre") or not g.get("de"):
            raise ValueError("cada grupo necesita un nombre y una columna")
        via = g.get("via", "valor")
        r = {via: g["de"], **({"empieza": g.get("empieza", "")} if via == "columna" else {k: _numero(g.get(k)) for k in ("min", "max")})}
        c["grupos"][g["nombre"].strip()] = {k: v for k, v in r.items() if v is not None}
    c["medidas"] = list(f.get("medidas") or [])
    escala = [_numero(v) for v in f.get("escala") or []]
    if any(v is not None for v in escala):
        if len(escala) != 3 or any(v is None or v <= 0 for v in escala):
            raise ValueError("la escala necesita tres números mayores que cero: x, y, z")
    else:
        escala = None
    if f.get("fuente") == "imagenes":
        im = f.get("imagen") or {}
        i = {k: im[k] if k in ("ruta", "metodo", "modelo", "ejes") else _numero(im[k]) for k in IMAGEN if im.get(k) not in VACIO}
        i.update(ruta=f.get("ruta"), escala_um=escala)
        i["senales"] = {s["nombre"].strip(): {"canal": _numero(s["canal"]), "umbral": _numero(s.get("umbral")) or 0} for s in im.get("senales") or [] if s.get("nombre")}
        c["imagenes"] = {k: v for k, v in i.items() if v not in VACIO}
    else:
        c.update(tabla=f.get("ruta"), escala_um=escala)
        xyz = [f.get(k) for k in "xyz"]
        if not all(xyz):
            raise ValueError("elige las columnas de x, y, z")
        c["coordenadas"] = xyz
    extra = yaml.safe_load(f.get("extra") or "") or {}
    if not isinstance(extra, dict):
        raise ValueError("las opciones avanzadas tienen que ser 'clave: valor'")
    for k, v in extra.items():
        c[k] = {**c.get(k, {}), **v} if k in ("imagenes", "grupos") and isinstance(v, dict) else v
    return {k: v for k, v in c.items() if v not in VACIO}


def a_formulario(c):
    c, f = dict(c), {"grupos": [], "medidas": []}
    for k in TEXTO + ["minimo"]:
        if k in c:
            f[k] = c.pop(k)
    for p in PAPELES:
        r = _partes(c.get(p))
        if r:
            f[p], f[p + "_extrae"] = r
            del c[p]
    t = c.get("tiempo")
    if t:
        t = t if isinstance(t, dict) and "de" in t else {"de": t}
        r = _partes(t["de"])
        if r:
            f["tiempo"], f["tiempo_extrae"] = r
            f.update({"tiempo_" + k: t[k] for k in ("cero", "factor") if k in t})
            del c["tiempo"]
    resto = {}
    for nombre, r in (c.pop("grupos", None) or {}).items():
        via = next((v for v in ("columna", "senal", "valor") if v in r), None)
        if via and set(r) <= {via, "empieza", "min", "max"}:
            f["grupos"].append({"nombre": nombre, "via": via, "de": r[via], **{k: r[k] for k in ("empieza", "min", "max") if k in r}})
        else:
            resto[nombre] = r
    if resto:
        c["grupos"] = resto
    if isinstance(c.get("medidas"), list):
        f["medidas"] = c.pop("medidas")
    if c.get("imagenes"):
        i = dict(c.pop("imagenes"))
        f.update(fuente="imagenes", ruta=i.pop("ruta"), escala=i.pop("escala_um", None))
        senales = i.pop("senales", {})
        f["imagen"] = {k: i.pop(k) for k in IMAGEN if k in i}
        f["imagen"]["senales"] = [{"nombre": n, **s} for n, s in senales.items()]
        if i:
            c["imagenes"] = i
    else:
        f.update(fuente="tabla", ruta=c.pop("tabla", None), escala=c.pop("escala_um", None))
        f.update(zip("xyz", c.pop("coordenadas", [])))
    f["extra"] = yaml.safe_dump(c, allow_unicode=True, sort_keys=False) if c else ""
    return f
