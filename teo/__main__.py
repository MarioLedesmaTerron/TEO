"""python -m teo                                        abre la app en el navegador
python -m teo <proyecto>.yaml <carpeta de salida>    analiza un proyecto
python -m teo <Función> parametro=valor ...          una función TEO, p. ej. python -m teo Limpiar entrada=crudas salida=limpias mediana=2
python -m teo funciones                              las funciones TEO y sus parámetros"""
import logging
import os
import sys


def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("teo").setLevel(logging.INFO)
    a = sys.argv[1:]
    if not a:
        from .app.servidor import abrir
        return abrir()
    try:
        if a[0].lower().endswith((".yaml", ".yml")) and len(a) == 2:
            import yaml
            from .correr import correr
            with open(a[0], encoding="utf8") as f:
                c = yaml.safe_load(f)
            correr(c, a[1], os.path.dirname(os.path.abspath(a[0])))
            return
        from .funciones import FUNCIONES, llamar, parametros
        if a == ["funciones"]:
            for n, f in FUNCIONES.items():
                print(f"{n}: {f.__doc__.splitlines()[0]}")
                for p in parametros(f):
                    print(f"    {p['nombre']}" + (f"={p['defecto']}" if "defecto" in p else " (obligatorio)") + f"   {p['etiqueta']}" + (f": {', '.join(p['opciones'])}" if "opciones" in p else ""))
        elif a[0] in FUNCIONES and all("=" in v for v in a[1:]):
            print(f"Hecho. {a[0]}: " + llamar(a[0], dict(v.split("=", 1) for v in a[1:])))
        else:
            sys.exit(__doc__)
    except (ValueError, OSError) as e:      # fallos de datos o configuración: se explican sin traza
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
