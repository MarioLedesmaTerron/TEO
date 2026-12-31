# TEO: Tissue Emergence Organizator

Análisis de imagen de sistemas multicelulares in vitro: de la imagen de microscopía a la comparación entre condiciones, con
imágenes fijadas o con time-lapses.

Las funciones de imagen están **dos veces, en Fiji y en Python**, con el mismo nombre, los mismos parámetros y el mismo resultado.
Ninguna llama a la otra. La app usa las de Python y hace lo mismo que Fiji, también recortar a mano.

## Las funciones TEO

| Tipo | Función | Entra → sale | Qué hace |
|---|---|---|---|
| **Abrir** | `Abrir_separar` | archivo → imágenes | un TIFF por tiempo y canal, y sus metadatos |
| | `Abrir_juntar` | imágenes → imágenes | lo contrario: junta los canales |
| **Recortar** | `Recortar_dibujar` | imágenes → regiones | dibujas la región de cada imagen, en XY y en XZ |
| | `Recortar_aplicar` | imágenes + regiones → imágenes | borra lo que sobra y recorta; guarda la caja para volver a las coordenadas originales |
| **Limpiar** | `Limpiar` | imágenes → imágenes | mediana, apertura, contraste y fondo, plano a plano |
| | `Limpiar_restar_canal` | imágenes → imágenes | quita de un canal lo que otro deja en él |
| **Segmentar** | `Segmentar` | imágenes → máscaras | umbral, y Watershed entre los objetos que se tocan |
| **Escala** | `Escala` | imágenes → tabla | radio y altura típicos de los objetos |
| **Medir** | `Medir` | imágenes + máscaras → tabla | área, centro, elipse e intensidad por canal de cada sección |
| **Proyectar** | `Proyectar` | imágenes → proyecciones | XY y XZ de toda la carpeta |
| **Dibujar** | `Dibujar` | tabla → imágenes | pinta lo medido, para compararlo con lo real |

Trabajan de carpeta a carpeta y no escriben encima de los originales. Los canales se cuentan desde 1, como en Fiji. Las coordenadas de
las tablas son píxeles y planos contados desde 0.

**En Fiji.** Copia la carpeta `fiji/TEO` dentro de `Fiji.app/scripts/Plugins/` y reinicia Fiji. Salen en el menú *Plugins > TEO*, cada una con su ventana.

**En la app.** `python -m teo`, pestaña *Imágenes*. Se ve la imagen antes y después, y las de limpiar y segmentar se pueden probar en una antes de hacer la carpeta.

**En la terminal o en tu código:**

```
python -m teo funciones
python -m teo Limpiar entrada=crudas salida=limpias mediana=2 fondo=media
```
```python
from teo.funciones import Limpiar, Segmentar
Limpiar("crudas", "limpias", mediana=2)
```

### ¿Dan lo mismo?

`pruebas/test_fiji.py` ejecuta las 11 funciones en las dos versiones, sobre imágenes sintéticas de 8 y 16 bits con uno o varios canales y tiempos,
y compara todos los píxeles y todas las tablas. Con ImageJ 1.54p no hay ni un píxel distinto; las tablas coinciden hasta el redondeo (0,0015; 0,1° en el ángulo de la elipse). Para repetirlo:

```
FIJI=/ruta/Fiji.app python -m pytest pruebas/test_fiji.py
```

Sin Fiji, esa prueba solo comprueba que las dos versiones tienen los mismos nombres, parámetros y valores por defecto. En `Recortar_dibujar` se compara
el archivo que se guarda, no el manejo del ratón. El Watershed de Python es una traducción del de ImageJ (`teo/imagen/cuenca.py`).

## El mapa

Tres mundos. El de la imagen se ordena por tipo de función; los otros dos, por etapa.

| | **Procesar** | **Extraer** | **Analizar** | **Visualizar** |
|---|---|---|---|---|
| **Imagen** `imagen/` | abrir, recortar, limpiar, proyectar | segmentar, medir | escala | dibujar |
| **3D** `mundo3d/` | unir secciones, ejes del tejido | objetos, vecindad, profundidad, superficie | resumen por muestra, zonas, perfiles, mapas, **comparar fijadas** | por tiempo, perfiles, mapas, nube 3D |
| **4D** `mundo4d/` | revisar series, marco común en el tiempo | cambio respecto al inicio, contornos | tasas, deformación, **comparar time-lapses** | trayectorias, tasas, quimógrafos, contornos |

Entre mundos solo pasan tablas: **imagen → secciones → objetos → una fila por muestra e instante → una tasa por muestra**.
Se puede entrar por cualquier punto; si ya tienes la tabla de objetos, empieza en el 3D.

Las secciones se unen en objetos 3D por solape entre planos. Para tejidos densos conviene un reconstructor como OSCAR, que vive en su
propio repositorio: aquí se lee su resultado.

## Fijadas o time-lapse

Las medidas de cada instante son las mismas. Lo que cambia es la pregunta que se puede contestar:

| | Imágenes fijadas | Time-lapse |
|---|---|---|
| En cada tiempo hay | muestras distintas | la misma muestra |
| Se compara | condiciones dentro de cada tiempo | una tasa por muestra |
| «Creció» significa | la población es mayor en ese tiempo | esta muestra creció |
| Se normaliza por | no se normaliza | su propio primer instante |
| Orientación | la propia de cada muestra | la del primer instante, para que no gire sola |

En los dos casos la réplica es la muestra, nunca la célula ni el instante. Las comparaciones son permutaciones dentro de cada
experimento, y la p se ajusta por el número de pruebas (Benjamini-Hochberg; en los mapas, por el máximo).

## La app

```
git clone https://github.com/MarioLedesmaTerron/TEO.git
cd TEO
pip install -e .
python -m teo
```

Se abre en el navegador, pero corre en tu ordenador: no sube nada a ningún sitio. *Imágenes* son las funciones de arriba.
*Análisis* va de los objetos a la comparación, en cuatro pasos:

1. **Datos.** Una tabla con un objeto por fila (CSV, TSV, TXT o Excel), una carpeta de tablas, una carpeta de TIFF o un proyecto guardado.
2. **Configurar.** Qué columna es cada cosa (la app lo propone), escala, muestra, condición, tiempo, grupos y medidas propias. Con
   imágenes, «Probar en una imagen» enseña la segmentación antes de lanzarla entera.
3. **Comprobar y analizar.** Antes de empezar se ve cuántas muestras hay en cada condición y tiempo.
4. **Resultados.** Explorador interactivo, figuras y tablas.

Sin datos a mano, la primera pantalla trae dos ejemplos sintéticos. Los resultados van a `teo_resultados`, en tu carpeta de usuario,
y ningún análisis pisa a otro.

## Sin app

Cada análisis guarda su `proyecto.yaml`. Repetirlo desde la terminal da lo mismo:

```
python -m teo proyecto.yaml carpeta_de_salida
python -m pytest pruebas
```

Lo mínimo para un proyecto son cuatro líneas; todo lo demás es opcional. En `ejemplos/` hay dos plantillas completas, sin datos.

```yaml
tipo: fijadas                   # o timelapse, y entonces hace falta 'tiempo'
tabla: mis_objetos.csv          # o 'imagenes: {ruta: carpeta, escala_um: [0.5, 0.5, 1]}'
coordenadas: [x, y, z]
condicion: tratamiento
```

Un grupo de objetos se define de tres maneras: por etiqueta (`{columna, empieza}`), por cuánto volumen ocupa una señal
(`{senal, min, max}`) o por cualquier número (`{valor, min, max}`).

| Salida | Qué tiene |
|---|---|
| `instantes.csv` | una fila por muestra e instante, con todas las medidas |
| `comparaciones.csv` | cada condición frente a la referencia: n, medianas, diferencia, p y p ajustada |
| `perfiles.csv` | curvas por profundidad de cada muestra |
| `objetos.csv`, `control_*.png` | solo si se parte de imágenes: los objetos detectados y su control visual |
| `tendencia_por_tiempo.csv` | solo fijadas: cambio de la población con el tiempo e intervalo del 95 % |
| `tasas_por_muestra.csv`, `deformacion_contorno.csv`, `revision_series.csv` | solo time-lapse |

## Datos sintéticos

En [`data/`](data/) hay dos cuadernos que inventan imágenes de tres canales, unas fijadas y otras en time-lapse, con sus máscaras correctas y con errores puestos a
propósito: del microscopio (planos perdidos o movidos, desenfoque, saturación, sombras, saltos) y de la segmentación (fusiones, particiones, pérdidas).
Sirven para entrenar y para comprobar un método sabiendo la respuesta. Al final de cada uno, TEO analiza esas imágenes y se compara con la verdad.
El código está en `teo/sintetico.py`.

## Qué significa cada cosa

`ontologia.yaml` define entidades, relaciones, procesos y medidas, con su unidad. Las pruebas fallan si el código produce una columna
que no está definida ahí.

## Qué hay que saber

- **No hay seguimiento de células.** El 4D sigue tejidos y poblaciones.
- **La superficie es el casco convexo** de los centros de los objetos. Rellena las concavidades: en una copa sobrestima el volumen.
- **Los ejes de los mapas son reproducibles, no anatómicos.** Si hay una referencia biológica, conviene orientar con ella.
- **La orientación de los objetos solo vale si no están estirados en Z.** `desorden` cercano a 0 suele indicar esto último.
- **El n de cada comparación está en la tabla** y puede ser menor que el de la figura: un experimento sin las dos condiciones no cuenta.
- **«No teñido» no es «negativo».** Se declara con `solo_en` y queda vacío.
- **`Limpiar` cambia el contraste y el fondo de cada plano por separado.** Sirve para segmentar; las intensidades se miden en la imagen original.
- **El método «umbral» del análisis no es `Segmentar`, y se queda corto si el brillo varía mucho.** En las 16 fijadas sintéticas recupera el 36 % de las secciones; `Limpiar` y `Segmentar`, el 86 %.
- **Solo se ha probado con imágenes sintéticas**, y Cellpose no se ha ejecutado todavía.
- **El método «umbral» es para objetos redondeados y con buen contraste.** Para lo demás, Cellpose (`pip install cellpose`).
- **Los píxeles tienen que ser cuadrados** (misma escala en x e y) si se parte de imágenes.

## Autor y licencia

Mario Ledesma Terron, [mario.ledesmaterron@gmail.com](mailto:mario.ledesmaterron@gmail.com). Licencia [MIT](LICENSE): se puede usar, cambiar y redistribuir
conservando el aviso de autoría.
