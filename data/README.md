# Datos sintéticos

Aquí no hay datos reales. Estos dos cuadernos inventan imágenes de organoides con tres canales, sus máscaras correctas y sus errores:

- [generar_fijadas.ipynb](generar_fijadas.ipynb): muestras distintas en cada día, vistas en un confocal.
- [generar_timelapse.ipynb](generar_timelapse.ipynb): las mismas muestras durante 35 horas, vistas con una cámara.

Las imágenes no están en GitHub. Se generan al ejecutar los cuadernos desde esta carpeta (un par de minutos y unos 300 MB cada uno), y salen siempre iguales
porque la semilla está fijada. Además de TEO hace falta `pip install jupyter`.

| Carpeta | Qué tiene |
|---|---|
| `imagenes/` | un TIFF de ImageJ por muestra, con sus canales, planos, tiempos y escala |
| `mascaras/` | la respuesta correcta: cada núcleo con su número, el mismo en todos los planos y tiempos |
| `mascaras_con_errores/` | lo que daría un segmentador plano a plano que se equivoca; etiquetas distintas en cada plano |
| `entrenar/`, `probar/` | pares 2D de imagen y máscara (`_masks.tif`), repartidos por muestra |
| `verdad/nucleos.csv` | posición (µm), volumen (µm³) y estado de cada núcleo; en los time-lapses, también su madre |
| `verdad/secciones_con_errores.csv` | por cada sección estropeada, qué núcleos son en realidad (`true_ids`) y qué error lleva |
| `verdad/fallos_imagen.csv` | qué imagen tiene un fallo del microscopio, cuál y dónde |
| `teo/` | lo que hace TEO con esas imágenes, para compararlo con la verdad |

**Para qué no sirven.** El ruido y el brillo están ajustados a mano para parecerse a imágenes reales, pero las formas son más regulares que las de un
tejido y las reglas de división y muerte son inventadas. Que un método funcione aquí no demuestra que funcione con las tuyas.
