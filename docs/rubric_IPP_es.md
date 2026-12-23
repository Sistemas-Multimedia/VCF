# Rúbrica de evaluación del códec `IPP.py` (VCF)

## 1. Qué hay que entregar
1. **Un único notebook, `IPP_<identificador>.ipynb`,** que contenga todo lo que habéis desarrollado y se pueda ejecutar de principio a fin. `<identificador>` es el nombre o el número de vuestro grupo, y es el mismo en el notebook y en el archivo CSV que generaréis tras la ejecución del notebook (ver más abajo). El notebook debe contener:
   - **Los integrantes del grupo:** la primera celda del notebook, de texto, con el nombre y los apellidos de todos los integrantes.
   - **El código:** `IPP.py` y cualquier otro módulo nuevo, sin importar cuántos sean, cada uno en una celda que lo escribe con el magic `%%writefile`, por ejemplo:

     ```
     %%writefile ../src/IPP.py
     ...
     ```

     Los módulos se escriben en `../src`, junto a los de VCF, para que puedan importarse entre sí. No se aceptará código entregado en archivos `.py` sueltos.
   - **La generación de la curva R/D:** las celdas que codifican y decodifican `mobile`, con las órdenes exactas de cada punto, y que escriben el archivo CSV.
   - **El informe,** en celdas de texto: qué técnicas habéis implementado, por qué y cuánto aporta cada una, medida con curvas R/D con y sin ella.
2. **El archivo `RD_mobile_<identificador>.csv` generado por el notebook,** con una curva R/D de la secuencia `mobile` completa, sus 300 frames de 352×288 RGB (`mobile_352x288x30x420x300.mp4`). La curva debe tener al menos 6 puntos, que cubran tasas bajas, medias y altas (véase `tools/collect_RD.ipynb`), todos con GOPs de 16 frames (`-G 16`). El archivo tiene una fila por punto y estas columnas (ejemplo):

   ```
   params,frames,width,height,bytes_total,bytes_payload,RMSE
   -q 8 -G 16 -M 16,300,352,288,4185321,4101233,4.7612
   ...
   ```

   - **`params`:** las opciones exactas usadas para ese punto.
   - **`frames`, `width` y `height`:** 300, 352 y 288.
   - **`bytes_total`, `bytes_payload` y `RMSE`:** los valores que muestra el decoder al terminar (`video_coding.CoDec.bye()`), en las líneas `Rate: … bytes`, `Rate without the headers of the files (payload): … bytes` y `Distortion: RMSE = …`.

   La tasa debe incluir todo lo que el decoder necesita: residuos, vectores de movimiento, modos de bloque y cualquier otra información auxiliar.

   Podéis comprobar que vuestro archivo es correcto con `tools/collect_RD.ipynb`, del repositorio de VCF, poniendo vuestra carpeta en `RD_DIR`.

## 2. Condiciones para evaluar la entrega
**La entrega no se evaluará hasta que cumpla todas estas condiciones.** Si falta alguna, se devolverá para que la corrijáis:
- **La primera celda del notebook contiene los nombres de todos los integrantes del grupo.**
- **Todo el código está en el notebook,** escrito con `%%writefile`, y el notebook se ejecuta de principio a fin, sin intervención manual, sobre una copia limpia de VCF.
- **El archivo CSV es válido** según `tools/collect_RD.ipynb`: los 300 frames de `mobile`, al menos 6 puntos y todos con `-G 16`, como figura en la columna `params`.

## 3. Criterios (total: 10 puntos)

### 3.1. Corrección y validación (2 puntos)
- **Las validaciones de la sección 8 de `TODO.md` funcionan:**
  - **bucle cerrado:** el decoder reconstruye exactamente los mismos frames que el encoder ha usado como referencia;
  - `IPP.py -G 1` da el mismo resultado que `III.py`;
  - una secuencia estática da P-frames casi gratis.

  Se valora que el notebook las compruebe en celdas propias.
- **El decoder solo necesita el code-stream,** sin datos del encoder fuera de los archivos `<-e>_*`.
- **La tasa es honesta:** toda la información auxiliar está en archivos que VCF cuenta.

### 3.2. Eficiencia R/D (3 puntos)
Se mide cuántas veces necesita el códec la tasa de H.264/AVC para la misma distorsión (BD-rate). Es la columna «Rate / H.264» de `tools/collect_RD.ipynb`. La tasa se mide **sin las cabeceras de los archivos** (*payload*).

El *GOP size* debe ser de 16 frames: un I-frame seguido de 15 P-frames. Con los 300 frames de `mobile` salen 18 GOPs completos y un último GOP de 12 frames. Se exige el mismo tamaño de GOP porque cambia mucho la tasa: con tamaños distintos, las curvas dejarían de ser comparables. La referencia, H.264/AVC, usa la misma estructura: GOPs de 16 frames, un frame de referencia y sin B-frames.

| Tasa respecto a H.264/AVC | Puntos |
|---|---|
| Hasta 1,5 veces | 3 |
| Hasta 2 veces | 2,5 |
| Hasta 3 veces | 2 |
| Hasta 4 veces | 1,5 |
| Hasta 6 veces | 1 |
| Más de 6 veces | 0,5 |

Como referencia, los dos ejemplos de `tools/RD_examples/` son dos configuraciones de un prototipo para IPP.py. Por ejemplo, uno sencillo, con vectores enteros, búsqueda completa y el pipeline por defecto, necesita 5,15 veces la tasa de H.264 (1 punto). La mejor configuración llega a 1,28 veces (3 puntos).

### 3.3. Reutilización e integración en VCF (2 puntos)
**Se penalizarán las implementaciones que no aprovechen todo lo posible los códecs que ya existen en VCF.** Por ejemplo:
- reimplementar una DCT, un cuantificador o un códec entrópico que VCF ya tiene;
- codificar los residuos con un pipeline propio en lugar de usar los códecs 2D a través de `encode_fn()` y `decode_fn()`, o de las opciones `-T`, `-t`, `-a`, `-f` y `-c`;
- no heredar de `video_coding.CoDec`, o no seguir sus convenciones: `-o`, `-e`, `-d`, `-N`, manifiesto y cálculo de la tasa.

Los módulos existentes de VCF no deben modificarse (el notebook solo escribe módulos nuevos). En cambio, **sí se permite crear códecs nuevos,** siempre que se integren en VCF como un módulo más, escrito también desde el notebook con `%%writefile`, que cualquier otro códec pueda usar. Un ejemplo es SCAAC: durante el desarrollo del prototipo de IPP se vio que los códecs entrópicos existentes no aprovechaban bien la estructura de los índices de cuantificación. En vez de programar un codificador dentro del códec de vídeo, se creó un códec entrópico nuevo, `SCAAC.py` (aritmético adaptativo con contextos). Se selecciona con `-c SCAAC` como cualquier otro, lo pueden usar tanto III como IPP, y tiene sus propios tests y su notebook. Con él, la tasa de III bajó alrededor de un 35 %.

| Nivel | Puntos |
|---|---|
| Usa los códecs de VCF en todo lo que puede, y lo nuevo está integrado como módulos reutilizables | 2 |
| Los usa en lo esencial, con alguna reimplementación innecesaria | 1 |
| Reimplementa partes importantes que VCF ya tiene | 0 |

### 3.4. Técnicas implementadas y su justificación (2 puntos)
**`TODO.md` es una guía orientativa, no una lista obligatoria.** Podéis aplicar cualquier otra técnica que mejore el códec. Se valora:
- que cada técnica esté justificada en el informe del notebook y que su aportación esté medida, con una curva o un BD-rate con y sin ella;
- también las técnicas que no funcionaron, si se explica por qué. En nuestro prototipo, por ejemplo, los bloques *skip* no compensaron, porque el residuo se codifica como una imagen completa.

No se valora el número de técnicas, sino su ganancia R/D que se demuestra con medidas.

### 3.5. Documentación (1 punto)
- **El notebook está ordenado:** primero los integrantes del grupo, luego los módulos, después las validaciones, luego la generación de la curva y por último el informe.
- **Las opciones nuevas aparecen en la ayuda** (`-h`) y no chocan con las de los módulos 2D.
- **El código es legible** y los parámetros tienen valores por defecto razonables.
