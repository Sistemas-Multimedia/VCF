# VCF (Visual Coding Framework)

## Forma de trabajo
- Responde en el idioma del mensaje (normalmente, español).
- Explica los cambios importantes antes de hacerlos.
- Una rama nueva por cambio. Commit, push y PR solo cuando se pidan.
- Tras fusionar un PR: comprobar que está en `origin/main`,
  actualizar `main` y borrar la rama.
- No añadir al repositorio archivos sin seguimiento sin preguntar.

## Tests (desde `src/`, con el entorno virtual de Python activado)
- `python test_image_codecs.py` (~1 min)
- `python test_III.py` (~6 min)
- No hay integración continua, por decisión propia.

## Arquitectura
- Cadena: `-T` transformada espacial → `-t` color → `-a` cuantificador
  → `-f` filtro (al decodificar) → `-c` códec de entropía.
- Cada códec 2D implementa `encode_fn(in_fn, out_fn)` y
  `decode_fn(in_fn, out_fn)`.
- Los índices de cuantificación se guardan en 8 bits: con la 2D-DCT,
  los pasos `-q` menores que 8 se desbordan.

## Convenciones
- Una opción nueva no cambia los resultados por defecto, salvo que se
  decida expresamente. Comprobar que las salidas son idénticas.
- Al añadir opciones, actualizar los tests y la tabla del README.
- En las celdas `%%bash` de los notebooks, usar `ffmpeg -nostdin`.

## Decisiones tomadas
- Sin bloques *skip* en IPP: no compensan, porque el residuo se
  codifica como una imagen.

## Relacionado
- Teoría: repositorio `Sistemas-Multimedia.github.io`.
