# Visual Coding Framework
A programming environment to test and develop image and video compression algorithms.

## Codecs organization and [parameters]

| Stage | Flag | Options (`*` = default) |
| :--- | :---: | :--- |
| **temporal transforms** | | [III](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/III.ipynb) `[N]`, IPP `[N,G,M,S,...]`, IBP, MCTF |
| **spatial transforms** | `-T` | [2D-DCT*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DCT.ipynb) `[B,p,L,x,D]`, [2D-DWT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DWT.ipynb) `[l,w,j]`, [2D-KLT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-KLT.ipynb) `[B,x]`, [2D-MDCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-MDCT.ipynb) `[B,x]`, [2D-LBT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-LBT.ipynb), [no_spatial_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_spatial_transform.ipynb) |
| **color transforms** | `-t` | [YCoCg*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCoCg.ipynb), [YCrCb](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCrCb.ipynb), [color-DCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-DCT.ipynb), [no_color_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_color_transform.ipynb) |
| **quantizers** | `-a` | [deadzone*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/deadzone.ipynb) `[q,r]`, [LloydMax](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/LloydMax.ipynb) `[q,m,n]`, [VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/VQ.ipynb) `[q,b]`, [color-VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-VQ.ipynb) `[q]` |
| **decoding filters** | `-f` | [no_filter*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_filter.ipynb), [gaussian_blur](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/gaussian_blur.ipynb) `[s]`, [NLM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/NLM.ipynb) `[H,t,s]`, [BM3D](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/BM3D.ipynb) `[s]` |
| **entropy codecs** | `-c` | [z_lib](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/zlib.ipynb) `[o,e]`, [TIFF*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/TIFF.ipynb) `[o,e]`, [PNG](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNG.ipynb) `[o,e]`, [Huffman](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/Huffman.ipynb) `[o,e]`, [PNM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNM.ipynb) `[o,e]`, [CBAHC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAHC.ipynb) `[--order,--spatial,o,e]`, [CBAAC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAAC.ipynb) `[--order,o,e]`, [SCAAC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/SCAAC.ipynb) `[o,e]` |

## Install and configuration

      python -m venv ~/envs/VCF
      git clone git@github.com:Sistemas-Multimedia/VCF.git
      cd VCF
      source ~/envs/VCF/bin/activate
      pip install -r requirements.txt

[FFmpeg](https://ffmpeg.org) (with libx264) is also needed to extract the images of the videos and by `H264.py` (the H.264/AVC reference used to compare the video codecs). For example, `sudo apt install ffmpeg` (Debian/Ubuntu) or `sudo pacman -S ffmpeg` (Arch/Manjaro). It is already installed in Colab.

## Usage examples

### Image coding

      cd src
      python PNG.py encode
      display /tmp/encoded.png
      python PNG.py decode
      display /tmp/decoded.png

#### Codificación Huffman adaptativa basada en contextos (CBAHC)

CBAHC utiliza un modelo de contexto lineal de forma predeterminada (`--order 0`). La opción `--spatial` permite utilizar contextos espaciales de órdenes 3, 4, 5 y 6.

La imagen se recorre de izquierda a derecha y de arriba abajo. Cada contexto utiliza exclusivamente vecinos que el decodificador ya conoce.

| Orden | Vecinos utilizados |
| :---: | :--- |
| 3 | Superior izquierdo, superior e izquierdo. |
| 4 | Superior izquierdo, superior, superior derecho e izquierdo. |
| 5 | Los vecinos del orden 4 y el segundo vecino izquierdo. |
| 6 | Los vecinos del orden 5 y el segundo vecino superior. |

Los órdenes 3 y 4 siguen la disposición espacial propuesta en los [apuntes de codificación de entropía de Sistemas Multimedia](https://sistemas-multimedia.github.io/contents/entropy_coding/). Los órdenes 5 y 6 amplían esta disposición con vecinos adicionales disponibles durante la decodificación.

En imágenes multicanal, los vecinos pertenecen al mismo canal. Cuando un vecino se encuentra fuera de los límites de la imagen, se utiliza un símbolo de relleno (`PAD = 256`).

Desde el directorio `src`, con una imagen de entrada en `/tmp/original.png`, se pueden ejecutar los siguientes ejemplos.

**Contexto espacial de orden 3**

      python CBAHC.py encode --order 3 --spatial -e /tmp/cbahc_3
      python CBAHC.py decode -e /tmp/cbahc_3 -d /tmp/cbahc_3_decoded.png

**Contexto espacial de orden 4**

      python CBAHC.py encode --order 4 --spatial -e /tmp/cbahc_4
      python CBAHC.py decode -e /tmp/cbahc_4 -d /tmp/cbahc_4_decoded.png

**Contexto espacial de orden 5**

      python CBAHC.py encode --order 5 --spatial -e /tmp/cbahc_5
      python CBAHC.py decode -e /tmp/cbahc_5 -d /tmp/cbahc_5_decoded.png

**Contexto espacial de orden 6**

      python CBAHC.py encode --order 6 --spatial -e /tmp/cbahc_6
      python CBAHC.py decode -e /tmp/cbahc_6 -d /tmp/cbahc_6_decoded.png

**Compatibilidad**

El decodificador recupera automáticamente el orden y el modo de contexto desde la cabecera del flujo comprimido. El indicador espacial se almacena en el bit más significativo del campo que contiene el número de dimensiones, sin aumentar el tamaño de la cabecera.

Se mantiene la compatibilidad con los archivos generados anteriormente mediante el modelo lineal.

**Optimizaciones de tiempo y memoria**

Todos los contextos nuevos parten de las mismas frecuencias iniciales debido al suavizado de Laplace. Esto permite reutilizar el árbol de Huffman inicial y, durante la codificación, su libro de códigos.

Para reducir el consumo de memoria, se almacena únicamente el primer símbolo observado de cada contexto. La tabla completa de frecuencias se crea cuando el contexto vuelve a utilizarse, conservando las observaciones anteriores y el orden de desempate del algoritmo de Huffman.

**Consideraciones sobre el orden del contexto**

Al aumentar el orden del contexto pueden disminuir las oportunidades de reutilización y la cantidad de observaciones disponibles para estimar las frecuencias. Por este motivo, un orden superior no garantiza una mejor compresión. La elección del orden depende de las características de la imagen y de los recursos disponibles.

### Video coding

III encodes each image of a sequence of PNG images (`/tmp/original_0000.png`, `/tmp/original_0001.png`, ...) independently with the selected 2D image codec. First, download a video and extract its first 32 frames:

      wget http://www.hpca.ual.es/~vruiz/videos/mobile_352x288x30x420x300.mp4 -P /tmp/
      ffmpeg -i /tmp/mobile_352x288x30x420x300.mp4 -frames:v 32 -start_number 0 /tmp/original_%04d.png
      cd src

Using the default pipeline (2D-DCT, YCoCg, deadzone and TIFF):

      python III.py encode
      python III.py decode
      ls /tmp/encoded_????.tif          # Code-stream of each frame
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DCT (YCrCb, deadzone quantization with step 64 and PNG):

      python III.py encode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG
      python III.py decode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG
      ls /tmp/encoded_????.png          # Code-stream of each frame
      cat /tmp/encoded_III.txt          # Manifest (number of frames, size, BPP, ...)
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT (3 levels of decomposition and TIFF, the default entropy codec):

      python III.py encode -T 2D-DWT -l 3
      python III.py decode -T 2D-DWT -l 3
      ls /tmp/encoded_????.tif          # One image with all the subbands per frame (use -j separate to get one file per subband)
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT with YCrCb, color vector quantization (16 clusters per subband) and PNG:

      python III.py encode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
      python III.py decode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
      ls /tmp/encoded_0000_*            # One .png and one codebook (_centroids.npz) per subband and frame
      ffplay -loop 0 /tmp/decoded_%04d.png

By default the first 32 images of the sequence are encoded (`-N` changes the number; if the sequence has fewer images, all of them are encoded). The decoder must use the same parameters as the encoder. The input images are read from `/tmp/original_NNNN.png` (`-o` changes the prefix), encoded frames are written to `/tmp/encoded_NNNN*` (`-e`) and decoded frames to `/tmp/decoded_NNNN.png` (`-d`).

