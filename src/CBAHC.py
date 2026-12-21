'''Context-based adaptive Huffman coding (CBAHC).'''

import io
import numpy as np
import main
import logging
import parser

# Añadimos el parámetro --order al parser
default_order = 0
parser.parser_encode.add_argument("--order", type=int, help=f"Context model order (default: {default_order})", default=default_order)
parser.parser_decode.add_argument("--order", type=int, help=f"Context model order (default: {default_order})", default=default_order)

# Contextos espaciales opcionales para imágenes
parser.parser_encode.add_argument(
    "--spatial",
    action="store_true",
    help="Utiliza contextos espaciales para los órdenes 3 a 6 (desactivado por defecto)"
)

import entropy_image_coding as EIC
import gzip
import pickle
import os
import math
from bitarray import bitarray
import heapq
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List, Union

@dataclass
class _Node:
    """Nodo del árbol de Huffman. Puede ser hoja (con símbolo) o nodo interno."""
    freq: int  # Frecuencia acumulada
    sym: Optional[int] = None  # Símbolo si es hoja, None si es nodo interno
    left: Optional["_Node"] = None  # Hijo izquierdo
    right: Optional["_Node"] = None  # Hijo derecho


def _build_huffman_tree_from_freq(freqs: Dict[int, int]) -> _Node:
    """
    Construye el árbol de Huffman a partir de las frecuencias de los símbolos.
    Usa un heap (cola de prioridad) para combinar los nodos de menor frecuencia.

    """
    heap: List[Tuple[int, int, _Node]] = []
    uid = 0

    # Creamos una hoja por cada símbolo
    for sym, f in freqs.items():
        heapq.heappush(heap, (f, uid, _Node(freq=f, sym=sym)))
        uid += 1

    if not heap:
        raise ValueError("Empty frequency table")

    # si solo hay 1 símbolo, necesitamos al menos 1 bit,y
    # para que el código tenga al menos 1 bit
    if len(heap) == 1:
        f, _, only = heap[0]
        dummy = _Node(freq=0, sym=None)
        return _Node(freq=f, left=dummy, right=only)

    # Combinamos los dos nodos de menor frecuencia hasta tener uno solo (la raíz)
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)  # Nodo con menor frecuencia
        f2, _, n2 = heapq.heappop(heap)  # Segundo nodo con menor frecuencia
        parent = _Node(freq=f1 + f2, left=n1, right=n2)  # Combinamos
        heapq.heappush(heap, (parent.freq, uid, parent))
        uid += 1

    return heap[0][2]


def _build_codebook(root: _Node) -> Dict[int, bitarray]:
    """
    Recorre el árbol y genera los códigos: izquierda=0, derecha=1

    """
    codes: Dict[int, bitarray] = {}

    def dfs(node: _Node, path: bitarray) -> None:
        # Llegamos a una hoja y guardamos el código
        if node.sym is not None:
            if len(path) == 0:
                codes[node.sym] = bitarray("0")  # caso 1 símbolo
            else:
                codes[node.sym] = path.copy()
            return

        # Nodo interno → seguir bajando
        assert node.left is not None and node.right is not None
        path.append(False)  # Izquierda = 0
        dfs(node.left, path)
        path.pop()
        path.append(True)   # Derecha = 1
        dfs(node.right, path)
        path.pop()

    dfs(root, bitarray())
    return codes


def _decode_one_symbol(bits: bitarray, start_idx: int, root: _Node) -> Tuple[int, int]:
    """
    Lee bits hasta llegar a una hoja del árbol. Devuelve el símbolo
    decodificado y dónde seguir leyendo.
    """
    node = root
    i = start_idx

    # Navegamos por el árbol hasta encontrar una hoja
    while node.sym is None:
        if i >= len(bits):
            raise ValueError("Truncated bitstream while decoding")
        b = bits[i]  # Leemos el siguiente bit
        i += 1
        node = node.right if b else node.left  # 1=derecha, 0=izquierda
        if node is None:
            raise ValueError("Invalid bitstream (null branch)")

    return node.sym, i


class _ContextModel:
    """
    Modelo probabilístico que mantiene contadores de frecuencia por contexto.
    El contexto contiene símbolos anteriores o vecinos espaciales.
    Usa suavizado de Laplace: todos los símbolos empiezan con frecuencia 1.
    """
    PAD = 256  # relleno inicial del contexto

    def __init__(self, order: int, alphabet_size: int = 256) -> None:
        if order < 0:
            raise ValueError("order must be >= 0")
        self.order = order  # Número de símbolos previos que forman el contexto
        self.alphabet = list(range(alphabet_size))  # Alfabeto de símbolos (0-255)
        self._base = {s: 1 for s in self.alphabet}  # Suavizado: todos empiezan con frec=1
        # Un símbolo para contextos vistos una vez, tabla al reutilizarlos.
        self._counts: Dict[Tuple[int, ...], Union[int, Dict[int, int]]] = {}

        # Todos los contextos nuevos tienen las mismas frecuencias.
        self._initial_tree = _build_huffman_tree_from_freq(self._base)
        self._initial_codebook = None

    def ctx_init(self) -> List[int]:
        return [self.PAD] * self.order

    def tree(self, ctx: Tuple[int, ...]) -> _Node:
        """Reutiliza el árbol inicial para contextos nuevos."""
        if ctx not in self._counts:
            return self._initial_tree

        return _build_huffman_tree_from_freq(self.freqs(ctx))

    def codebook(self, ctx: Tuple[int, ...]) -> Dict[int, bitarray]:
        """Genera el libro inicial una sola vez durante la codificación."""
        if ctx not in self._counts:
            if self._initial_codebook is None:
                self._initial_codebook = _build_codebook(self._initial_tree)
            return self._initial_codebook

        return _build_codebook(self.tree(ctx))

    def freqs(self, ctx: Tuple[int, ...]) -> Dict[int, int]:
        """Materializa la tabla conservando el orden de desempate de Huffman."""
        estado = self._counts.get(ctx)
        if isinstance(estado, dict):
            return estado

        tabla = self._base.copy()
        if estado is not None:
            tabla[estado] += 1
        self._counts[ctx] = tabla
        return tabla

    def update(self, ctx: Tuple[int, ...], sym: int) -> None:
        """Guarda el primer símbolo y aplaza la creación de la tabla."""
        if ctx not in self._counts:
            self._counts[ctx] = int(sym)
        else:
            self.freqs(ctx)[sym] += 1


def _spatial_context(symbols, index: int, shape, order: int) -> Tuple[int, ...]:
    """
    Obtiene el contexto espacial de un símbolo en orden raster.

    Orden 3: superior izquierdo, superior e izquierdo.
    Orden 4: superior izquierdo, superior, superior derecho e izquierdo.
    Orden 5: añade el segundo vecino izquierdo.
    Orden 6: añade el segundo vecino superior.

    Los vecinos fuera de la imagen se sustituyen por PAD.
    En imágenes multicanal se utilizan vecinos del mismo canal.
    """
    if order not in (3, 4, 5, 6):
        raise ValueError("El contexto espacial requiere un orden entre 3 y 6")

    if len(shape) not in (2, 3):
        raise ValueError("El contexto espacial requiere una imagen de dos o tres dimensiones")

    width = shape[1]
    channels = shape[2] if len(shape) == 3 else 1
    stride = width * channels

    # Posición del píxel dentro de la imagen
    row, col = divmod(index // channels, width)

    pad = _ContextModel.PAD

    # Vecinos disponibles durante la decodificación
    left = symbols[index - channels] if col > 0 else pad
    above = symbols[index - stride] if row > 0 else pad

    above_left = (
        symbols[index - stride - channels]
        if row > 0 and col > 0 else pad
    )

    if order == 3:
        return (above_left, above, left)

    above_right = (
        symbols[index - stride + channels]
        if row > 0 and col < width - 1 else pad
    )

    contexto = (above_left, above, above_right, left)

    if order == 4:
        return contexto

    # Segundo vecino izquierdo, dentro del mismo canal.
    left_two = (
        symbols[index - 2 * channels]
        if col >= 2 else pad
    )

    if order == 5:
        return contexto + (left_two,)

    # Segundo vecino superior, disponible durante la decodificación.
    above_two = (
        symbols[index - 2 * stride]
        if row >= 2 else pad
    )

    return contexto + (left_two, above_two)


# El bit superior del primer campo identifica el modo espacial.
# Los flujos lineales conservan su cabecera original.
_SPATIAL_FLAG = 1 << 31


def _header(shape, order: int, nbits: int, spatial: bool = False) -> bytes:
    """Guarda dimensiones, modo de contexto, orden y bits útiles."""
    num_dims = len(shape)
    if spatial:
        num_dims |= _SPATIAL_FLAG

    return (np.array([num_dims, *shape, order], dtype=np.uint32).tobytes()
            + np.array([nbits], dtype=np.uint64).tobytes())


def _read_header(f):
    """Lee cabeceras lineales originales y cabeceras espaciales."""
    field = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
    spatial = bool(field & _SPATIAL_FLAG)
    num_dims = field & ~_SPATIAL_FLAG

    if spatial and num_dims not in (2, 3):
        raise ValueError("Dimensiones de imagen no válidas para el contexto espacial")

    shape = tuple(int(x) for x in np.frombuffer(
        f.read(4 * num_dims), dtype=np.uint32
    ))
    order = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
    nbits = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])

    if spatial and order not in (3, 4, 5, 6):
        raise ValueError("Orden de contexto espacial no válido")

    return shape, order, nbits, spatial


class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".huf"

        # Obtenemos el orden del modelo desde los argumentos
        self.order = int(getattr(args, "order", 0))
        if self.order < 0:
            raise ValueError("order must be >= 0")

        # El modelo espacial es opcional
        self.spatial = bool(getattr(args, "spatial", False))

        if self.spatial and self.order not in (3, 4, 5, 6):
            raise ValueError("El contexto espacial requiere un orden entre 3 y 6")

    def compress_fn(self, img, fn):
        logging.debug(f"trace img.shape={img.shape}, dtype={img.dtype}")
        compressed_img = io.BytesIO()

        # Aplanar imagen a bytes (el alfabeto es de 8 bits)
        if img.size and (np.min(img) < 0 or np.max(img) > 255):
            raise ValueError(f"CBAHC only codes 8-bit symbols (range [0, 255]), but the input has range [{np.min(img)}, {np.max(img)}]")
        flattened = img.flatten().astype(np.uint8).tolist()

        # Creamos el modelo adaptativo
        model = _ContextModel(order=self.order, alphabet_size=256)
        ctx_list = [] if self.spatial else model.ctx_init()

        out_bits = bitarray(endian="big")  # Aquí guardamos todos los bits codificados

        # Codificar cada símbolo en orden raster
        for index, s in enumerate(flattened):
            if self.spatial:
                ctx = _spatial_context(flattened, index, img.shape, self.order)
            else:
                ctx = tuple(ctx_list)

            # Reutilizar el libro inicial si el contexto es nuevo
            codebook = model.codebook(ctx)

            # Añadimos el código del símbolo al bitstream
            out_bits.extend(codebook[int(s)])

            # Actualizar frecuencias y deslizar contexto
            model.update(ctx, int(s))

            if not self.spatial and self.order > 0:
                ctx_list.pop(0)
                ctx_list.append(int(s))

        # Code-stream: <cabecera> <bits>, con cabecera = número de
        # dimensiones con indicador espacial (uint32), dimensiones,
        # orden (uint32) y
        # número exacto de bits (uint64). Antes, la cabecera se guardaba
        # en {fn}_adaptive_huffman_tree.pkl.gz, pero las transformadas
        # espaciales llaman a compress() sin fn, por lo que todas las
        # subbandas (2D-DWT) y frames (III) compartían el mismo fichero.
        compressed_img.write(
            _header(img.shape, self.order, len(out_bits), self.spatial)
        )
        compressed_img.write(out_bits.tobytes())
        logging.info(f"Encoded {len(flattened)} symbols in {len(out_bits)} bits")

        return compressed_img

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)

    def decompress_fn(self, compressed_img, fn):
        compressed_img = io.BytesIO(compressed_img)

        # Cargar la cabecera (ver compress_fn())
        shape, order, nbits, spatial = _read_header(compressed_img)

        # Cargar y recortar padding
        bits = bitarray(endian="big")
        bits.frombytes(compressed_img.read())

        # Quitamos los bits de padding que se añadieron al final
        if nbits < len(bits):
            bits = bits[:nbits]

        total_symbols = int(math.prod(shape))  # Cuántos píxeles tenemos que decodificar

        # Creamos el mismo modelo que en la codificación
        model = _ContextModel(order=order, alphabet_size=256)
        ctx_list = [] if spatial else model.ctx_init()

        decoded = []
        idx = 0

        # Decodificar símbolo por símbolo (mismo proceso que encoder)
        for index in range(total_symbols):
            if spatial:
                ctx = _spatial_context(decoded, index, shape, order)
            else:
                ctx = tuple(ctx_list)

            # Usar el mismo árbol que el codificador
            tree = model.tree(ctx)

            sym, idx = _decode_one_symbol(bits, idx, tree)
            decoded.append(sym)

            # Actualizamos el modelo igual que hizo el codificador
            model.update(ctx, sym)

            if not spatial and order > 0:
                ctx_list.pop(0)
                ctx_list.append(sym)

        # Reconstruimos la imagen con las dimensiones originales
        img = np.array(decoded, dtype=np.uint8).reshape(shape)
        return img

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)


if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
