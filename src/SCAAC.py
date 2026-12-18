'''Spatial-context adaptive arithmetic coding (SCAAC).'''

# Each component (channel) of the image is coded independently with a
# range coder (constriction, https://bamler-lab.github.io/constriction)
# and adaptive probability models selected by a spatial context:
#
#   - The "center" of each component is its most frequent value (for
#     the quantization indexes of the transform coefficients, the
#     value that represents 0, usually 128). It is written in the
#     header.
#   - The context of a sample is formed by the (saturated) distances
#     to the center of its left (L), top (T) and top-right (TR)
#     neighbours: min(|L|, 2) + 3*min(|T|, 2) + 9*min(|TR|, 1), i.e.,
#     18 contexts. The neighbours outside the image are the center.
#     In this way, the samples surrounded by "zeros" (for example,
#     most of the high-frequency coefficients) use a model where the
#     "zero" is very likely, and the samples surrounded by large
#     values another one.
#   - Each context has an adaptive model: the count of a symbol is
#     incremented by INCREMENT each time it is coded (all the counts
#     start at 1).
#
# To use the vectorized coding of constriction (in Python, coding
# symbol by symbol would be very slow), the samples are coded by
# wavefronts: the samples (y, x) with the same x + 2y. The L, T and TR
# neighbours of a sample are in previous wavefronts, so the decoder
# can find the contexts of all the samples of a wavefront at the same
# time. The models are updated after each wavefront (in the encoder
# and in the decoder).
#
# Code-stream: header (see HEADER) + per component (min, max, center)
# + the words (uint32) of the range coder.
#
# The images must be of unsigned integers (uint8 or uint16), and the
# number of different values of each component (max - min + 1) must
# be <= MAX_ALPHABET.

import io
import struct
import logging
import numpy as np
import constriction # pip install constriction
import parser
import main
import entropy_image_coding as EIC

INCREMENT = 32
MAX_ALPHABET = 4096
# Saturation of |L|, |T| and |TR| in the context.
L_LEVELS, T_LEVELS, TR_LEVELS = 3, 3, 2
N_CONTEXTS = L_LEVELS*T_LEVELS*TR_LEVELS
MAGIC = b"SCA1"
HEADER = "<4sBBIII" # magic, bytes per sample, ndim, height, width, components
DTYPES = {1: np.uint8, 2: np.uint16}

def wavefronts(H, W):
    '''Indexes (rows, columns) of the samples of each wavefront (the
    samples with the same x + 2*y), in coding order.'''
    y, x = np.mgrid[0:H, 0:W]
    d = (x + 2*y).ravel()
    order = np.argsort(d, kind="stable")
    bounds = np.cumsum(np.bincount(d))[:-1]
    return [(y.ravel()[i], x.ravel()[i]) for i in np.split(order, bounds) if i.size]

def contexts(distances, rows, cols):
    '''Contexts of the samples (rows, cols), from the (absolute)
    distances to the center of their L, T and TR neighbours, stored in
    <distances>, padded with one row of zeros at the top and one column
    at each side (so the neighbours outside the image are 0).'''
    L = np.minimum(distances[rows + 1, cols], L_LEVELS - 1)
    T = np.minimum(distances[rows, cols + 1], T_LEVELS - 1)
    TR = np.minimum(distances[rows, cols + 2], TR_LEVELS - 1)
    return L + L_LEVELS*(T + T_LEVELS*TR)

class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".scaac"
        self.model_family = constriction.stream.model.Categorical(perfect=False)

    def encode_component(self, component, encoder):
        '''Codes a 2D array of symbols in [0, alphabet) and returns the
        center (most frequent symbol).'''
        H, W = component.shape
        alphabet = int(component.max()) + 1
        center = int(np.argmax(np.bincount(component.ravel())))
        distances = np.zeros((H + 1, W + 2), np.int64)
        distances[1:, 1:-1] = np.abs(component.astype(np.int64) - center)
        counts = np.ones((N_CONTEXTS, alphabet))
        for rows, cols in wavefronts(H, W):
            symbols = component[rows, cols].astype(np.int32)
            ctx = contexts(distances, rows, cols)
            encoder.encode(symbols, self.model_family, counts[ctx])
            np.add.at(counts, (ctx, symbols), INCREMENT)
        return center

    def decode_component(self, H, W, alphabet, center, decoder):
        component = np.empty((H, W), np.int64)
        distances = np.zeros((H + 1, W + 2), np.int64)
        counts = np.ones((N_CONTEXTS, alphabet))
        for rows, cols in wavefronts(H, W):
            ctx = contexts(distances, rows, cols)
            symbols = decoder.decode(self.model_family, counts[ctx])
            component[rows, cols] = symbols
            distances[rows + 1, cols + 1] = np.abs(symbols - center)
            np.add.at(counts, (ctx, symbols), INCREMENT)
        return component

    def compress_fn(self, img, fn):
        logging.debug(f"trace img={img}")
        if img.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"SCAAC only codes unsigned integer images (uint8 or uint16), but the input is {img.dtype}")
        if img.ndim not in (2, 3):
            raise ValueError(f"SCAAC codes 2D images (with or without components), but the input has shape {img.shape}")
        components = img[..., None] if img.ndim == 2 else img
        H, W, C = components.shape
        header = io.BytesIO()
        header.write(struct.pack(HEADER, MAGIC, img.itemsize, img.ndim, H, W, C))
        encoder = constriction.stream.queue.RangeEncoder()
        for c in range(C):
            component = components[..., c]
            minimum = int(component.min()) if component.size else 0
            maximum = int(component.max()) if component.size else 0
            if maximum - minimum + 1 > MAX_ALPHABET:
                raise ValueError(f"SCAAC codes components with up to {MAX_ALPHABET} different values, but the component {c} has values in [{minimum}, {maximum}]")
            center = minimum
            if maximum > minimum: # A constant component is not coded
                center += self.encode_component(component.astype(np.int64) - minimum, encoder)
            header.write(struct.pack("<III", minimum, maximum, center))
        compressed_img = io.BytesIO()
        compressed_img.write(header.getvalue())
        compressed_img.write(encoder.get_compressed().astype("<u4").tobytes())
        logging.info(f"Coded {H}x{W}x{C} samples in {compressed_img.tell()} bytes")
        return compressed_img

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)

    def decompress_fn(self, compressed_img, fn):
        compressed_img = bytes(compressed_img)
        header_size = struct.calcsize(HEADER)
        if len(compressed_img) < header_size or compressed_img[:4] != MAGIC:
            raise ValueError(f"{fn}{self.file_extension} is not a SCAAC code-stream")
        _, itemsize, ndim, H, W, C = struct.unpack_from(HEADER, compressed_img)
        offset = header_size
        params = []
        for c in range(C):
            params.append(struct.unpack_from("<III", compressed_img, offset))
            offset += 12
        words = np.frombuffer(compressed_img[offset:], dtype="<u4").astype(np.uint32)
        decoder = constriction.stream.queue.RangeDecoder(words)
        img = np.empty((H, W, C), DTYPES[itemsize])
        for c, (minimum, maximum, center) in enumerate(params):
            if maximum > minimum:
                img[..., c] = minimum + self.decode_component(H, W, maximum - minimum + 1, center - minimum, decoder)
            else:
                img[..., c] = minimum
        return img[..., 0] if ndim == 2 else img

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
