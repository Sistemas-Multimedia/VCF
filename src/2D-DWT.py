'''Exploiting spatial redundancy with the 2D dyadic Discrete Wavelet Transform.'''

import io
import struct
import itertools
from skimage import io as skimage_io # pip install scikit-image
import numpy as np
import pywt # pip install pywavelets
import os
import logging
import main
import parser
import importlib

#from DWT import color_dyadic_DWT as DWT
from DWT2D.color_dyadic_DWT import analyze as space_analyze # pip install "DWT2D @ git+https://github.com/vicente-gonzalez-ruiz/DWT2D"
from DWT2D.color_dyadic_DWT import synthesize as space_synthesize

import color_transform_functions # from_RGB() and to_RGB() depend on -t

default_levels = 5
default_DWT = "db5"
default_CT = "YCoCg"
default_subbands = "auto"

# Offsets added to the (signed) quantization indexes to store them as
# unsigned integers, and range of the indexes (see to_unsigned()).
OFFSET = 128
WIDE_OFFSET = 32768
WIDE_MIN = 16384
MIN_INDEX, MAX_INDEX = WIDE_MIN - WIDE_OFFSET, 32767

parser.parser_encode.add_argument("-l", "--levels", type=parser.int_or_str, help=f"Number of decomposition levels (default: {default_levels})", default=default_levels)
parser.parser_encode.add_argument("-w", "--wavelet", type=parser.int_or_str, help=f"Wavelet name (default: \"{default_DWT}\")", default=default_DWT)
parser.parser_encode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_encode.add_argument("-j", "--subbands", choices=("auto", "single", "separate"), help=f"Storage of the subbands: \"single\" writes a single 8-bit image per frame with all of them (only with -a deadzone), \"separate\" a file per subband (with 8 or 16 bits), and \"auto\" is \"single\" with -a deadzone and \"separate\" with the rest of quantizers. With \"single\", the quantization step of the subbands of the level l is at least 2**l, so a small part of the quality can be lost when -q is smaller than 2**levels (see -l). Use the same value in the encoder and in the decoder (default: {default_subbands})", default=default_subbands)

parser.parser_decode.add_argument("-l", "--levels", type=parser.int_or_str, help=f"Number of decomposition levels (default: {default_levels})", default=default_levels)
parser.parser_decode.add_argument("-w", "--wavelet", type=parser.int_or_str, help=f"Wavelet name (default: \"{default_DWT}\")", default=default_DWT)
parser.parser_decode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_decode.add_argument("-j", "--subbands", choices=("auto", "single", "separate"), help=f"Storage of the subbands: \"single\" writes a single 8-bit image per frame with all of them (only with -a deadzone), \"separate\" a file per subband (with 8 or 16 bits), and \"auto\" is \"single\" with -a deadzone and \"separate\" with the rest of quantizers. With \"single\", the quantization step of the subbands of the level l is at least 2**l, so a small part of the quality can be lost when -q is smaller than 2**levels (see -l). Use the same value in the encoder and in the decoder (default: {default_subbands})", default=default_subbands)

args = parser.parser.parse_known_args()[0]
CT = importlib.import_module(args.color_transform)
# Color transform selected with -t (before, YCoCg was always used).
from_RGB, to_RGB = color_transform_functions.get(args.color_transform, CT)

class CoDec(CT.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        self.levels = args.levels
        logging.info(f"levels = {self.levels}")
        #if self.encoding:
        self.wavelet = pywt.Wavelet(args.wavelet)
        #    with open(f"{args.output}_wavelet_name.txt", "w") as f:
        #        f.write(f"{args.wavelet}")
        #        logging.info(f"Written {args.output}_wavelet_name.txt")
        logging.info(f"wavelet={args.wavelet} ({self.wavelet})")
        #else:
        #    with open(f"{args.input}_wavelet_name.txt", "r") as f:
        #        wavelet_name = f.read()
        #        logging.info(f"Read wavelet = \"{wavelet_name}\" from {args.input}_wavelet_name.txt")
        #        self.wavelet = pywt.Wavelet(wavelet_name)
        #    logging.info(f"wavelet={wavelet_name} ({self.wavelet})")

        subbands = getattr(args, "subbands", default_subbands)
        if subbands == "auto":
            subbands = "single" if args.quantizer == "deadzone" else "separate"
        logging.info(f"subbands = {subbands}")
        self.single_image = subbands == "single"
        if self.single_image:
            if args.quantizer != "deadzone":
                raise ValueError(f"-j single needs the deadzone quantizer (-a deadzone), but -a is {args.quantizer}")
            # Maximum gain of the color transform (1 for YCoCg): the
            # range of the coefficients is proportional to it.
            corners = np.array(list(itertools.product((-128, 127), repeat=3)), np.float32)[None]
            self.CT_gain = max(1.0, round(float(np.abs(from_RGB(corners)).max())/128, 2))

    def encode_fn(self, in_fn, out_fn):
        logging.debug("trace")
        if self.single_image:
            return self.encode_single_fn(in_fn, out_fn)
        img = self.encode_read_fn(in_fn).astype(np.int16)
        self.write_shape(img.shape, out_fn)
        img_128 = img #- 128 # Reduce the max val in LL
        #print(img_128)
        CT_img = from_RGB(img_128)
        #print(CT_img)
        decom_img = space_analyze(CT_img, self.wavelet, self.levels)
        logging.debug(f"len(decom_img)={len(decom_img)}")
        decom_k = self.quantize_decom_fn(decom_img, out_fn)
        output_size = self.write_decom_fn(decom_k, out_fn)

        #k = self.quantize(CT_img)
        #logging.debug(f"k.shape={k.shape}, k.type={k.dtype}")
        #k[..., 1] += 128
        #k[..., 2] += 128
        #compressed_k = self.compress(k.astype(np.uint8))
        #self.encode_write(compressed_k)

        #self.BPP = (self.total_output_size*8)/(img.shape[0]*img.shape[1])
        #return rate
        return output_size

    def decode_fn(self, in_fn, out_fn):
        logging.debug("trace")
        self.check_storage(in_fn)
        if self.single_image:
            return self.decode_single_fn(in_fn, out_fn)
        decom_k = self.read_decom_fn(in_fn)
        decom_y = decom_k
        decom_y = self.dequantize_decom_fn(decom_k, in_fn)
        CT_y = space_synthesize(decom_y, self.wavelet, self.levels)

        #compressed_k = self.decode_read()
        #k = self.decompress(compressed_k).astype(np.int16)
        #logging.debug(f"k.shape={k.shape}, k.type={k.dtype}")
        #k[..., 1] -= 128
        #k[..., 2] -= 128
        #CT_y = self.dequantize(k)
        
        y_128 = to_RGB(CT_y)
        y = y_128# + 128
        # With odd sizes, the synthesis generates an additional row
        # or column. The code-streams generated before <in_fn>_shape.bin
        # was written are not cropped.
        if os.path.isfile(f"{in_fn}_shape.bin"):
            height, width = self.read_shape(in_fn)
            y = y[:height, :width]
        y = CT.CoDec.filter(self, y)
        y = np.clip(y, 0, 255).astype(np.uint8)
        output_size = self.decode_write_fn(y, out_fn)
        self.BPP = (self.total_input_size*8)/(y.shape[0]*y.shape[1])
        #return rate
        return output_size

    def write_shape(self, shape, fn):
        '''Writes the dimensions of the image in <fn>_shape.bin (as in
        2D-DCT).'''
        with open(f"{fn}_shape.bin", "wb") as f:
            f.write(struct.pack("iii", *shape))

    def read_shape(self, fn):
        '''Returns the height and the width written by write_shape().'''
        with open(f"{fn}_shape.bin", "rb") as f:
            return struct.unpack("iii", f.read(12))[:2]

    def check_storage(self, fn):
        '''Raises an error if the code-stream <fn> was generated with
        the other value of -j (for example, before -j existed, the
        subbands were always stored in separate files).'''
        names = {"single": f"{fn}{self.file_extension}",
                 "separate": f"{fn}_LL_{self.levels}{self.file_extension}"}
        current, other = ("single", "separate") if self.single_image else ("separate", "single")
        if not os.path.isfile(names[current]) and os.path.isfile(names[other]):
            raise FileNotFoundError(f"{names[current]} not found, but {names[other]} exists: use -j {other}")

    def scale_decom(self, decom, inverse=False):
        '''With -j single, the indexes must be in [-128, 127]. The
        wavelets are (approximately) orthonormal, so the range of the
        coefficients of the level l is ~2**l times the one of the
        samples ([-128, 127]), and their quantization step must be at
        least 2**l. Dividing the coefficients by step/q, the quantizer
        (with step q) works as if its step were step.'''
        def scale(subband, level):
            q = self.args.QSS
            factor = max(q, self.CT_gain*2**level)/q
            return subband*factor if inverse else subband/factor
        return [scale(decom[0], self.levels)] + [
            tuple(scale(subband, self.levels - i) for subband in resolution)
            for i, resolution in enumerate(decom[1:])]

    def encode_single_fn(self, in_fn, out_fn):
        '''Writes the indexes of all the subbands in a single 8-bit
        image (-j single):

          +----+----+---------+
          | LL | LH |         |
          +----+----+   LH    |
          | HL | HH |         |
          +----+----+---------+
          |         |         |
          |   HL    |   HH    |
          |         |         |
          +---------+---------+

        The dimensions of the input are written in <out_fn>_shape.bin
        (as in 2D-DCT), because the image is padded to a multiple of
        2**levels (replicating the last row and column).'''
        img = self.encode_read_fn(in_fn)
        if img.ndim != 3:
            raise ValueError(f"-j single needs a color image, but {in_fn} has shape {img.shape}")
        self.write_shape(img.shape, out_fn)
        unit = 2**self.levels
        img = np.pad(img, ((0, -img.shape[0] % unit), (0, -img.shape[1] % unit), (0, 0)), mode="edge")
        CT_img = from_RGB(img.astype(np.int16) - 128)
        decom = self.scale_decom(space_analyze(CT_img, self.wavelet, self.levels))
        decom_k = self.quantize_decom_fn(decom, out_fn)
        k = decom_k[0]
        for LH, HL, HH in decom_k[1:]:
            k = np.vstack((np.hstack((k, LH)), np.hstack((HL, HH))))
        # The range of the coefficients is not exact: a few of them
        # can exceed it (with db5, ~1 per image).
        clipped = np.count_nonzero((k < -128) | (k > 127))
        if clipped:
            logging.log(logging.WARNING if clipped > k.size/1000 else logging.INFO,
                        f"{out_fn}: {clipped} of {k.size} indexes out of [-128, 127] (range [{k.min()}, {k.max()}]), clipped")
        k = (np.clip(k, -128, 127) + 128).astype(np.uint8)
        return self.encode_write_fn(self.compress(k), out_fn)

    def decode_single_fn(self, in_fn, out_fn):
        '''Inverse of encode_single_fn().'''
        k = self.decompress(self.decode_read_fn(in_fn)).astype(np.int32) - 128
        height, width = self.read_shape(in_fn)
        rows, cols = k.shape[0] >> self.levels, k.shape[1] >> self.levels
        decom_k = [k[:rows, :cols]]
        for _ in range(self.levels):
            decom_k.append((k[:rows, cols:2*cols], k[rows:2*rows, :cols], k[rows:2*rows, cols:2*cols]))
            rows, cols = 2*rows, 2*cols
        decom_y = self.scale_decom(self.dequantize_decom_fn(decom_k, in_fn), inverse=True)
        y = to_RGB(space_synthesize(decom_y, self.wavelet, self.levels)) + 128
        y = CT.CoDec.filter(self, y[:height, :width])
        y = np.clip(y, 0, 255).astype(np.uint8)
        output_size = self.decode_write_fn(y, out_fn)
        self.BPP = (self.total_input_size*8)/(y.shape[0]*y.shape[1])
        return output_size

    def encode(self):
        return self.encode_fn(
            in_fn=self.args.original,
            out_fn=self.args.encoded)

    def decode(self):
        return self.decode_fn(
            in_fn=self.args.encoded,
            out_fn=self.args.decoded)

    def quantize_decom_fn(self, decom, fn):
        logging.debug("trace")
        logging.debug(f"trace decom = {decom}")
        logging.debug(f"trace fn = {fn}")
        #print(decom[0])
        fn_subband = f"{fn}_LL_{self.levels}"
        LL_k = super().quantize_fn(decom[0], fn_subband)
        #LL_k[..., 1] += 128
        #LL_k[..., 2] += 128
        decom_k = [LL_k]
        resolution_index = self.levels
        for spatial_resolution in decom[1:]:
            subband_names = ["LH", "HL", "HH"]
            subband_index = 0
            spatial_resolution_k = []
            for subband in spatial_resolution:
                subband_name = subband_names[subband_index]
                fn_subband = f"{fn}_{subband_name}_{resolution_index}"
                subband_k = super().quantize_fn(subband, fn_subband)
                #subband_k += 128
                spatial_resolution_k.append(subband_k)
                subband_index += 1
            decom_k.append(tuple(spatial_resolution_k))
            resolution_index -= 1
        return decom_k

    def dequantize_decom_fn(self, decom_k, fn):
        logging.debug("trace")
        logging.debug(f"trace decom_k = {decom_k}")
        logging.debug(f"trace fn = {fn}")
        LL_k = decom_k[0]
        #LL_k[..., 1] -= 128
        #LL_k[..., 2] -= 128
        resolution_index = self.levels
        fn_subband = f"{fn}_LL_{self.levels}"
        decom_y = [super().dequantize_fn(LL_k, fn_subband)]
        for spatial_resolution_k in decom_k[1:]:
            subband_names = ["LH", "HL", "HH"]
            subband_index = 0
            spatial_resolution_y = []
            for subband_k in spatial_resolution_k:
                subband_name = subband_names[subband_index]
                #subband_k -= 128
                fn_subband = f"{fn}_{subband_name}_{resolution_index}"
                subband_y = super().dequantize_fn(subband_k, fn_subband)
                spatial_resolution_y.append(subband_y)
                subband_index += 1
            decom_y.append(tuple(spatial_resolution_y))
            resolution_index -= 1
        return decom_y

    def to_unsigned(self, subband, dtype, fn):
        '''Converts the indexes of a subband to the smallest unsigned
        type, starting at <dtype>, that can represent them. The
        indexes are shifted OFFSET (the high-frequency subbands are
        usually stored with 8 bits), or, if there are indexes smaller
        than -OFFSET, WIDE_OFFSET, using 16 bits (before, they were
        saturated to -OFFSET). In the second case all the stored
        values are >= WIDE_MIN, and in the first one at least one of
        them is smaller, so the decoder can find the offset (see
        to_signed()). Indexes out of [MIN_INDEX, MAX_INDEX] are
        saturated (with a warning).'''
        subband = subband.astype(np.int64)
        min_val, max_val = np.min(subband), np.max(subband)
        if min_val < MIN_INDEX or max_val > MAX_INDEX:
            logging.warning(f"{fn}: indexes out of [{MIN_INDEX}, {MAX_INDEX}] (range [{min_val}, {max_val}]), saturated")
            subband = np.clip(subband, MIN_INDEX, MAX_INDEX)
            min_val, max_val = np.min(subband), np.max(subband)
        if min_val < -OFFSET or min_val + OFFSET >= WIDE_MIN:
            logging.info(f"{fn}: indexes in the range [{min_val}, {max_val}], using 16 bits and an offset of {WIDE_OFFSET}")
            return (subband + WIDE_OFFSET).astype(np.uint16)
        subband += OFFSET
        if dtype == np.uint8 and max_val + OFFSET <= 255:
            return subband.astype(np.uint8)
        if dtype == np.uint8:
            logging.info(f"{fn}: indexes in the range [{min_val}, {max_val}], using 16 bits")
        return subband.astype(np.uint16)

    def to_signed(self, subband):
        '''Inverse of to_unsigned(). It also decodes the code-streams
        generated before WIDE_OFFSET existed.'''
        wide = subband.dtype == np.uint16 and np.min(subband) >= WIDE_MIN
        return (subband.astype(np.int32) - (WIDE_OFFSET if wide else OFFSET)).astype(np.int16)

    def write_decom_fn(self, decom, fn):
        logging.debug("trace")
        logging.debug(f"decom = {decom}")
        logging.debug(f"trace fn = {fn}")
        LL = decom[0]
        #fn_without_extension = fn.split('.')[0] # Creo que esto se puede quitar ########################################################################################
        #fn_subband = f"{fn_without_extension}_LL_{self.levels}"
        fn_subband = f"{fn}_LL_{self.levels}"
        #LL = io.BytesIO(LL)
        #print(np.max(LL), np.min(LL))
        #LL = self.compress(LL.astype(np.uint8))
        LL = self.compress(self.to_unsigned(LL, np.uint16, fn_subband))
        #LL = self.compress(LL.astype(np.int16))
        output_size = self.encode_write_fn(LL, fn_subband)
        resolution_index = self.levels
        #aux_decom = [decom[0][..., 0]] # Used for computing slices
        for spatial_resolution in decom[1:]:
            subband_names = ["LH", "HL", "HH"]
            subband_index = 0
            #aux_resol = [] # Used for computing slices
            for subband_name in subband_names:
                #fn_subband = f"{fn_without_extension}_{subband_name}_{resolution_index}"
                fn_subband = f"{fn}_{subband_name}_{resolution_index}"
                #SP = io.BytesIO(spatial_resolution[subband_index])
                subband = spatial_resolution[subband_index]
                SP = self.compress(self.to_unsigned(subband, np.uint8, fn_subband))
                #SP = self.compress_fn(spatial_resolution[subband_index].astype(np.uint8), fn)
                #SP = self.compress(spatial_resolution[subband_index].astype(np.uint16))
                #SP = self.compress(spatial_resolution[subband_index].astype(np.int16))
                output_size += self.encode_write_fn(SP, fn_subband)
                #aux_resol.append(spatial_resolution[subband_index][..., 0])
                subband_index += 1
            resolution_index -= 1
            #aux_decom.append(tuple(aux_resol))
        #self.slices = pywt.coeffs_to_array(aux_decom)[1]
        #return slices
        return output_size

    def read_decom_fn(self, fn):
        logging.debug("trace")
        logging.debug(f"fn = {fn}")
        #fn_without_extension = fn.split('.')[0] #############################3
        #fn_subband = f"{fn_without_extension}_LL_{self.levels}"
        fn_subband = f"{fn}_LL_{self.levels}"
        LL = self.decode_read_fn(fn_subband)
        #LL = self.decompress_fn(LL, fn).astype(np.int16)
        LL = self.to_signed(self.decompress(LL))
        #LL = self.decompress(LL).astype(np.uint16)
        decom = [LL]
        resolution_index = self.levels
        for l in range(self.levels, 0, -1):
            subband_names = ["LH", "HL", "HH"]
            spatial_resolution = []
            for subband_name in subband_names:
                #fn_subband = f"{fn_without_extension}_{subband_name}_{resolution_index}"
                fn_subband = f"{fn}_{subband_name}_{resolution_index}"
                subband = self.decode_read_fn(fn_subband)
                #subband = self.decompress_fn(subband, fn).astype(np.int16)
                subband = self.to_signed(self.decompress(subband))
                spatial_resolution.append(subband)
            decom.append(tuple(spatial_resolution))
            resolution_index -= 1
        return decom

    '''
    def __save_fn(self, img, fn):
        io.imsave(fn, img, check_contrast=False)
        self.required_bytes = os.path.getsize(fn)
        logging.info(f"Written {self.required_bytes} bytes in {fn}")

    def __read_fn(self, fn):
        img = io.imread(fn)
        logging.info(f"Read {fn} of shape {img.shape}")
        return img
    '''

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
