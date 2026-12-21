'''Unit tests of PNG.py (16-bit color images), Huffman.py and
CBAHC.py (self-contained code-streams), SCAAC.py (lossless coding), color-VQ.py (quantize_fn/dequantize_fn)
and of the import of the decoding filter in the quantizers. Run from src/:

    python test_image_codecs.py
'''

import io
import os
import sys
import logging
import tempfile
import importlib
import unittest
import numpy as np
import imageio.v3 as iio

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

# The VCF modules parse the command line when they are imported.
_argv = sys.argv
sys.argv = ["test", "encode", "-c", "PNG"]
import parser as vcf_parser
PNG = importlib.import_module("PNG")
color_VQ = importlib.import_module("color-VQ")
Huffman = importlib.import_module("Huffman")
CBAHC = importlib.import_module("CBAHC")
CBAAC = importlib.import_module("CBAAC")
SCAAC = importlib.import_module("SCAAC")
args = vcf_parser.parser.parse_known_args()[0]
sys.argv = _argv
logging.disable(logging.CRITICAL)

rng = np.random.default_rng(0)

class PNG_16_bits(unittest.TestCase):

    def setUp(self):
        self.codec = PNG.CoDec(args)

    def roundtrip(self, img):
        compressed = self.codec.compress(img)
        data = compressed.getvalue()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        return data, self.codec.decompress(data)

    def test_RGB_16_bits_is_lossless(self):
        img = rng.integers(0, 65536, size=(37, 53, 3), dtype=np.uint16)
        data, y = self.roundtrip(img)
        self.assertEqual((data[24], data[25]), (16, 2))  # 16 bits, RGB
        self.assertEqual(y.dtype, np.uint16)
        self.assertTrue(np.array_equal(y, img))

    def test_RGBA_16_bits_is_lossless(self):
        img = rng.integers(0, 65536, size=(20, 30, 4), dtype=np.uint16)
        data, y = self.roundtrip(img)
        self.assertEqual((data[24], data[25]), (16, 6))  # 16 bits, RGBA
        self.assertTrue(np.array_equal(y, img))

    def test_channel_order_is_RGB(self):
        img = np.zeros((4, 4, 3), dtype=np.uint16)
        img[..., 0] = 1000
        img[..., 2] = 60000
        _, y = self.roundtrip(img)
        self.assertTrue(np.all(y[..., 0] == 1000) and np.all(y[..., 2] == 60000))

    def test_previous_behaviour_is_kept(self):
        '''8-bit images and 16-bit gray images are still written with
        pillow (same bytes as before) and read with skimage.'''
        for img in (rng.integers(0, 256, size=(31, 17, 3), dtype=np.uint8),
                    rng.integers(0, 256, size=(31, 17), dtype=np.uint8),
                    rng.integers(0, 65536, size=(31, 17), dtype=np.uint16)):
            with self.subTest(shape=img.shape, dtype=img.dtype):
                expected = io.BytesIO()
                iio.imwrite(expected, img, plugin="pillow", extension=".png")
                data, y = self.roundtrip(img)
                self.assertEqual(data, expected.getvalue())
                self.assertTrue(np.array_equal(y, img))

class Huffman_codestream(unittest.TestCase):
    '''The shape, the type and the Huffman tree are in the code-stream
    (before, in /tmp/encoded_huffman_tree.pkl.gz, shared by all the
    images coded in the same process).'''

    def setUp(self):
        self.codec = Huffman.CoDec(args)

    def roundtrip(self, img):
        y = self.codec.decompress(self.codec.compress(img).getvalue())
        self.assertEqual(y.dtype, img.dtype)
        self.assertTrue(np.array_equal(y, img))

    def test_images(self):
        for img in (rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8),
                    rng.integers(0, 65536, size=(10, 10, 3), dtype=np.uint16),
                    np.array([[1, 2]], dtype=np.uint8)):
            with self.subTest(shape=img.shape, dtype=img.dtype):
                self.roundtrip(img)

    def test_only_one_symbol(self):
        self.roundtrip(np.zeros((7, 5), dtype=np.uint8))
        self.roundtrip(np.full((3, 4), 9, dtype=np.uint16))

    def test_several_images_in_the_same_process(self):
        a = rng.integers(0, 4, size=(16, 16), dtype=np.uint8)
        b = rng.integers(100, 300, size=(8, 8, 3)).astype(np.uint16)
        ca = self.codec.compress(a).getvalue()
        cb = self.codec.compress(b).getvalue()
        self.assertTrue(np.array_equal(self.codec.decompress(ca), a))
        self.assertTrue(np.array_equal(self.codec.decompress(cb), b))

class Huffman_show_tree(unittest.TestCase):
    '''The Huffman tree is only printed with --show_tree, when encoding
    and when decoding (before, it was always printed).'''

    def run_huffman(self, *args):
        import subprocess
        p = subprocess.run([sys.executable, "Huffman.py", *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p.stdout

    def test_show_tree(self):
        with tempfile.TemporaryDirectory() as d:
            iio.imwrite(os.path.join(d, "in.png"), rng.integers(0, 4, size=(8, 8, 3), dtype=np.uint8))
            enc = os.path.join(d, "enc")
            self.assertEqual(self.run_huffman("encode", "-o", os.path.join(d, "in.png"), "-e", enc), "")
            self.assertEqual(self.run_huffman("decode", "-e", enc, "-d", os.path.join(d, "dec.png")), "")
            tree = self.run_huffman("encode", "-o", os.path.join(d, "in.png"), "-e", enc, "--show_tree")
            self.assertIn("Node", tree)
            # The decoder prints the same tree.
            self.assertEqual(self.run_huffman("decode", "-e", enc, "-d", os.path.join(d, "dec.png"), "--show_tree"), tree)

class CBAHC_codestream(unittest.TestCase):
    '''The shape, the order and the number of bits are in the
    code-stream (before, in /tmp/encoded_adaptive_huffman_tree.pkl.gz).
    CBAHC is slow: small images.'''

    def setUp(self):
        self.codec = CBAHC.CoDec(args)

    def test_images(self):
        for order in (0, 1):
            for img in (rng.integers(0, 256, size=(6, 7, 3), dtype=np.uint8),
                        np.zeros((5, 4), dtype=np.uint8),
                        rng.integers(0, 256, size=(9, 8)).astype(np.uint16)):
                with self.subTest(order=order, shape=img.shape):
                    self.codec.order = order
                    y = self.codec.decompress(self.codec.compress(img).getvalue())
                    self.assertTrue(np.array_equal(y, img))

    def test_several_images_in_the_same_process(self):
        a = rng.integers(0, 4, size=(16, 16), dtype=np.uint8)
        b = rng.integers(0, 256, size=(5, 6, 3), dtype=np.uint8)
        ca = self.codec.compress(a).getvalue()
        cb = self.codec.compress(b).getvalue()
        self.assertTrue(np.array_equal(self.codec.decompress(ca), a))
        self.assertTrue(np.array_equal(self.codec.decompress(cb), b))

    def test_more_than_8_bits_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "8-bit"):
            self.codec.compress(np.array([[0, 256]], dtype=np.uint16))

    def spatial_codec(self, order):
        from copy import copy
        options = copy(args)
        options.order = order
        options.spatial = True
        return CBAHC.CoDec(options)

    def test_spatial_neighbors(self):
        # Solo están disponibles los símbolos decodificados anteriormente.
        symbols = [10, 20, 30, 40]
        shape = (3, 3)
        self.assertEqual(
            CBAHC._spatial_context(symbols, 4, shape, 3),
            (10, 20, 40)
        )
        self.assertEqual(
            CBAHC._spatial_context(symbols, 4, shape, 4),
            (10, 20, 30, 40)
        )

        pad = CBAHC._ContextModel.PAD
        self.assertEqual(
            CBAHC._spatial_context(symbols, 4, shape, 5),
            (10, 20, 30, 40, pad)
        )
        self.assertEqual(
            CBAHC._spatial_context(symbols, 4, shape, 6),
            (10, 20, 30, 40, pad, pad)
        )

    def test_spatial_boundaries(self):
        pad = CBAHC._ContextModel.PAD
        symbols = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        cases = [
            (0, 3, (pad, pad, pad)),
            (0, 4, (pad, pad, pad, pad)),
            (1, 3, (pad, pad, 10)),
            (1, 4, (pad, pad, pad, 10)),
            (3, 3, (pad, 10, pad)),
            (3, 4, (pad, 10, 20, pad)),
            (5, 3, (20, 30, 50)),
            (5, 4, (20, 30, pad, 50)),
            (8, 3, (50, 60, 80)),
            (8, 4, (50, 60, pad, 80)),
            (0, 5, (pad, pad, pad, pad, pad)),
            (0, 6, (pad, pad, pad, pad, pad, pad)),
            (2, 5, (pad, pad, pad, 20, 10)),
            (2, 6, (pad, pad, pad, 20, 10, pad)),
            (6, 5, (pad, 40, 50, pad, pad)),
            (6, 6, (pad, 40, 50, pad, pad, 10)),
            (8, 5, (50, 60, pad, 80, 70)),
            (8, 6, (50, 60, pad, 80, 70, 30))
        ]
        for index, order, expected in cases:
            with self.subTest(index=index, order=order):
                context = CBAHC._spatial_context(
                    symbols[:index], index, (3, 3), order
                )
                self.assertEqual(context, expected)

    def test_spatial_channels(self):
        # Los vecinos deben pertenecer al mismo canal de color.
        for channels in (3, 4):
            shape = (5, 5, channels)
            symbols = list(range(25 * channels))
            for channel in range(channels):
                index = 12 * channels + channel
                for order, positions in (
                    (3, (6, 7, 11)),
                    (4, (6, 7, 8, 11)),
                    (5, (6, 7, 8, 11, 10)),
                    (6, (6, 7, 8, 11, 10, 2))
                ):
                    with self.subTest(channels=channels,
                                      channel=channel, order=order):
                        expected = tuple(
                            p * channels + channel for p in positions
                        )
                        context = CBAHC._spatial_context(
                            symbols[:index], index, shape, order
                        )
                        self.assertEqual(context, expected)

    def test_spatial_roundtrip(self):
        # Utilizamos un decodificador independiente con su configuración predeterminada.
        generator = np.random.default_rng(2026)
        images = [
            np.array([[0]], dtype=np.uint8),
            np.arange(7, dtype=np.uint8).reshape(1, 7),
            np.arange(7, dtype=np.uint8).reshape(7, 1),
            np.full((6, 8), 255, dtype=np.uint8),
            np.tile(np.array([0, 255], dtype=np.uint8), (5, 4)),
            generator.integers(0, 256, (7, 9), dtype=np.uint8),
            generator.integers(0, 256, (4, 5, 3), dtype=np.uint8),
            generator.integers(0, 256, (4, 5, 4), dtype=np.uint8)
        ]
        for order in (3, 4, 5, 6):
            encoder = self.spatial_codec(order)
            for img in images:
                with self.subTest(order=order, shape=img.shape):
                    data = encoder.compress(img).getvalue()
                    decoded = self.codec.decompress(data)
                    self.assertEqual(decoded.shape, img.shape)
                    self.assertEqual(decoded.dtype, img.dtype)
                    self.assertTrue(np.array_equal(decoded, img))

    def test_spatial_header(self):
        for shape in ((6, 7), (6, 7, 3), (6, 7, 4)):
            for order in (3, 4, 5, 6):
                with self.subTest(shape=shape, order=order):
                    linear = CBAHC._header(shape, order, 123)
                    spatial = CBAHC._header(shape, order, 123, True)
                    self.assertEqual(len(spatial), len(linear))
                    self.assertEqual(len(spatial), 16 + 4 * len(shape))
                    self.assertEqual(spatial[4:], linear[4:])
                    self.assertEqual(
                        CBAHC._read_header(io.BytesIO(linear)),
                        (shape, order, 123, False)
                    )
                    stream = io.BytesIO(spatial + b"payload")
                    self.assertEqual(
                        CBAHC._read_header(stream),
                        (shape, order, 123, True)
                    )
                    self.assertEqual(stream.read(), b"payload")

    def test_invalid_spatial_order(self):
        for order in (-1, 0, 1, 2, 7, 8):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    self.spatial_codec(order)

        for order in (0, 1, 2, 7, 8):
            with self.subTest(header_order=order):
                header = CBAHC._header((3, 3), order, 8, True)
                with self.assertRaises(ValueError):
                    CBAHC._read_header(io.BytesIO(header))

        for shape in ((9,), (2, 3, 4, 5)):
            with self.subTest(shape=shape):
                header = CBAHC._header(shape, 3, 8, True)
                with self.assertRaises(ValueError):
                    CBAHC._read_header(io.BytesIO(header))

    def test_higher_spatial_neighbors(self):
        # El píxel 13 solo puede utilizar los doce símbolos anteriores.
        symbols = list(range(1, 13))
        shape = (5, 5)
        cases = [
            (3, (7, 8, 12)),
            (4, (7, 8, 9, 12)),
            (5, (7, 8, 9, 12, 11)),
            (6, (7, 8, 9, 12, 11, 3))
        ]

        for order, expected in cases:
            with self.subTest(order=order):
                context = CBAHC._spatial_context(
                    symbols, 12, shape, order
                )
                self.assertEqual(context, expected)

    def test_spatial_determinism(self):
        # Repetir la codificación debe producir los mismos bytes.
        img = np.full((8, 8), 77, dtype=np.uint8)

        for order in (3, 4, 5, 6):
            with self.subTest(order=order):
                encoder = self.spatial_codec(order)
                first = encoder.compress(img).getvalue()
                second = encoder.compress(img).getvalue()

                self.assertEqual(first, second)

                shape, stored_order, nbits, spatial = (
                    CBAHC._read_header(io.BytesIO(first))
                )

                self.assertEqual(shape, img.shape)
                self.assertEqual(stored_order, order)
                self.assertTrue(spatial)
                self.assertGreater(nbits, 0)
                self.assertEqual(len(first), 24 + (nbits + 7) // 8)

                decoded = self.codec.decompress(first)
                self.assertTrue(np.array_equal(decoded, img))

    def test_linear_compatibility(self):
        # Secuencias de bits de referencia del modelo Huffman lineal original.
        img = np.tile(np.array([0, 255], dtype=np.uint8), (3, 2))
        references = [
            (0, 84, "00fefefefbf7efdf3cf3c0"),
            (1, 86, "00ff00fffffdfbffffbef8"),
            (2, 88, "00ff00fffffffdfbffffbe"),
            (3, 90, "00ff00ff00fffffdfbffff80"),
            (4, 92, "00ff00ff00fffffffdfbfff0")
        ]
        for order, nbits, payload in references:
            with self.subTest(order=order):
                self.codec.order = order
                header = (
                    np.array([2, 3, 4, order], dtype=np.uint32).tobytes()
                    + np.array([nbits], dtype=np.uint64).tobytes()
                )
                expected = header + bytes.fromhex(payload)
                data = self.codec.compress(img).getvalue()
                self.assertEqual(data, expected)
                decoded = self.codec.decompress(expected)
                self.assertTrue(np.array_equal(decoded, img))

    def test_initial_tree_reuse(self):
        model = CBAHC._ContextModel(order=3)
        first = (10, 20, 30)
        second = (40, 50, 60)
        tree = model.tree(first)
        book = model.codebook(first)
        self.assertIs(tree, model.tree(second))
        self.assertIs(book, model.codebook(second))

        model.update(first, 0)
        self.assertIsNot(tree, model.tree(first))
        self.assertIs(tree, model.tree(second))
        self.assertIs(book, model.codebook(second))

    def test_deferred_frequencies(self):
        for symbol in (0, 1, 127, 255):
            with self.subTest(symbol=symbol):
                model = CBAHC._ContextModel(order=3)
                ctx = (10, 20, 30)
                model.update(ctx, symbol)
                self.assertEqual(model._counts[ctx], symbol)

                table = model.freqs(ctx)
                self.assertEqual(list(table), list(range(256)))
                self.assertEqual(table[symbol], 2)
                self.assertEqual(sum(table.values()), 257)

                model.update(ctx, symbol)
                self.assertEqual(model.freqs(ctx)[symbol], 3)
                self.assertEqual(sum(model.freqs(ctx).values()), 258)

class SCAAC_codestream(unittest.TestCase):
    '''SCAAC is lossless for any 8- or 16-bit image (with up to
    SCAAC.MAX_ALPHABET different values per component), and the
    code-stream is self-contained.'''

    def setUp(self):
        self.codec = SCAAC.CoDec(args)

    def roundtrip(self, img):
        data = self.codec.compress(img).getvalue()
        y = self.codec.decompress(data)
        self.assertEqual(y.dtype, img.dtype)
        self.assertEqual(y.shape, img.shape)
        self.assertTrue(np.array_equal(y, img))
        return data

    def test_images(self):
        for img in (rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8),
                    rng.integers(0, 256, size=(20, 30, 4), dtype=np.uint8),
                    rng.integers(0, 256, size=(1, 7), dtype=np.uint8),
                    rng.integers(0, 256, size=(6, 1, 3), dtype=np.uint8),
                    rng.integers(1000, 3000, size=(20, 30), dtype=np.uint16),
                    np.full((9, 9, 3), 77, dtype=np.uint8),
                    np.full((4, 4), 65535, dtype=np.uint16),
                    np.zeros((0, 5), dtype=np.uint8)):
            with self.subTest(shape=img.shape, dtype=img.dtype):
                self.roundtrip(img)

    def test_quantization_indexes(self):
        '''Laplacian indexes around 128 (as the ones generated by the
        quantizers), with a large area of "zeros": smaller than with
        TIFF and close to the entropy (the zeros cost almost nothing).'''
        k = np.clip(np.rint(rng.laplace(0, 1.5, size=(64, 96, 3))), -127, 127).astype(np.int16) + 128
        k[32:, :, :] = 128
        k = k.astype(np.uint8)
        data = self.roundtrip(k)
        _, counts = np.unique(k[:32], return_counts=True)
        entropy_bytes = -(counts*np.log2(counts/counts.sum())).sum()/8
        TIFF = importlib.import_module("TIFF")
        self.assertLess(len(data), len(TIFF.CoDec(args).compress(k).getvalue()))
        self.assertLess(len(data), 1.25*entropy_bytes)

    def test_deterministic(self):
        img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        self.assertEqual(self.codec.compress(img).getvalue(), self.codec.compress(img).getvalue())

    def test_several_images_in_the_same_process(self):
        a = rng.integers(0, 4, size=(16, 16), dtype=np.uint8)
        b = rng.integers(0, 256, size=(5, 6, 3), dtype=np.uint8)
        ca = self.codec.compress(a).getvalue()
        cb = self.codec.compress(b).getvalue()
        self.assertTrue(np.array_equal(self.codec.decompress(ca), a))
        self.assertTrue(np.array_equal(self.codec.decompress(cb), b))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "uint8 or uint16"):
            self.codec.compress(np.zeros((3, 3), dtype=np.int16))
        with self.assertRaisesRegex(ValueError, "different values"):
            self.codec.compress(np.array([[0, SCAAC.MAX_ALPHABET]], dtype=np.uint16))
        for data in (b"", b"SCA", b"PNG\x00" + bytes(20)):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, "not a SCAAC code-stream"):
                    self.codec.decompress(data)

class Bare_excepts(unittest.TestCase):
    '''Errors that were hidden by bare excepts.'''

    def test_missing_image(self):
        # Before: "ValueError: unknown url type".
        with self.assertRaisesRegex(FileNotFoundError, "not found"):
            PNG.CoDec(args).encode_read_fn("/nonexistent/image.png")

    def test_not_an_image(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            f.write(b"not an image")
            f.flush()
            with self.assertRaises(ValueError):
                PNG.CoDec(args).encode_read_fn(f.name)

    def test_images_are_read_as_RGB(self):
        with tempfile.TemporaryDirectory() as d:
            for img in (rng.integers(0, 256, size=(5, 7, 3), dtype=np.uint8),
                        rng.integers(0, 256, size=(5, 7), dtype=np.uint8),
                        rng.integers(0, 256, size=(5, 7, 4), dtype=np.uint8)):
                fn = os.path.join(d, "x.png")
                iio.imwrite(fn, img)
                for name in (fn, "file://" + fn):
                    with self.subTest(shape=img.shape, fn=name):
                        self.assertTrue(np.array_equal(PNG.CoDec(args).encode_read_fn(name), img))

    def test_CBAAC_corrupt_header(self):
        # Before: a 10x10 black image.
        codec = CBAAC.CoDec(args)
        for data in (b"", b"\x01\x00", b"\x09\x00\x00\x00", b"\x02\x00\x00\x00\x05\x00"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, "Corrupt CBAAC"):
                    codec.decompress(data)

    def test_CBAAC_order_is_an_argument(self):
        # Before, --order was only defined when CBAAC.py was run directly.
        a = vcf_parser.parser.parse_known_args(["encode", "-c", "CBAAC", "--order", "2"])[0]
        self.assertEqual(CBAAC.CoDec(a).ORDER, 2)

class Entropy_codec_names(unittest.TestCase):
    '''-c zlib imported the zlib module of the standard library
    ("module 'zlib' has no attribute 'CoDec'"); the codec is z_lib.py.'''

    def EC(self, name):
        import subprocess
        code = f"import sys; sys.argv = ['x', 'encode', '-c', '{name}']; import no_filter; print(no_filter.EC.__name__)"
        return subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True)

    def test_zlib(self):
        for name in ("zlib", "z_lib"):
            with self.subTest(name=name):
                p = self.EC(name)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout.split()[-1], "z_lib")

    def test_not_an_entropy_codec(self):
        p = self.EC("json")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not a VCF entropy codec", p.stderr)

class IO_options(unittest.TestCase):
    '''Every codec reads -o and writes -e (encode), and reads -e and
    writes -d (decode). Before, many of them always used
    /tmp/original.png, /tmp/encoded* and /tmp/decoded.png.'''

    CODECS = [["PNG"], ["TIFF"], ["PNM"], ["Huffman"], ["z_lib"], ["CBAAC"], ["CBAHC"],
              ["no_filter"], ["gaussian_blur"], ["NLM"],
              ["deadzone"], ["LloydMax"], ["VQ"], ["color-VQ"],
              ["YCoCg"], ["YCrCb"], ["color-DCT"], ["no_color_transform"],
              ["2D-DCT"], ["2D-DWT", "-l", "2"], ["2D-KLT"], ["2D-MDCT"], ["no_spatial_transform"]]

    def test_io_options(self):
        import subprocess, time
        with tempfile.TemporaryDirectory() as d:
            x = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
            iio.imwrite(os.path.join(d, "in.png"), x)
            for codec in self.CODECS:
                name, extra = codec[0], codec[1:]
                with self.subTest(codec=name):
                    enc = os.path.join(d, f"{name}_enc")
                    dec = os.path.join(d, f"{name}_dec.png")
                    start = time.time()
                    for cmd in (["encode", "-o", os.path.join(d, "in.png"), "-e", enc],
                                ["decode", "-e", enc, "-d", dec]):
                        p = subprocess.run([sys.executable, f"{name}.py", *cmd, *extra], cwd=SRC,
                                           capture_output=True, text=True)
                        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                    self.assertTrue(any(f.startswith(f"{name}_enc") for f in os.listdir(d)))
                    self.assertEqual(iio.imread(dec).shape[:2], x.shape[:2])
                    written = [f for f in os.listdir("/tmp") if (f.startswith("encoded") or f == "decoded.png")
                               and os.path.getmtime(os.path.join("/tmp", f)) >= start]
                    self.assertEqual(written, [], "files written in /tmp")

class Help(unittest.TestCase):
    '''"encode -h" and "decode -h" show the options of all the modules
    of the chain (before, only the ones of the first module).'''

    def help(self, *args):
        import subprocess
        p = subprocess.run([sys.executable, *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p.stdout

    def test_encode_help(self):
        h = self.help("2D-DCT.py", "encode", "-h")
        for option in ("--block_size_DCT", "--quantizer", "--QSS", "--entropy_image_codec", "--original", "--encoded"):
            self.assertIn(option, h)

    def test_help_depends_on_the_modules(self):
        h = self.help("2D-DCT.py", "decode", "-a", "LloydMax", "-f", "gaussian_blur", "-h")
        for option in ("--min_val", "--max_val", "--filter_size", "--decoded"):
            self.assertIn(option, h)

    def test_III_help(self):
        h = self.help("III.py", "encode", "-T", "2D-DWT", "-a", "color-VQ", "-h")
        for option in ("--number_of_frames", "--levels", "--N_color_clusters", "<prefix>_%04d.png"):
            self.assertIn(option, h)

    def test_description(self):
        '''The description is the docstring of the program being run
        (before, it was read from /tmp/description.txt, and some modules
        showed the description of another one).'''
        import time
        start = time.time()
        for module, description in (("gaussian_blur", "Image blurring using low-pass filtering"),
                                    ("color-VQ", "Color quantization using Vector Quantization"),
                                    ("no_spatial_transform", "No spatial transform"),
                                    ("2D-DCT", "2D Discrete Cosine Transform")):
            with self.subTest(module=module):
                self.assertIn(description, " ".join(self.help(f"{module}.py", "-h").split()))
        fn = "/tmp/description.txt"
        self.assertFalse(os.path.exists(fn) and os.path.getmtime(fn) >= start, f"{fn} written")

    def test_top_level_help(self):
        h = self.help("III.py", "-h")
        self.assertIn('Use "III.py encode -h"', h)
        self.assertIn("subcommands", h)

class Color_VQ_fn(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.fn = os.path.join(self.dir.name, "encoded_LL_3")
        self.codec = color_VQ.CoDec(args)
        self.codec.N_clusters = 16

    def tearDown(self):
        self.dir.cleanup()

    def test_coefficients_out_of_8_bits_range(self):
        '''Vectors with negative and > 255 components. With at most
        N_clusters different vectors the reconstruction is exact.'''
        codebook = rng.integers(-2000, 2000, size=(10, 3)).astype(np.float32)
        img = codebook[rng.integers(0, 10, size=(40, 30))]
        k = self.codec.quantize_fn(img, self.fn)
        self.assertEqual(k.shape, (40, 30))
        self.assertEqual(k.dtype, np.uint16)
        self.assertTrue(os.path.isfile(self.fn + "_centroids.npz"))
        y = self.codec.dequantize_fn(k, self.fn)
        self.assertEqual(y.shape, img.shape)
        self.assertTrue(np.allclose(y, img))

    def test_more_vectors_than_clusters(self):
        img = rng.normal(0, 300, size=(64, 48, 3))
        k = self.codec.quantize_fn(img, self.fn)
        self.assertLess(int(k.max()), 16)
        y = self.codec.dequantize_fn(k, self.fn)
        self.assertEqual(y.shape, img.shape)
        # Quantization reduces the error with respect to a constant image.
        self.assertLess(np.mean((y - img) ** 2), np.mean((img - img.mean(axis=(0, 1))) ** 2))

    def test_fewer_different_vectors_than_clusters(self):
        img = np.zeros((8, 8, 3))
        img[4:] = [-5, 300, 7]
        k = self.codec.quantize_fn(img, self.fn)
        self.assertEqual(len(np.unique(k)), 2)
        self.assertTrue(np.allclose(self.codec.dequantize_fn(k, self.fn), img))

    def test_labels_survive_the_entropy_codec(self):
        '''As in 2D-DWT: labels + 128, compressed with PNG, decompressed, - 128.'''
        img = rng.normal(0, 100, size=(36, 44, 3))
        k = self.codec.quantize_fn(img, self.fn)
        png = PNG.CoDec(args)
        k2 = png.decompress(png.compress((k + 128).astype(np.uint8)).getvalue()).astype(np.int16) - 128
        self.assertTrue(np.array_equal(k2, k))
        self.assertTrue(np.allclose(self.codec.dequantize_fn(k2, self.fn), self.codec.dequantize_fn(k, self.fn)))

class Deadzone_reconstruction_offset(unittest.TestCase):
    '''-r moves the reconstruction values of deadzone.py inside the
    quantization intervals, without changing the type of the data.'''

    def dequantize(self, k, k_type, q, *options):
        # In another process, because deadzone.py defines its options
        # when it is imported.
        import subprocess
        code = (f"import sys; sys.argv = ['deadzone.py', 'decode', '-q', '{q}', *{options}]\n"
                "import numpy as np, parser, deadzone\n"
                "codec = deadzone.CoDec(parser.parser.parse_args())\n"
                f"y = codec.dequantize_fn(np.array({k}, np.{k_type}), '')\n"
                "print(y.dtype, y.tolist())")
        return subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True)

    def test_values(self):
        for options, expected in (([], "[-96, -32, 0, 32, 96]"), (["-r", "0"], "[-96, -32, 0, 32, 96]"),
                                  (["-r", "0.5"], "[-112, -48, 0, 48, 112]"), (["-r", "0.25"], "[-104, -40, 0, 40, 104]")):
            with self.subTest(options=options):
                p = self.dequantize([-3, -1, 0, 1, 3], "int16", 32, *options)
                self.assertEqual(p.stdout.splitlines()[-1:], [f"int16 {expected}"], p.stderr)

    def test_unsigned_samples_are_saturated(self):
        p = self.dequantize([0, 1, 5], "uint8", 50, "-r", "0.5")
        self.assertEqual(p.stdout.splitlines()[-1:], ["uint8 [0, 75, 255]"], p.stderr)

    def test_invalid_values(self):
        for r in ("-0.1", "1", "nan"):
            with self.subTest(r=r):
                p = self.dequantize([0], "int16", 32, f"-r={r}")
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("must be in [0, 1)", p.stderr)

class DWT_index_range(unittest.TestCase):
    '''2D-DWT stores the indexes + 128 as unsigned integers. Before, the
    indexes smaller than -128 were saturated.'''

    def run_code(self, entropy_codec, code):
        # In another process, because the modules define their options
        # when they are imported.
        import subprocess
        code = (f"import sys; sys.argv = ['2D-DWT.py', 'encode', '-c', '{entropy_codec}']\n"
                "import importlib, numpy as np, parser\n"
                "DWT = importlib.import_module('2D-DWT')\n"
                "codec = DWT.CoDec(parser.parser.parse_args())\n" + code)
        p = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p.stdout.splitlines()

    def test_roundtrip(self):
        '''(range of the indexes, type used in the high-frequency subbands)'''
        cases = [((-128, 127), "uint8"), ((-128, 300), "uint16"), ((-129, 127), "uint16"),
                 ((-2000, 2000), "uint16"), ((0, 0), "uint8"), ((-129, -129), "uint16")]
        code = ("rng = np.random.default_rng(0)\n"
                f"for (a, b), _ in {cases}:\n"
                "    k = rng.integers(a, b + 1, size=(18, 22, 3)).astype(np.int32)\n"
                "    k[0, 0], k[0, 1] = a, b\n"
                "    for dtype in (np.uint8, np.uint16):\n"
                "        u = codec.to_unsigned(k, dtype, '')\n"
                "        y = codec.to_signed(codec.decompress(codec.compress(u).getvalue()))\n"
                "        print('RESULT', u.dtype, np.array_equal(y, k))\n")
        expected = [f"RESULT {t} True" for _, dtype in cases for t in (dtype, "uint16")]
        for entropy_codec in ("TIFF", "PNG", "SCAAC"):
            with self.subTest(entropy_codec=entropy_codec):
                lines = [l for l in self.run_code(entropy_codec, code) if l.startswith("RESULT")]
                self.assertEqual(lines, expected)

    def test_extreme_indexes(self):
        lines = self.run_code("TIFF",
            "for k in ([-16384, 32767], [16256, 32767], [16255, 32767], [-20000, 40000]):\n"
            "    print('RESULT', codec.to_signed(codec.to_unsigned(np.array([k]), np.uint16, '')).tolist())\n")
        self.assertEqual([l for l in lines if l.startswith("RESULT")],
                         ["RESULT [[-16384, 32767]]", "RESULT [[16256, 32767]]",
                          "RESULT [[16255, 32767]]", "RESULT [[-16384, 32767]]"])

    def test_image_with_large_negative_coefficients(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            x = np.zeros((128, 128, 3), np.uint8)
            x[:, 32:64] = x[:, 96:] = 255 # Vertical bars
            iio.imwrite(os.path.join(d, "in.png"), x)
            for cmd in (["encode", "-o", os.path.join(d, "in.png"), "-e", os.path.join(d, "e")],
                        ["decode", "-e", os.path.join(d, "e"), "-d", os.path.join(d, "y.png")]):
                p = subprocess.run([sys.executable, "2D-DWT.py", *cmd, "-q", "4", "-j", "separate"], cwd=SRC, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            y = iio.imread(os.path.join(d, "y.png")).astype(int)
            # Before, the maximum error was much larger.
            self.assertLess(np.abs(y - x).max(), 16)

class DWT_single_image(unittest.TestCase):
    '''-j single stores all the subbands of 2D-DWT in an 8-bit image.'''

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        y, x = np.mgrid[0:75, 0:101]
        self.img = np.stack((127 + 120*np.sin(x/9), 127 + 120*np.cos(y/7), (2*x + y) % 256), axis=-1).astype(np.uint8)

    def tearDown(self):
        self.dir.cleanup()

    def path(self, fn):
        return os.path.join(self.dir.name, fn)

    def run_codec(self, *args, returncode=0):
        import subprocess
        p = subprocess.run([sys.executable, "2D-DWT.py", *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, returncode, p.stderr[-2000:])
        return p.stdout + p.stderr

    def roundtrip(self, img, *args, j="single"):
        iio.imwrite(self.path("in.png"), img)
        for fn in os.listdir(self.dir.name):
            if fn.startswith("e"):
                os.remove(self.path(fn))
        self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("e"), "-j", j, *args)
        files = sorted(f for f in os.listdir(self.dir.name) if f.startswith("e"))
        self.run_codec("decode", "-e", self.path("e"), "-d", self.path("y.png"), "-j", j, *args)
        y = iio.imread(self.path("y.png"))
        self.assertEqual(y.shape, img.shape)
        return files, y, np.sqrt(np.mean((y.astype(float) - img)**2))

    def test_sizes_and_levels(self):
        '''One 8-bit image, with any image size, and almost the
        quality of -j separate.'''
        for shape, levels, q in (((64, 96), 5, "4"), ((75, 101), 5, "32"), ((33, 40), 3, "4"), ((75, 101), 1, "1")):
            img = self.img[:shape[0], :shape[1]]
            with self.subTest(shape=shape, levels=levels, q=q):
                files, _, single = self.roundtrip(img, "-l", str(levels), "-q", q)
                self.assertEqual(files, ["e.tif", "e_shape.bin"])
                _, _, separate = self.roundtrip(img, "-l", str(levels), "-q", q, j="separate")
                self.assertLess(single, separate + 2)

    def test_separate_odd_sizes(self):
        '''-j separate recovers the size of the image. Without
        _shape.bin (older code-streams) the image is not cropped.'''
        for shape in ((33, 40), (40, 33), (75, 101)):
            for args in ((), ("-a", "LloydMax", "-m", "-2048", "-n", "2047")):
                with self.subTest(shape=shape, args=args):
                    img = self.img[:shape[0], :shape[1]]
                    files, y, _ = self.roundtrip(img, "-l", "2", *args, j="separate")
                    self.assertIn("e_shape.bin", files)
        os.remove(self.path("e_shape.bin"))
        self.run_codec("decode", "-e", self.path("e"), "-d", self.path("old.png"), "-j", "separate", "-l", "2", *args)
        old = iio.imread(self.path("old.png"))
        self.assertEqual(old.shape, (76, 102, 3))
        self.assertTrue(np.array_equal(old[:75, :101], y))

    def test_8_bits_and_entropy_codecs(self):
        '''The entropy codecs are lossless: same reconstruction.'''
        files, expected, _ = self.roundtrip(self.img, "-q", "8")
        k = iio.imread(self.path("e.tif"))
        self.assertEqual((k.dtype, k.shape), (np.uint8, (96, 128, 3)))
        for codec in ("PNG", "SCAAC", "Huffman", "CBAAC"):
            with self.subTest(codec=codec):
                self.assertTrue(np.array_equal(self.roundtrip(self.img, "-q", "8", "-c", codec)[1], expected))

    def test_extreme_images(self):
        '''The range of the indexes is enough for flat images and for
        all the color transforms.'''
        for value, CT in ((0, "YCoCg"), (255, "YCrCb"), (0, "color-DCT"), (255, "no_color_transform")):
            with self.subTest(value=value, CT=CT):
                img = np.full((64, 64, 3), value, np.uint8)
                self.assertLess(self.roundtrip(img, "-t", CT, "-q", "1")[2], 3)

    def test_auto(self):
        '''The default value of -j: single with deadzone, and separate
        with the rest of quantizers.'''
        iio.imwrite(self.path("in.png"), self.img[:64, :96])
        self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("e"))
        self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("vq"), "-a", "VQ", "-l", "2")
        self.run_codec("decode", "-e", self.path("e"), "-d", self.path("y.png"))
        self.run_codec("decode", "-e", self.path("vq"), "-d", self.path("z.png"), "-a", "VQ", "-l", "2")
        files = os.listdir(self.dir.name)
        self.assertEqual(sorted(f for f in files if f.startswith("e")), ["e.tif", "e_shape.bin"])
        self.assertIn("vq_LL_2.tif", files)
        self.assertNotIn("vq.tif", files)

    def test_other_quantizers_are_an_error(self):
        iio.imwrite(self.path("in.png"), self.img)
        log = self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("e"), "-j", "single", "-a", "VQ", returncode=1)
        self.assertIn("-j single needs the deadzone quantizer", log)

class DCT_deblocking(unittest.TestCase):
    '''Deblocking filter of 2D-DCT (-D, only in the decoder).'''

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        # Smooth regions (where the blocks are visible) and edges
        y, x = np.mgrid[0:75, 0:101]
        img = np.stack((127 + 100*np.sin(x/13 + y/17), 127 + 100*np.cos(y/11), 60 + 120*(x > 50)), axis=-1)
        self.img = np.clip(img, 0, 255).astype(np.uint8)
        iio.imwrite(self.path("in.png"), self.img)

    def tearDown(self):
        self.dir.cleanup()

    def path(self, fn):
        return os.path.join(self.dir.name, fn)

    def run_codec(self, *args, returncode=0):
        import subprocess
        p = subprocess.run([sys.executable, "2D-DCT.py", *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, returncode, p.stderr[-2000:])
        return p.stdout + p.stderr

    def decode(self, *args):
        self.run_codec("decode", "-e", self.path("e"), "-d", self.path("y.png"), *args)
        y = iio.imread(self.path("y.png"))
        return y, np.sqrt(np.mean((y.astype(float) - self.img)**2))

    def test_better_reconstruction(self):
        '''Same code-stream (the filter is only applied by the decoder),
        less distortion, and only the pixels close to the borders of the
        blocks change.'''
        for q in ("32", "64"):
            with self.subTest(q=q):
                self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("e"), "-q", q)
                y, RMSE = self.decode("-q", q)
                y_D, RMSE_D = self.decode("-q", q, "-D")
                self.assertLess(RMSE_D, RMSE)
                # The image is centered in the padded one (80x104): the
                # blocks start at rows/columns (-2, -1) (mod 8).
                rows, cols = np.nonzero((y != y_D).any(axis=2))
                self.assertGreater(rows.size, 0)
                self.assertTrue(np.all(np.isin((rows + 2) % 8, (6, 7, 0, 1)) | np.isin((cols + 1) % 8, (6, 7, 0, 1))))

    def test_selected_borders(self):
        '''deblock() (deblocking.py) can filter only some borders.'''
        from deblocking import deblock
        x = np.random.default_rng(0).normal(0, 10, (24, 32, 3))
        none = (np.zeros((3, 3), bool), np.zeros((2, 4), bool))
        self.assertTrue(np.array_equal(deblock(x, 8, 64, none), x))
        self.assertTrue(np.array_equal(deblock(x, 8, 64, (~none[0], ~none[1])), deblock(x, 8, 64)))
        # Only the vertical border between the blocks (1, 0) and (1, 1)
        v, h = none[0].copy(), none[1].copy()
        v[1, 0] = True
        rows, cols = np.nonzero((deblock(x, 8, 64, (v, h)) != x).any(axis=2))
        self.assertGreater(rows.size, 0)
        self.assertTrue(np.all((rows >= 8) & (rows < 16) & (cols >= 6) & (cols < 10)))

    def test_other_quantizers_are_an_error(self):
        self.run_codec("encode", "-o", self.path("in.png"), "-e", self.path("e"), "-a", "LloydMax")
        log = self.run_codec("decode", "-e", self.path("e"), "-d", self.path("y.png"), "-a", "LloydMax", "-D", returncode=1)
        self.assertIn("-D) needs the deadzone quantizer", log)

class Sequence_to_video(unittest.TestCase):
    '''sequence_to_video.py -r: before, any value was an error (PyAV
    does not accept a float as the frame rate).'''

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        for i in range(4):
            iio.imwrite(os.path.join(self.dir.name, f"f_{i:04d}.png"), rng.integers(0, 256, (33, 47, 3)).astype(np.uint8))

    def tearDown(self):
        self.dir.cleanup()

    def to_video(self, *args):
        import subprocess
        out = os.path.join(self.dir.name, "v.mp4")
        p = subprocess.run([sys.executable, "sequence_to_video.py", "-i", os.path.join(self.dir.name, "f_%04d.png"), "-o", out, *args],
                           cwd=SRC, capture_output=True, text=True)
        return p, out

    def test_frame_rates(self):
        import av
        from fractions import Fraction
        for args, fps in (([], 30), (["-r", "10"], 10), (["-r", "29.97"], Fraction(2997, 100)),
                          (["-r", "30000/1001"], Fraction(30000, 1001)), (["-r", "12.5"], Fraction(25, 2))):
            with self.subTest(args=args):
                p, out = self.to_video(*args)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                with av.open(out) as c:
                    self.assertEqual(c.streams.video[0].average_rate, fps)
                    self.assertEqual(sum(1 for _ in c.decode(video=0)), 4)

    def test_invalid_frame_rates(self):
        for value in ("0", "-5", "abc", "1/0"):
            with self.subTest(value=value):
                p, _ = self.to_video("-r", value)
                self.assertEqual(p.returncode, 2)
                self.assertIn("argument -r/--fps", p.stderr)

class Filter_import(unittest.TestCase):
    '''The quantizers import the decoding filter (-f) only when
    decoding. Errors importing it must not be hidden.'''

    QUANTIZERS = ("deadzone", "LloydMax", "VQ", "color-VQ")

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def run_codec(self, script, *args, env=None):
        import subprocess
        return subprocess.run([sys.executable, script, *args], cwd=SRC, env=env,
                              capture_output=True, text=True)

    def test_missing_package_is_reported(self):
        # Simulate that netpbmfile (used by PNM.py) is not installed.
        with open(os.path.join(self.dir.name, "sitecustomize.py"), "w") as f:
            f.write("import sys\nsys.modules['netpbmfile'] = None\n")
        env = dict(os.environ, PYTHONPATH=self.dir.name)
        enc = os.path.join(self.dir.name, "encoded")
        for q in self.QUANTIZERS:
            with self.subTest(quantizer=q):
                p = self.run_codec(f"{q}.py", "decode", "-c", "PNM", "-e", enc, "-d", enc + ".png", env=env)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("netpbmfile", p.stderr)
                self.assertNotIn("conflicting option strings", p.stderr)

    def test_unknown_filter_is_reported(self):
        enc = os.path.join(self.dir.name, "encoded")
        for q in self.QUANTIZERS:
            with self.subTest(quantizer=q):
                p = self.run_codec(f"{q}.py", "decode", "-f", "no_such_filter", "-e", enc, "-d", enc + ".png")
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("No module named 'no_such_filter'", p.stderr)

if __name__ == "__main__":
    unittest.main(verbosity=2)
