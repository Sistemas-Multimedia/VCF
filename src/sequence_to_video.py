'''Converts a sequence of images into an MP4 (H.264) video, for example
to show it in a notebook with IPython.display.Video (which RISE also
renders). It uses PyAV, which includes its own H.264 encoder, so it
does not need FFmpeg.

Example:

  python sequence_to_video.py -i /tmp/decoded_%04d.png -o /tmp/decoded.mp4

By default, the video has the maximum quality that H.264 provides with
YCbCr (CRF 0, without chroma subsampling). The only loss is the rounding
of the RGB -> YCbCr conversion, but some players (for example, some
browsers) do not support this H.264 profile (High 4:4:4 Predictive). In
that case, use "-p yuv420p" (with chroma subsampling) and a CRF of at
least 1 (with CRF 0, the profile is also High 4:4:4 Predictive), for
example "-p yuv420p -q 1" (or "-q 17", much smaller). In any case,
the video is only for visualization: the distortion must be computed
with the images (for example, with RDE.py).'''

import argparse
import fractions
import glob
import logging
import os
import re
import sys

import av # pip install av
import imageio.v3 as iio
import numpy as np

DEFAULT_FPS = 30
DEFAULT_CRF = 0 # 0 (best quality) ... 51 (worst quality)
DEFAULT_PIXEL_FORMAT = "yuv444p"
# Pixel format -> H.264 encoder of PyAV
ENCODERS = {
    "yuv444p": "libx264", # Without chroma subsampling
    "yuv420p": "libx264", # Chroma subsampling (the most compatible, with CRF >= 1)
    "rgb24": "libx264rgb", # RGB (lossless with CRF 0, but rarely supported)
}

def list_images(pattern):
    '''Files of the sequence <pattern>, which can be a printf-like
    pattern (/tmp/decoded_%04d.png, the images are read from 0 until
    the first missing one, as FFmpeg does) or a glob pattern
    (/tmp/decoded_????.png, sorted by name).'''
    if re.search(r"%0?\d*d", pattern):
        files = []
        while os.path.isfile(pattern % len(files)):
            files.append(pattern % len(files))
        return files
    return sorted(glob.glob(pattern))

def to_RGB(img):
    '''Grayscale -> RGB, RGBA -> RGB.'''
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    return img[..., :3]

def sequence_range(files):
    '''Minimum and maximum values of all the images.'''
    min_val, max_val = np.inf, -np.inf
    for fn in files:
        img = to_RGB(iio.imread(fn))
        min_val = min(min_val, img.min())
        max_val = max(max_val, img.max())
    return min_val, max_val

def to_8_bits(img, normalize_range=None):
    '''With <normalize_range> = (min, max), the range [min, max] is
    stretched to [0, 255] (the same range is used for all the frames,
    so that their brightness can be compared). Otherwise, the values
    are clipped to [0, 255].'''
    img = to_RGB(img).astype(np.float64)
    if normalize_range is not None:
        min_val, max_val = normalize_range
        if max_val > min_val:
            img = (img - min_val)*255/(max_val - min_val)
        else:
            img = img - min_val
    return np.clip(np.round(img), 0, 255).astype(np.uint8)

def pad_to_even(img):
    '''H.264 with yuv420p requires even dimensions (it is also done with
    the other pixel formats, for simplicity): replicate the last row
    and/or column if needed.'''
    height, width = img.shape[:2]
    return np.pad(img, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")

def sequence_to_video(files, out_fn, fps=DEFAULT_FPS, crf=DEFAULT_CRF, normalize=False, pixel_format=DEFAULT_PIXEL_FORMAT):
    normalize_range = sequence_range(files) if normalize else None
    if normalize:
        logging.info(f"Normalizing the range [{normalize_range[0]}, {normalize_range[1]}] to [0, 255]")
    with av.open(out_fn, "w") as container:
        # PyAV needs an integer or a fraction (not a float).
        stream = container.add_stream(ENCODERS[pixel_format], rate=fps_type(fps))
        stream.pix_fmt = pixel_format
        stream.options = {"crf": str(crf)}
        shape = None
        for fn in files:
            img = iio.imread(fn)
            if shape is None:
                shape = img.shape[:2]
                img = pad_to_even(to_8_bits(img, normalize_range))
                stream.height, stream.width = img.shape[:2]
            elif img.shape[:2] != shape:
                raise ValueError(f"{fn} has dimensions {img.shape[:2]} but the previous images have {shape}")
            else:
                img = pad_to_even(to_8_bits(img, normalize_range))
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode(): # Flush
            container.mux(packet)

def fps_type(value):
    '''Frames per second as an exact fraction: an integer, a decimal
    number or a fraction (for example, 10, 29.97 or 30000/1001).'''
    try:
        fps = fractions.Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"{value} is not a number or a fraction")
    if fps <= 0:
        raise argparse.ArgumentTypeError(f"{value} is not positive")
    return fps

def crf_type(value):
    crf = int(value)
    if not 0 <= crf <= 51:
        raise argparse.ArgumentTypeError(f"{value} is not between 0 and 51")
    return crf

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="Input sequence of images (PNG, TIFF, ...), for example /tmp/decoded_%%04d.png or \"/tmp/decoded_????.png\"")
    parser.add_argument("-o", "--output", required=True, help="Output video (MP4), for example /tmp/decoded.mp4")
    parser.add_argument("-r", "--fps", type=fps_type, default=DEFAULT_FPS, help=f"Frames per second: an integer, a decimal number or a fraction, for example 10, 29.97 or 30000/1001 (default: {DEFAULT_FPS})")
    parser.add_argument("-q", "--crf", type=crf_type, metavar="CRF", default=DEFAULT_CRF, help=f"Quality of H.264 (Constant Rate Factor), from 0 (best quality, biggest file) to 51 (worst quality) (default: {DEFAULT_CRF})")
    parser.add_argument("-p", "--pixel_format", choices=ENCODERS, default=DEFAULT_PIXEL_FORMAT, help=f"yuv444p: without chroma subsampling; yuv420p: with chroma subsampling, supported by all the players if CRF >= 1; rgb24: lossless with CRF 0, but rarely supported (default: {DEFAULT_PIXEL_FORMAT})")
    parser.add_argument("-n", "--normalize", action="store_true", help="Stretch the range of values of the sequence to [0, 255] (useful for images that are not natural images, such as the quantization indexes of the code-streams)")
    args = parser.parse_args()
    logging.basicConfig(format="(%(levelname)s) %(module)s: %(message)s", level=logging.INFO)

    files = list_images(args.input)
    if not files:
        logging.error(f"No images found with {args.input}")
        sys.exit(1)
    sequence_to_video(files, args.output, args.fps, args.crf, args.normalize, args.pixel_format)
    logging.info(f"Written {args.output} ({len(files)} frames, {os.path.getsize(args.output)} bytes)")

if __name__ == "__main__":
    main()
