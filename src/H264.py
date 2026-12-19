'''H.264/AVC reference: encodes and decodes a sequence of PNG images with FFmpeg (libx264) and shows the rate, the distortion and J, as the VCF video codecs do, to compare them with a standard video codec.'''

# Files (default names, see -o, -e and -d):
#
#   /tmp/original_NNNN.png (input sequence)
#      -> /tmp/H264.264 (H.264 elementary stream, Annex B, without
#         container and without the SEI messages written by x264,
#         ~560 bytes with the version and the options of the encoder,
#         that do not have to be decoded)
#      -> /tmp/H264_decoded_NNNN.png
#
# The rate is the size of the elementary stream. Notice that the
# H.264 stream has only a few bytes of headers (SPS, PPS, and a start
# code and a NAL header per slice), so it must be compared with the
# rate "without the headers of the files (payload)" of the VCF codecs.
#
# The images are converted to YCbCr 4:4:4 (as in VCF, the color is
# not subsampled), and the encoder uses a constant quantization
# parameter (-q, 0..51, where 0 is the smallest step). The GOP has -G
# frames (an I-frame followed by -G - 1 P-frames, with one reference
# frame and without B-frames, as IPP). -G 1 encodes only I-frames (as
# III). The conversions RGB <-> YCbCr limit the RMSE to ~0.55, even
# with -q 0.
#
# By default, x264 uses psychovisual optimizations, that improve the
# perceived quality but increase the RMSE. With -t psnr they are
# disabled, so it is the fairest option when the comparison is based on
# the RMSE.
#
# FFmpeg must be installed (it is in Colab).

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import imageio.v3 as iio
import video_coding as EVC

DEFAULT_QP = 28
DEFAULT_GOP_SIZE = 16
TUNES = ("film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency")
DEFAULT_STREAM = "/tmp/H264.264"
DEFAULT_DECODED_PREFIX = "/tmp/H264_decoded"

def QP_type(text):
    QP = int(text)
    if not 0 <= QP <= 51:
        raise argparse.ArgumentTypeError(f"{QP} is not between 0 and 51")
    return QP

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-o", "--original", default=EVC.ORIGINAL_PREFIX,
                    help=f"Prefix of the input sequence of PNG images (default: {EVC.ORIGINAL_PREFIX})")
parser.add_argument("-e", "--encoded", default=DEFAULT_STREAM,
                    help=f"H.264 elementary stream (default: {DEFAULT_STREAM})")
parser.add_argument("-d", "--decoded", default=DEFAULT_DECODED_PREFIX,
                    help=f"Prefix of the decoded images (default: {DEFAULT_DECODED_PREFIX})")
parser.add_argument("-N", "--number_of_frames", type=int, default=EVC.N_FRAMES,
                    help=f"Number of images to encode (default: {EVC.N_FRAMES})")
parser.add_argument("-q", "--QP", type=QP_type, default=DEFAULT_QP,
                    help=f"Quantization parameter, 0..51 (default: {DEFAULT_QP})")
parser.add_argument("-G", "--GOP_size", type=int, default=DEFAULT_GOP_SIZE,
                    help=f"Number of frames of each GOP: one I-frame followed by G-1 P-frames (default: {DEFAULT_GOP_SIZE}). -G 1 encodes only I-frames")
parser.add_argument("-p", "--preset", default="medium",
                    help="Preset of x264 (speed/compression trade-off): ultrafast, ..., medium, ..., veryslow, placebo (default: medium)")
parser.add_argument("-t", "--tune", choices=TUNES, default=None,
                    help="Tuning of x264. \"psnr\" disables the psychovisual optimizations, that increase the RMSE (default: none)")

def ffmpeg(*args):
    '''Runs FFmpeg. Raises EVC.Error if it fails.'''
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise EVC.Error(f"FFmpeg failed: {result.stderr.strip()}")

def main(args):
    if shutil.which("ffmpeg") is None:
        raise EVC.Error("FFmpeg is not installed")
    if args.GOP_size <= 0:
        raise EVC.Error(f"The GOP size (-G) must be a positive integer (current value: {args.GOP_size})")
    in_prefix = EVC.sequence_prefix(args.original)
    indexes = EVC.list_sequence_images(in_prefix)
    N_available = next((i for i, j in enumerate(indexes) if i != j), len(indexes))
    if N_available == 0:
        raise EVC.Error(f"{EVC.frame_name(in_prefix, 0)}.png not found")
    N = min(args.number_of_frames, N_available)
    if N < args.number_of_frames:
        logging.warning(f"The input sequence has only {N_available} images (requested {args.number_of_frames})")
    height, width = iio.imread(EVC.frame_name(in_prefix, 0) + ".png").shape[:2]

    # Encode. The SEI messages (NAL units of type 6) are removed.
    G = args.GOP_size
    x264_params = f"keyint={G}:min-keyint={G}:scenecut=0:bframes=0:ref=1"
    logging.info(f"Encoding {N} images {EVC.frame_name(in_prefix, 0)}.png, ... with libx264 (QP {args.QP}, GOP size {G}, preset {args.preset}, tune {args.tune or 'none'}) into {args.encoded}")
    tune = ["-tune", args.tune] if args.tune else []
    ffmpeg("-framerate", "30", "-start_number", "0", "-i", f"{in_prefix}_%0{EVC.FRAME_DIGITS}d.png",
           "-frames:v", str(N), "-pix_fmt", "yuv444p", "-c:v", "libx264",
           "-preset", args.preset, *tune, "-qp", str(args.QP), "-x264-params", x264_params,
           "-bsf:v", "filter_units=remove_types=6", "-f", "h264", args.encoded)

    # Decode
    EVC.remove_frame_files(args.decoded)
    with tempfile.TemporaryDirectory() as tmp:
        ffmpeg("-i", args.encoded, "-pix_fmt", "rgb24", "-start_number", "0",
               os.path.join(tmp, f"d_%0{EVC.FRAME_DIGITS}d.png"))
        decoded = sorted(os.listdir(tmp))
        if len(decoded) != N:
            raise EVC.Error(f"{len(decoded)} frames decoded, expected {N}")
        for i, fn in enumerate(decoded):
            shutil.move(os.path.join(tmp, fn), EVC.frame_name(args.decoded, i) + ".png")

    # Rate, distortion and J (as video_coding.CoDec.bye())
    total_bytes = os.path.getsize(args.encoded)
    BPP = total_bytes*8/(N*height*width)
    RMSE, frame_RMSEs = EVC.sequence_distortion(in_prefix, args.decoded, N)
    logging.info(f"Rate: {total_bytes} bytes, {BPP:.4f} bits/pixel")
    logging.info(f"Distortion: RMSE = {RMSE:.4f} (frames: min {min(frame_RMSEs):.4f}, max {max(frame_RMSEs):.4f})")
    logging.info(f"J = R + D = {BPP + RMSE:.4f}")

if __name__ == "__main__":
    logging.basicConfig(format="(%(levelname)s) %(module)s: %(message)s", level=logging.INFO)
    try:
        main(parser.parse_args())
    except EVC.Error as e:
        logging.error(e)
        sys.exit(1)
