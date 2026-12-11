# /// script
# dependencies = [
#     "imagecodecs",
#     "numpy",
#     "ome-types",
#     "scikit-image",
#     "tifffile>=2026.5.2",
#     "tqdm",
#     "zarr",
# ]
# ///
# Adapted from jmuhlich/zz_scripts minerva-ome-tiff-convert.py: gamma3 lookup
# table, tiles read, encoded and compressed on a thread pool (output
# pixel-identical), JPEG-XL effort 3.
# http(s) input also needs fsspec and aiohttp:
#   uv run --with fsspec --with aiohttp minerva-ome-tiff-convert.py URL PREFIX

import argparse
import concurrent.futures
import io
import json
import os
import sys
import uuid

import imagecodecs
import numpy as np
import ome_types
import tifffile
import tqdm
import zarr

# numpy dtype -> OME PixelType; only the dtypes this script writes.
OME_PIXEL_TYPES = {
    np.dtype('uint8'): ome_types.model.PixelType.UINT8,
    np.dtype('uint16'): ome_types.model.PixelType.UINT16,
}


def format_shape(shape):
    return "%d x %d" % (shape[1], shape[0])


def error(msg):
    print(f"\nERROR: {msg}")
    sys.exit(1)


# Zarr store fetching each tile of a remote series with its own request, so the
# thread pool reads tiles in parallel; zarr 3 needs an async filesystem.
def remote_store(series, url):
    import fsspec

    refs = io.StringIO()
    series.aszarr().write_fsspec(refs, url=url.rsplit("/", 1)[0])
    fs = fsspec.filesystem(
        "reference",
        fo=json.loads(refs.getvalue()),
        asynchronous=True,
        remote_protocol=url.split("://")[0],
        remote_options={"asynchronous": True},
    )
    return zarr.storage.FsspecStore(fs, read_only=True)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "in_path", metavar="input.ome.tif",
        help="OME-TIFF file or http(s) URL to convert.",
    )
    parser.add_argument(
        "out_prefix", metavar="PREFIX",
        help="Output prefix. Output files will be named using the pattern PREFIX-encoder-compressor.ome.tif",
    )
    parser.add_argument(
        "--enable-raw", default=False, action="store_true",
        help="Create 16-bit raw uncompressed output",
    )
    parser.add_argument(
        "--enable-raw-zlib", default=False, action="store_true",
        help="Create 16-bit raw zlib-compressed output",
    )
    parser.add_argument(
        "--enable-div256-jpeg", default=False, action="store_true",
        help="Create 8-bit div256-encoded JPEG-compressed output",
    )
    parser.add_argument(
        "--enable-gamma3-jpeg", default=False, action="store_true",
        help="Create 8-bit gamma3-encoded JPEG-compressed output",
    )
    parser.add_argument(
        "--no-gamma3-jxl", default=False, action="store_true",
        help="Skip 8-bit gamma3-encoded JPEG-XL-compressed output (enabled by default)",
    )
    args = parser.parse_args()
    any_optional_enabled = any(getattr(args, a) for a in vars(args) if a.startswith('enable_'))
    all_default_disabled = all(getattr(args, a) for a in vars(args) if a.startswith('no_'))
    if all_default_disabled and not any_optional_enabled:
        error("All default outputs disabled and no optional outputs enabled; nothing to do")
    in_path = args.in_path
    out_prefix = args.out_prefix

    remote = "://" in in_path
    if remote:
        import fsspec
        in_path = fsspec.open(in_path, "rb", block_size=2**20).open()
    tiff = tifffile.TiffFile(in_path)
    ome = ome_types.from_xml(tiff.ome_metadata)
    series = tiff.series[0]
    shape = (series.sizes["Y"], series.sizes["X"])
    dtype = series.dtype
    if dtype != np.uint16:
        error("Only uint16 images currently supported")
    if series.axes not in ("CYX", "IYX"):
        error(f"Only CYX or IYX images currently supported, got {series.axes}")
    channels = series.shape[0]
    img = zarr.open(remote_store(series, args.in_path) if remote else series.aszarr())
    workers = os.cpu_count()
    pool = concurrent.futures.ThreadPoolExecutor(workers)
    levels = len(img)
    print(f"Input image: shape={shape} levels={levels} dtype={dtype} channels={channels}")

    def tiles(level, encoder, compress=None):
        imgl = img[str(level)]
        ts, tsx = imgl.chunks[1:]
        if ts != 1024 or tsx != 1024:
            error("Only images with 1024x1024 tiles currently supported")
        ch, cw = imgl.cdata_shape[1:]
        progress = tqdm.tqdm(
            total=imgl.nbytes, desc=f'Level {level}', unit='B', unit_scale=True
        )

        def read(cji):
            c, j, i = cji
            tile = imgl[c, ts * j : ts * (j + 1), ts * i : ts * (i + 1)]
            progress.update(tile.nbytes)
            if encoder:
                tile = encoder(tile)
            if compress:
                pad = ((0, ts - tile.shape[0]), (0, tsx - tile.shape[1]))
                tile = compress(np.pad(tile, pad))
            return tile

        coords = [
            (c, j, i) for c in range(channels) for j in range(ch) for i in range(cw)
        ]
        n = 4 * workers
        for k in range(0, len(coords), n):
            yield from pool.map(read, coords[k : k + n])

    def write(path, compression, encoder):
        if isinstance(compression, tuple):
            compression, compressionargs = compression
        else:
            compressionargs = None
        if encoder:
            dtype = encoder(np.array([[0]], np.uint16)).dtype
            ename = encoder.__name__
        else:
            dtype = np.dtype('uint16')
            ename = 'None'
        print(f'Output {path}: dtype={dtype} compression={compression} encoder={ename}')
        iccprofile = gamma3_icc if encoder is gamma3 else None
        omew = ome.model_copy(deep=True)
        omew.uuid = uuid.uuid4().urn
        omew.images[0].pixels.type = OME_PIXEL_TYPES[dtype]
        description = omew.to_xml().encode()
        predictor = compression == 'adobe_deflate'
        photometric = 'minisblack'
        compress = None
        if compression and not predictor:
            codec = tifffile.TIFF.COMPRESSORS[tifffile.COMPRESSION[compression.upper()]]

            def compress(a):
                return codec(a, **(compressionargs or {}))

        writer = tifffile.TiffWriter(path, ome=False, shaped=False, bigtiff=True)
        writer.write(
            data=tiles(0, encoder, compress),
            shape=img['0'].shape,
            subifds=levels - 1,
            dtype=dtype,
            photometric=photometric,
            tile=img['0'].chunks[1:],
            compression=compression,
            compressionargs=compressionargs,
            predictor=predictor,
            description=description,
            iccprofile=iccprofile,
        )
        for level in range(1, levels):
            imgl = img[str(level)]
            writer.write(
                data=tiles(level, encoder, compress),
                shape=imgl.shape,
                subfiletype=1,
                dtype=dtype,
                photometric=photometric,
                tile=imgl.chunks[1:],
                compression=compression,
                compressionargs=compressionargs,
                predictor=predictor,
                iccprofile=iccprofile,
            )
        print()

    def div256(a):
        return (a // 256).astype(np.uint8)

    lut = np.arange(65536) / 65536.0
    lut = np.clip(np.round(lut ** (1/3) * 256), 0, 255).astype(np.uint8)

    def gamma3(a):
        return lut[a]

    # gamma3 stores v**(1/3); a gray TRC of gamma 3 maps it back to linear.
    gamma3_icc = imagecodecs.cms_profile('gray', gamma=3.0)

    print()
    if args.enable_raw:
        write(out_prefix + '-raw.ome.tif', None, None)
    if args.enable_raw_zlib:
        write(out_prefix + '-raw-zlib.ome.tif', 'adobe_deflate', None)
    if args.enable_div256_jpeg:
        write(out_prefix + '-div256-jpeg.ome.tif', 'jpeg', div256)
    if args.enable_gamma3_jpeg:
        write(out_prefix + '-gamma3-jpeg.ome.tif', ('jpeg', dict(level=90)), gamma3)
    if not args.no_gamma3_jxl:
        write(
            out_prefix + '-gamma3-jxl.ome.tif',
            ('jpegxl', dict(distance=0.6, effort=3)),
            gamma3,
        )


if __name__ == '__main__':
    main()
