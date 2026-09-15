"""Minimal PCD reader that loads only the xyz columns, at their on-disk precision.

The prior map ships with baked-in `normal_x/y/z`: six float32 channels for 8.8 M points.
`o3d.io.read_point_cloud` reads all of them and exposes `.points` as float64, so a single
worker is holding ~422 MB for data the pipeline never uses -- ICP estimates its own normals
on the 10 m crop inside `refine_pose`. Reading the file directly, selecting xyz and keeping
float32 cuts that to ~105 MB.

The values are unchanged, not merely close: the file is float32, so the float64 Open3D hands
back was a lossless upcast of exactly these numbers. The search's only coordinate arithmetic
is binning (`(x - origin) / 0.25`), and division by 0.25 is an exact scaling by 4 in both
precisions, so the rasterized cells are bit-identical.
"""

import numpy as np

_TYPES = {"F": {4: "<f4", 8: "<f8"},
          "U": {1: "<u1", 2: "<u2", 4: "<u4", 8: "<u8"},
          "I": {1: "<i1", 2: "<i2", 4: "<i4", 8: "<i8"}}


def read_points(path, dtype=np.float32):
    """Read `path` (PCD v0.7, binary or ascii) and return its xyz points as `dtype`."""
    header = {}
    n_header_lines = 0
    with open(path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"{path}: PCD header ended before DATA")
            n_header_lines += 1
            line = raw.decode("ascii", "ignore").strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition(" ")
            header[key.upper()] = value
            if key.upper() == "DATA":
                data_offset = f.tell()
                data_kind = value.strip().lower()
                break

    n = int(header["POINTS"])
    fields = header["FIELDS"].split()
    sizes = [int(s) for s in header["SIZE"].split()]
    types = header["TYPE"].split()
    counts = [int(c) for c in header["COUNT"].split()]

    if data_kind == "binary":
        record = np.dtype([
            (fld, _TYPES[ty][sz], (cnt,)) if cnt > 1 else (fld, _TYPES[ty][sz])
            for fld, sz, ty, cnt in zip(fields, sizes, types, counts)
        ])
        records = np.fromfile(path, dtype=record, count=n, offset=data_offset)
        if records.shape[0] != n:
            raise ValueError(f"{path}: expected {n} points, read {records.shape[0]}")
        pts = np.column_stack([records["x"], records["y"], records["z"]])
    elif data_kind == "ascii":
        cols = [fields.index(a) for a in ("x", "y", "z")]
        pts = np.loadtxt(path, dtype=np.float64, skiprows=n_header_lines,
                         usecols=cols, ndmin=2)
    else:
        raise ValueError(f"{path}: unsupported DATA {data_kind!r}")

    return np.ascontiguousarray(pts, dtype=dtype)
