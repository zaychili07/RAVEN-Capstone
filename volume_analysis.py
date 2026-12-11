"""In-memory numerical volume analysis for the RAVEN presentation.

This module measures an uploaded real-valued 3D array. It is not a trained
RAVEN provider, anatomical registration, lesion detector, or diagnosis. It
never writes uploads, extracts archives to disk, loads pickle, or fits a model.

Quick use::

    volume = load_volume(file_bytes, "scan.npy", spacing=(0.5, 0.5, 3.0))
    report = analyze_volume(volume)       # JSON-safe descriptive measurements
    plane = slice_view(volume, axis=0, index=10)

NPZ requires an explicitly selected key, obtained with list_npz_keys(). NPY,
NPZ, and raw-array spacing is an explicit user assertion in millimetres; when
omitted, physical measurements stay unavailable. NIfTI support is optional
and uses nibabel, native affine/header metadata, and known spatial units.
No reorientation or interpretation of array axes as anatomical planes occurs.

The configurable byte and voxel limits bound input arrays, not all temporary
working memory. Exact percentiles can require an additional array-sized copy.
No statistical sampling or estimated quantiles are substituted silently.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import gzip
from io import BytesIO
import itertools
import math
import operator
import struct
import zipfile

import numpy as np

try:  # Support both Streamlit's script directory and a package import.
    from .illustrations import fractional_pool_weights, haar_decompose
except ImportError:
    from illustrations import fractional_pool_weights, haar_decompose


DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_VOXELS = 128 * 1024 * 1024
_MAX_HEADER = 64 * 1024
_MAX_MEMBERS = 64


@dataclass(frozen=True)
class LoadedVolume:
    """Array plus numeric geometry only; no patient/header text is retained.

    affine and header_spacing retain native NIfTI spatial units. affine_mm
    exists only when units can be converted. spacing_mm is the norm of each
    affine column in mm, or explicit user spacing for an array-only format.
    The frozen container does not make its NumPy array immutable.
    """

    array: np.ndarray
    source_format: str = "array"
    selected_key: str | None = None
    spacing_mm: tuple[float, float, float] | None = None
    affine: np.ndarray | None = None
    affine_mm: np.ndarray | None = None
    header_spacing: tuple[float, float, float] | None = None
    spatial_unit: str = "unknown"
    spacing_source: str = "not_provided"
    notes: tuple[str, ...] = ()


def _limit(value, name):
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if isinstance(value, (bool, np.bool_)) or result <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _spacing(value):
    if value is None:
        return None
    try:
        spacing = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Spacing must be three positive finite values in mm.") from exc
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Spacing must be three positive finite values in mm.")
    return tuple(float(v) for v in spacing)


def _shape_dtype(shape, dtype, max_bytes, max_voxels):
    max_bytes = _limit(max_bytes, "max_bytes")
    max_voxels = _limit(max_voxels, "max_voxels")
    if len(shape) != 3 or any(not isinstance(x, (int, np.integer)) or x <= 0 for x in shape):
        raise ValueError("Only nonempty, exactly 3D volumes are supported; 4D is not squeezed.")
    dtype = np.dtype(dtype)
    if dtype.fields is not None or dtype.hasobject or dtype.kind not in "iuf":
        raise ValueError("Volume dtype must be real numeric; object, structured, complex, and boolean arrays are rejected.")
    count = math.prod(int(x) for x in shape)
    if count > max_voxels:
        raise ValueError(f"Volume has {count:,} voxels, exceeding the {max_voxels:,} voxel cap.")
    if count * dtype.itemsize > max_bytes:
        raise ValueError(f"Decoded array exceeds the {max_bytes:,} byte cap.")
    return dtype


def _chunks(array):
    return np.nditer(array, flags=["external_loop", "buffered"],
                     op_flags=["readonly"], order="K", buffersize=262144)


def _validate_array(array, max_bytes=DEFAULT_MAX_BYTES, max_voxels=DEFAULT_MAX_VOXELS):
    if not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array):
        raise ValueError("Provide a NumPy ndarray; masked arrays are not silently unmasked.")
    _shape_dtype(array.shape, array.dtype, max_bytes, max_voxels)
    missing = infinite = 0
    for chunk in _chunks(array):
        missing += int(np.count_nonzero(np.isnan(chunk)))
        infinite += int(np.count_nonzero(np.isinf(chunk)))
    if missing or infinite:
        raise ValueError(f"Volume must be finite: found {missing:,} NaN/missing and {infinite:,} infinite voxels out of {array.size:,}. Values were not filled or removed.")
    return array


def _upload_bytes(data, max_bytes):
    max_bytes = _limit(max_bytes, "max_bytes")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be in-memory bytes; pass upload.getvalue().")
    size = data.nbytes if isinstance(data, memoryview) else len(data)
    if size > max_bytes + _MAX_HEADER:
        raise ValueError("Uploaded file exceeds the configured byte cap plus header allowance.")
    return data if isinstance(data, bytes) else bytes(data)


def _npy_header(stream, max_bytes, max_voxels):
    """Inspect a small literal header before NumPy allocates the array."""
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("Not a valid NPY array member.")
    version = stream.read(2)
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError("Unsupported or truncated NPY version.")
    width = 2 if version[0] == 1 else 4
    raw_length = stream.read(width)
    if len(raw_length) != width:
        raise ValueError("Truncated NPY header.")
    length = int.from_bytes(raw_length, "little")
    if length > _MAX_HEADER:
        raise ValueError("NPY header exceeds the 64 KiB safety limit.")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated NPY header.")
    try:
        header = ast.literal_eval(raw.decode("utf-8" if version[0] == 3 else "latin1"))
        if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
            raise ValueError("Invalid NPY header fields.")
        if not isinstance(header["shape"], tuple) or not isinstance(header["fortran_order"], bool):
            raise ValueError("Invalid NPY shape/order.")
        _shape_dtype(header["shape"], np.dtype(header["descr"]), max_bytes, max_voxels)
    except (SyntaxError, TypeError, UnicodeError, OverflowError) as exc:
        raise ValueError("Malformed NPY header.") from exc
    return header


def _npz_archive(data, max_bytes):
    raw = _upload_bytes(data, max_bytes)
    # Reject oversized/multidisk/ZIP64 central directories before ZipFile
    # creates unbounded numbers of Python metadata objects.
    pos = raw.rfind(b"PK\x05\x06", max(0, len(raw) - 65557))
    if pos < 0 or pos + 22 > len(raw):
        raise ValueError("Not a supported NPZ ZIP archive.")
    _, disk, start_disk, disk_count, total, _, _, comment = struct.unpack_from("<4s4H2LH", raw, pos)
    if disk or start_disk or disk_count != total or total > _MAX_MEMBERS or pos + 22 + comment != len(raw):
        raise ValueError("NPZ must be a single archive with at most 64 members and no trailing payload.")
    try:
        archive = zipfile.ZipFile(BytesIO(raw), "r")
        infos = archive.infolist()
        names = [i.filename for i in infos]
        if len(names) != len(set(names)) or not infos:
            raise ValueError("NPZ contains duplicate member names or no arrays.")
        if any(i.is_dir() or not i.filename.endswith(".npy") or i.flag_bits & 1 for i in infos):
            raise ValueError("NPZ must contain only unencrypted NPY array members.")
        if sum(i.file_size for i in infos) > max_bytes + len(infos) * _MAX_HEADER:
            raise ValueError("NPZ's total declared uncompressed size exceeds the configured cap.")
        return archive
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Malformed NPZ archive.") from exc


def list_npz_keys(data, *, max_bytes=DEFAULT_MAX_BYTES, max_voxels=DEFAULT_MAX_VOXELS):
    """List explicit NPZ choices without loading arrays or running pickle.

    Non-volume auxiliary arrays may be listed; the chosen array is validated
    on load. No key is selected automatically, even if there is only one.
    """
    _limit(max_voxels, "max_voxels")
    with _npz_archive(data, max_bytes) as archive:
        return [info.filename[:-4] for info in archive.infolist()]


def _load_nifti(raw, filename, max_bytes, max_voxels):
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ValueError("NIfTI support requires the optional nibabel package.") from exc
    if filename.lower().endswith(".gz"):
        try:
            with gzip.GzipFile(fileobj=BytesIO(raw), mode="rb") as compressed:
                raw = compressed.read(max_bytes + _MAX_HEADER + 1)
        except (OSError, EOFError) as exc:
            raise ValueError("Malformed compressed NIfTI file.") from exc
        if len(raw) > max_bytes + _MAX_HEADER:
            raise ValueError("Decompressed NIfTI exceeds the configured byte cap.")
    if len(raw) < 4:
        raise ValueError("Truncated NIfTI file.")
    sizes = (int.from_bytes(raw[:4], "little"), int.from_bytes(raw[:4], "big"))
    cls = nib.Nifti1Image if 348 in sizes else nib.Nifti2Image if 540 in sizes else None
    if cls is None:
        raise ValueError("Only single-file NIfTI-1/NIfTI-2 volumes are supported.")
    try:
        header = cls.header_class.from_fileobj(BytesIO(raw), check=False)
        _shape_dtype(header.get_data_shape(), header.get_data_dtype(), max_bytes, max_voxels)
        header_spacing = _spacing(header.get_zooms()[:3])
        image = cls.from_bytes(raw)
        proxy = image.dataobj
        # Nontrivial NIfTI scaling can materialize a float64 array.
        scaled_dtype = (np.result_type(proxy.dtype, np.float64)
                        if proxy.slope != 1.0 or proxy.inter != 0.0 else proxy.dtype)
        _shape_dtype(image.shape, scaled_dtype, max_bytes, max_voxels)
        affine = np.asarray(image.affine, dtype=np.float64)
        if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
            raise ValueError("NIfTI affine must be finite and 4 by 4.")
        norms = np.linalg.norm(affine[:3, :3], axis=0)
        if np.any(norms <= 0) or not np.all(np.isfinite(norms)) or np.linalg.det(affine[:3, :3]) == 0:
            raise ValueError("NIfTI affine has degenerate spatial geometry.")
        spatial_unit = header.get_xyzt_units()[0]
        factor = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}.get(spatial_unit)
        affine_mm = affine.copy() if factor is not None else None
        if affine_mm is not None:
            affine_mm[:3, :] *= factor
        spacing_mm = tuple(float(x * factor) for x in norms) if factor is not None else None
        notes = ["Native array order retained; axis views are index planes, not assumed anatomical planes."]
        if factor is None:
            notes.append("NIfTI spatial units are unknown; no millimetre dimensions are inferred.")
        if int(header["qform_code"]) == 0 and int(header["sform_code"]) == 0:
            notes.append("No coded qform/sform: nibabel's fallback affine is descriptive, not evidence of anatomical registration.")
        array = _validate_array(np.asanyarray(proxy), max_bytes, max_voxels)
        return LoadedVolume(array, "nifti", spacing_mm=spacing_mm, affine=affine,
                            affine_mm=affine_mm, header_spacing=header_spacing,
                            spatial_unit=spatial_unit, spacing_source="nifti_affine",
                            notes=tuple(notes))
    except (ValueError, OSError, TypeError, EOFError, KeyError,
            nib.spatialimages.HeaderDataError, nib.filebasedimages.ImageFileError) as exc:
        raise ValueError(f"Cannot load this 3D NIfTI volume: {exc}") from exc


def load_volume(data, filename, *, spacing=None, npz_key=None,
                max_bytes=DEFAULT_MAX_BYTES, max_voxels=DEFAULT_MAX_VOXELS):
    """Safely decode bytes of one explicit .npy/.npz/.nii/.nii.gz volume.

    NIfTI uses its actual affine/header; passing a spacing override is rejected.
    NPY/NPZ spacing, when provided, is an explicit three-value assertion in mm.
    Four-dimensional inputs, NaNs, infinities and object arrays are rejected.
    """
    max_bytes = _limit(max_bytes, "max_bytes")
    max_voxels = _limit(max_voxels, "max_voxels")
    raw = _upload_bytes(data, max_bytes)
    name = str(filename).lower()
    if name.endswith((".nii", ".nii.gz")):
        if spacing is not None or npz_key is not None:
            raise ValueError("NIfTI geometry comes from its affine/header; do not supply spacing or an NPZ key.")
        return _load_nifti(raw, name, max_bytes, max_voxels)
    spacing_mm = _spacing(spacing)
    try:
        if name.endswith(".npy"):
            if npz_key is not None:
                raise ValueError("npz_key applies only to NPZ files.")
            _npy_header(BytesIO(raw), max_bytes, max_voxels)
            array = np.load(BytesIO(raw), allow_pickle=False, max_header_size=_MAX_HEADER)
            source_format = "npy"
        elif name.endswith(".npz"):
            with _npz_archive(raw, max_bytes) as archive:
                members = {i.filename[:-4]: i for i in archive.infolist()}
                if not isinstance(npz_key, str) or npz_key not in members:
                    raise ValueError("Choose an explicit existing NPZ array key before loading.")
                with archive.open(members[npz_key]) as member:
                    _npy_header(member, max_bytes, max_voxels)
                payload = archive.read(members[npz_key])
                array = np.load(BytesIO(payload), allow_pickle=False, max_header_size=_MAX_HEADER)
            source_format = "npz"
        else:
            raise ValueError("Supported uploads are .npy, .npz, .nii and .nii.gz.")
    except (OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Malformed volume file: {exc}") from exc
    _validate_array(array, max_bytes, max_voxels)
    return LoadedVolume(array, source_format, npz_key, spacing_mm=spacing_mm,
                        spatial_unit="mm" if spacing_mm else "unknown",
                        spacing_source="user_mm" if spacing_mm else "not_provided",
                        notes=("Array axes retain file order; no anatomical orientation is inferred.",))


def _pool_to_four(array):
    """Separable fractional pooling without converting the full array to float64.

    Boundary-weighted reductions implement the existing illustration's exact
    overlap weights. Very long axes use the same formula without allocating
    a 4-by-axis-length weight matrix. Largest axes are reduced first.
    """
    current = array
    for axis in np.argsort(array.shape)[::-1]:
        axis = int(axis)
        n = current.shape[axis]
        width = n / 4.0
        weights = fractional_pool_weights(n) if n <= 8192 else None
        shape = list(current.shape)
        shape[axis] = 4
        output = np.empty(shape, dtype=np.float64)
        for b in range(4):
            start, stop = b * width, (b + 1) * width
            first, last = int(math.floor(start)), int(math.ceil(stop)) - 1
            if first == last:
                value = np.take(current, first, axis=axis)
            else:
                region = [slice(None)] * 3
                region[axis] = slice(first, last + 1)
                value = np.sum(current[tuple(region)], axis=axis, dtype=np.float64)
                first_overlap = weights[b, first] * width if weights is not None else first + 1 - start
                last_overlap = weights[b, last] * width if weights is not None else stop - last
                if first_overlap < 1:
                    value -= (1 - first_overlap) * np.take(current, first, axis=axis)
                if last_overlap < 1:
                    value -= (1 - last_overlap) * np.take(current, last, axis=axis)
                value /= width
            destination = [slice(None)] * 3
            destination[axis] = b
            output[tuple(destination)] = value
        current = output
    return current


def _moments(array):
    count, mean, m2 = 0, 0.0, 0.0
    for block in _chunks(array):
        values = np.asarray(block, dtype=np.float64)
        n = values.size
        block_mean = float(values.mean())
        block_m2 = float(np.sum((values - block_mean)**2))
        delta = block_mean - mean
        total = count + n
        # Multiplication yields inf under float overflow; Python's **2 can
        # raise OverflowError before the caller can issue a useful message.
        m2 += block_m2 + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    return mean, math.sqrt(max(m2 / count, 0.0))


def analyze_volume(volume, *, spacing=None, max_bytes=DEFAULT_MAX_BYTES,
                   max_voxels=DEFAULT_MAX_VOXELS):
    """Return exact descriptive statistics, geometry and pooled Haar energies.

    Accepted inputs are strictly finite, so finite_fraction=1 and missing/
    infinite fractions=0; invalid inputs report counts in their exception.
    Dimensions are voxel-cell support lengths n*spacing, while center spans
    are (n-1)*spacing. Affine determinant, not product of spacings, determines
    voxel volume for sheared NIfTI. Unknown spatial units leave mm fields null.

    Haar energies describe this 4-cube's squared intensity coefficients, not
    diagnostic information, lesion scores, source-volume energy, or accuracy.
    Energy fractions are null when all coefficients have zero energy.
    """
    if isinstance(volume, LoadedVolume):
        if spacing is not None:
            raise ValueError("Specify spacing at load time; do not override LoadedVolume geometry.")
        loaded = volume
    else:
        user_spacing = _spacing(spacing)
        loaded = LoadedVolume(volume, spacing_mm=user_spacing,
                              spatial_unit="mm" if user_spacing else "unknown",
                              spacing_source="user_mm" if user_spacing else "not_provided")
    array = _validate_array(loaded.array, max_bytes, max_voxels)
    spacing_mm = _spacing(loaded.spacing_mm)
    with np.errstate(over="ignore", invalid="ignore"):
        mean, std = _moments(array)
        levels = [0, 1, 5, 25, 50, 75, 95, 99, 100]
        quantiles = np.percentile(array, levels, method="linear")
        pooled = _pool_to_four(array)
        coefficients = haar_decompose(pooled)
        squared = coefficients**2
    if not np.all(np.isfinite([mean, std, *quantiles, *squared])):
        raise ValueError("Numeric summaries exceed float64 range; input intensities are too large.")
    indices = np.indices((4, 4, 4)).reshape(3, 64)
    coarse = np.all(indices < 2, axis=0)
    coarse[0] = False
    fine = ~np.all(indices < 2, axis=0)
    global_energy = float(squared[0])
    coarse_energy = float(squared[coarse].sum())
    fine_energy = float(squared[fine].sum())
    total = global_energy + coarse_energy + fine_energy
    if not math.isfinite(total):
        raise ValueError("Summed Haar energy exceeds float64 range; input intensities are too large.")
    energy = {"global": global_energy, "coarse_detail": coarse_energy,
              "fine_detail": fine_energy, "detail_total": coarse_energy + fine_energy,
              "total": total,
              "fraction_global": global_energy / total if total else None,
              "fraction_coarse_detail": coarse_energy / total if total else None,
              "fraction_fine_detail": fine_energy / total if total else None}
    support = [n*s for n, s in zip(array.shape, spacing_mm)] if spacing_mm else None
    spans = [(n-1)*s for n, s in zip(array.shape, spacing_mm)] if spacing_mm else None
    voxel_volume = math.prod(spacing_mm) if spacing_mm else None
    bounds = None
    if loaded.affine_mm is not None:
        affine_mm = np.asarray(loaded.affine_mm, dtype=float)
        corners = np.array(list(itertools.product(*[(-0.5, n-0.5) for n in array.shape])))
        physical = corners @ affine_mm[:3, :3].T + affine_mm[:3, 3]
        bounds = {"min": physical.min(axis=0).tolist(), "max": physical.max(axis=0).tolist()}
        voxel_volume = float(abs(np.linalg.det(affine_mm[:3, :3])))
    geometry_numbers = (support or []) + (spans or [])
    if voxel_volume is not None:
        geometry_numbers.append(voxel_volume)
    if bounds is not None:
        geometry_numbers += bounds["min"] + bounds["max"]
    if not np.all(np.isfinite(geometry_numbers)):
        raise ValueError("Physical geometry exceeds float64 range; spacing or affine values are too large.")
    return {
        "shape": list(array.shape), "dtype": str(array.dtype),
        "n_voxels": int(array.size), "nbytes": int(array.nbytes),
        "finite_fraction": 1.0, "missing_fraction": 0.0, "inf_fraction": 0.0,
        "min": float(quantiles[0]), "max": float(quantiles[-1]), "mean": mean, "std": std,
        "percentiles": {f"p{k}": float(v) for k, v in zip(levels, quantiles)},
        "spacing_mm": list(spacing_mm) if spacing_mm else None,
        "axis_support_lengths_mm": support, "axis_center_spans_mm": spans,
        "voxel_volume_mm3": voxel_volume, "world_bounds_mm": bounds,
        "coordinate_mode": "mm" if spacing_mm else "index",
        "pooled_cube": pooled.tolist(), "haar_coefficients": coefficients.tolist(),
        "haar_energy": energy, "source_format": loaded.source_format,
        "selected_key": loaded.selected_key, "spatial_unit": loaded.spatial_unit,
        "spacing_source": loaded.spacing_source,
        "affine": loaded.affine.tolist() if loaded.affine is not None else None,
        "affine_mm": loaded.affine_mm.tolist() if loaded.affine_mm is not None else None,
        "notes": list(loaded.notes),
    }


def slice_view(volume, axis, index):
    """Return a 2D index-plane view with original axis order, no reorientation."""
    array = volume.array if isinstance(volume, LoadedVolume) else volume
    if not isinstance(array, np.ndarray) or array.ndim != 3:
        raise ValueError("slice_view expects an exactly 3D NumPy volume.")
    try:
        axis, index = operator.index(axis), operator.index(index)
    except TypeError as exc:
        raise ValueError("axis and index must be integers.") from exc
    if axis not in (0, 1, 2) or not 0 <= index < array.shape[axis]:
        raise ValueError("Slice axis or index is outside the volume.")
    selection = [slice(None)] * 3
    selection[axis] = index
    return array[tuple(selection)]


def slice_preview(volume, axis, index, *, max_per_axis=512):
    """Return a bounded index-strided slice view and its (row, column) strides.

    This is display-only subsampling without interpolation or a full-plane
    copy. A preview element [r, c] is the original plane's
    [r * strides[0], c * strides[1]]. Statistics continue to use the original
    volume. Every nonempty preview dimension is at most max_per_axis.
    """
    limit = _limit(max_per_axis, "max_per_axis")
    plane = slice_view(volume, axis, index)
    if not plane.size:
        raise ValueError("Slice preview requires a nonempty plane.")
    strides = tuple(max(1, (n + limit - 1) // limit) for n in plane.shape)
    return plane[::strides[0], ::strides[1]], strides
