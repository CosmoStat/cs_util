"""CAT.

:Name: cat.py

:Description: This script contains methods to read and write galaxy catalogues.

:Author: Martin Kilbinger <martin.kilbinger@cea.fr>

"""

import os
from datetime import datetime

from importlib.metadata import version
import numpy as np
import healpy as hp

from astropy.io import fits
from astropy.io import ascii
from astropy.table import Table


def write_header_info_sp(
    primary_header,
    software_name="cs_util",
    software_version="unknown",
    author=None,
):
    """Write Header Info sp_validation.

    Write information about software and run to FITS header

    Parameters
    ----------
    primary_header : dict
       FITS header information
    software_name : str, optional
        software name; default is "cs_util"
    software_version : str, optional
        version; default is current cs_util version
    author : str, optional
        author name; if ``None`` (default), read from os.environ["USER"],
        or if not set in env, "unknown"

    Returns
    -------
    dict
        updated FITS header information

    """
    if software_version is None:
        software_version = version("cs_util")

    if author is None:
        if "USER" in os.environ:
            author = os.environ["USER"]
        else:
            author = "unknown"
    else:
        author = "unknown"

    primary_header["AUTHOR"] = (author, "Who ran the software")
    primary_header["SOFTNAME"] = (software_name, "Software name")
    primary_header["SOFTVERS"] = (software_version, "software version")
    primary_header["DATE"] = (
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "Creation date",
    )

    return primary_header


def add_shear_bias_to_header(primary_header, R, R_shear, R_select, c):
    """Add Shear Bias To Header.

    Add information about multiplicative and additive shear bias
    from metacalibration to FITS header.

    Parameters
    ----------
    primary_header : dict
        FITS header information
    R : 2x2 matrix
        full response matrix
    R_shear : 2x2-matrix
        shear response matrix
    R_select : 2x2-matrix
        selection response matrix
    c : 2-tuple
        additive bias

    """
    primary_header["R"] = (r"<R>", r"Mean full response <R_shear> + <R_select>")
    primary_header["R_11"] = (R[0, 0], "Full response matrix comp 1 1")
    primary_header["R_12"] = (R[0, 1], "Full response matrix comp 1 2")
    primary_header["R_21"] = (R[1, 0], "Full response matrix comp 2 1")
    primary_header["R_22"] = (R[1, 1], "Full response matrix comp 2 2")

    primary_header["R_g"] = (r"<R_g>", r"Mean shear response matrix <R_shear>")
    primary_header["R_g11"] = (R_shear[0, 0], "Mean shear resp matrix comp 1 1")
    primary_header["R_g12"] = (R_shear[0, 1], "Mean shear resp matrix comp 1 2")
    primary_header["R_g21"] = (R_shear[1, 0], "Mean shear resp matrix comp 2 1")
    primary_header["R_g22"] = (R_shear[1, 1], "Mean shear resp matrix comp 2 2")

    primary_header["R_S"] = (
        r"<R_S>",
        r"Global selection response matrix <R_select>",
    )
    primary_header["R_S11"] = (
        R_select[0, 0],
        "Global selection resp matrix comp 1 1",
    )
    primary_header["R_S12"] = (
        R_select[0, 1],
        "Global selection resp matrix comp 1 2",
    )
    primary_header["R_S21"] = (
        R_select[1, 0],
        "Global selection resp matrix comp 2 1",
    )
    primary_header["R_S22"] = (
        R_select[1, 1],
        "Global selection resp matrix comp 2 2",
    )

    primary_header["c_1"] = (c[0], "Additive bias 1st comp")
    primary_header["c_2"] = (c[1], "Additive bias 2nd comp")


def write_ascii_table_file(cols, names, fname):
    """Write Ascii Table File.

    Write ASCII file with table data.

    Parameters
    ----------
    cols : list
        data columns
    names : list of str
        column names
    fname : str
        output file name

    """
    t = Table(cols, names=names)
    with open(fname, "w") as fout:
        ascii.write(t, fout, delimiter="\t")


def write_fits_BinTable_file(
    cols,
    output_path,
    R=None,
    R_shear=None,
    R_select=None,
    c=None,
):
    """Write Fits Bin Table File.

    Write columns to FITS file as BinaryTable

    Parameters
    ----------
    cols : list of fits.Column
        column data
    output_path : str
        output file path
    R : np.matrix(2, 2), optional
        total response matrix
    R_shear : np.matrix(2, 2), optional
        shear response matrix
    R_select : np.matrix(2, 2), optional
        selection response matrix
    c : np.array(2), optional
        additive bias components

    """
    table_hdu = fits.BinTableHDU.from_columns(cols)

    # Primary HDU with information in header
    primary_header = fits.Header()
    primary_header = write_header_info_sp(primary_header)
    if R is not None:
        add_shear_bias_to_header(primary_header, R, R_shear, R_select, c)
    primary_hdu = fits.PrimaryHDU(header=primary_header)

    hdu_list = fits.HDUList([primary_hdu, table_hdu])
    hdu_list.writeto(output_path, overwrite=True)


def read_fits_to_dict(file_path):
    """Read Fits To Dict.

    Read FITS file and return dictionary.

    Parameters
    ----------
    file_path : str
        input file path

    Returns
    -------
    dict
        file content

    Raises
    ------
    IOError
        if input file is not found
    """
    if not os.path.exists(file_path):
        raise IOError(f"Input file '{file_path}' not found")

    hdu_list = fits.open(file_path)
    data_input = hdu_list[1].data
    col_names = hdu_list[1].data.dtype.names
    data = {}
    for col_name in col_names:
        data[col_name] = data_input[col_name]

    return data


def bin_edges2centers(bin_edges):
    """Bin Edges To Centers.

    Transform bin edge values to central values.

    Parameters
    ----------
    bin_edges : list
        bin edge values

    Returns
    -------
    list
        bin central values

    """
    bin_means = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    return bin_means


def read_dndz(file_path):
    """Read Dndz.

    Read redshift histogram from file.

    Parameters
    ----------
    file_path : str
        input file path

    Returns
    -------
    np.array
        redshift bin centers
    np.array
        number densities
    np.array
        redshift bin edges; one less than centers and density arrays

    """
    try:
        # Expecting header line "# z dn_dz"
        dat = ascii.read(file_path, format="commented_header")
        missing = [col for col in ("z", "dn_dz") if col not in dat.dtype.names]
        if missing:
            raise ValueError(
                f"Missing columns in dndz path {file_path}: {missing}"
            )
    except:
        # No header line
        dat = ascii.read(file_path)
        dat.rename_column("col1", "z")
        dat.rename_column("col2", "dn_dz")

    # Remove last n(z) value which should be zero, to match bin centers
    tolerance = 1e-5
    if dat["dn_dz"][-1] / sum(dat["dn_dz"]) > tolerance:
        raise ValueError("dn_dz at last z-edge = {dat['dn_dz'][-1]}, no zero")

    nz = dat["dn_dz"][:-1]
    z_edges = dat["z"]

    z_centers = bin_edges2centers(z_edges)

    return z_centers, nz, z_edges


def read_hp_mask(input_path, nest=None, dtype=None, verbose=False):
    """Read a HEALPix mask FITS file.

    By default reads the map in its native pixel ordering (``RING`` or
    ``NESTED``) and native storage dtype, avoiding unnecessary reordering or
    upcasting of large masks.

    Parameters
    ----------
    input_path : str or os.PathLike
        Path to the HEALPix FITS mask file.
    nest : bool or None, optional
        Requested pixel ordering: ``True`` for NESTED, ``False`` for RING, or
        ``None`` (default) to keep the file's native ordering.
    dtype : numpy.dtype or None, optional
        Output array dtype passed to :func:`healpy.read_map`. Default ``None``
        preserves the FITS file's native dtype.
    verbose : bool, optional
        Print progress message if ``True``; default is ``False``.

    Returns
    -------
    mask : numpy.ndarray
        HEALPix mask array.
    is_nest : bool
        ``True`` if ``mask`` is in NESTED ordering, ``False`` if RING.
    nside : int
        HEALPix resolution parameter ``NSIDE``.

    Raises
    ------
    ValueError
        If ``nest is None`` and the FITS ``ORDERING`` keyword is missing or
        unrecognised.
    """
    path = os.fspath(input_path)
    if verbose:
        print(f"Reading mask {path}...")

    mask, header = hp.read_map(path, h=True, nest=nest, dtype=dtype)
    header_dict = {str(key).strip().upper(): val for key, val in header}

    if nest is None:
        ordering = str(header_dict.get("ORDERING", "")).strip().upper()
        if ordering in ("NESTED", "NEST"):
            is_nest = True
        elif ordering == "RING":
            is_nest = False
        else:
            raise ValueError(
                f"Unrecognised or missing ORDERING header in '{path}': {ordering!r}"
            )
    else:
        is_nest = bool(nest)

    nside = (
        int(header_dict["NSIDE"])
        if "NSIDE" in header_dict
        else int(hp.get_nside(mask))
    )
    return mask, is_nest, nside


def mask_area_deg2(mask):
    """Compute the effective footprint area of a HEALPix mask in deg^2.

    Supports binary (boolean or integer) masks and floating-point fractional
    completeness masks in ``[0, 1]``. Non-finite values, ``healpy.UNSEEN``,
    and non-positive pixels are excluded.

    Parameters
    ----------
    mask : str, os.PathLike, or array-like
        Path to a HEALPix FITS mask file (read in its native ordering and
        storage dtype) or a 1D HEALPix map array.

    Returns
    -------
    float
        Effective footprint area in square degrees.
    """
    if isinstance(mask, (str, os.PathLike)):
        arr, _, nside = read_hp_mask(mask, nest=None, dtype=None)
    else:
        arr = np.asarray(mask)
        nside = int(hp.get_nside(arr))

    if np.issubdtype(arr.dtype, np.floating):
        # Excludes NaN, +/-inf, hp.UNSEEN (negative), and zero/negative pixels.
        valid = np.isfinite(arr) & (arr > 0)
        eff_npix = float(np.sum(arr[valid], dtype=np.float64))
    else:
        eff_npix = float(np.count_nonzero(arr > 0))

    return eff_npix * float(hp.nside2pixarea(nside, degrees=True))


def occupied_area_deg2(ra, dec, nside=4096, weights=None):
    """Estimate footprint area in deg^2 by counting occupied HEALPix pixels.

    Bins sky positions onto a HEALPix grid at resolution ``nside`` and
    multiplies the number of unique occupied pixels by the pixel area in
    square degrees. This avoids allocating a full-sky map and provides a fast
    fallback when no explicit survey footprint mask is available; prefer
    :func:`mask_area_deg2` when an explicit mask exists.

    Parameters
    ----------
    ra : array-like
        Right ascension coordinates in degrees.
    dec : array-like
        Declination coordinates in degrees.
    nside : int, optional
        HEALPix resolution parameter; default is ``4096``.
    weights : array-like, optional
        Per-object weights. When provided, only objects with ``weights > 0``
        contribute.

    Returns
    -------
    float
        Occupied footprint area in square degrees.
    """
    ra_arr = np.asarray(ra, dtype=np.float64)
    dec_arr = np.asarray(dec, dtype=np.float64)
    if weights is not None:
        keep = np.asarray(weights) > 0
        ra_arr = ra_arr[keep]
        dec_arr = dec_arr[keep]
    if ra_arr.size == 0:
        return 0.0

    pix = hp.ang2pix(nside, ra_arr, dec_arr, lonlat=True)
    return float(np.unique(pix).size * hp.nside2pixarea(nside, degrees=True))
