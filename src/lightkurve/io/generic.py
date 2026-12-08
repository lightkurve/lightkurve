"""Read a generic FITS table containing a light curve."""
import logging
import warnings

from astropy.io import fits
from astropy.table import Table
from astropy.time import Time, TimeDelta
from astropy.units import UnitsWarning
import astropy.units as u
import numpy as np

from ..utils import validate_method
from ..lightcurve import LightCurve
from ..units import ppm


log = logging.getLogger(__name__)


def read_generic_lightcurve(
    filename,
    time_column="time",
    flux_column="flux",
    flux_err_column="flux_err",
    quality_column="quality",
    cadenceno_column="cadenceno",
    centroid_col_column="mom_centr1",
    centroid_row_column="mom_centr2",
    time_format=None,
    ext=1,
):
    """Read a light curve stored as a table in a FITS file.

    This is the fallback reader used by `~lightkurve.read` when a file is not
    recognized as a Kepler, K2 or TESS data product, and it can be called
    directly to read custom light curves, e.g. files written with
    `LightCurve.to_fits() <lightkurve.LightCurve.to_fits>` or produced by
    other pipelines. Column names in the file are converted to lowercase, so the
    ``*_column`` arguments should be given in lowercase.

    Parameters
    ----------
    filename : str, `~astropy.io.fits.HDUList`, or file-like object
        Path or URL of the FITS file, an already opened `~astropy.io.fits.HDUList`,
        or an Amazon S3 URI starting with ``s3://``.
    time_column : str
        Name of the column containing the time values. Default: ``"time"``.
    flux_column : str
        Name of the column to use as ``flux``. Default: ``"flux"``.
    flux_err_column : str
        Name of the column to use as ``flux_err``. If it is not present,
        ``"<flux_column>_err"`` is tried instead. Default: ``"flux_err"``.
    quality_column : str
        Name of the column to use as ``quality``, if present. Default: ``"quality"``.
    cadenceno_column : str
        Name of the column to use as ``cadenceno``, if present. Default: ``"cadenceno"``.
    centroid_col_column : str
        Name of the column to use as ``centroid_col``, if present. Default: ``"mom_centr1"``.
    centroid_row_column : str
        Name of the column to use as ``centroid_row``, if present. Default: ``"mom_centr2"``.
    time_format : str, optional
        `~astropy.time.Time` format of the time column, e.g. ``"jd"``, ``"mjd"``,
        ``"btjd"`` or ``"bkjd"``. If not given, it is inferred from the FITS
        header (``BJDREFI`` for Kepler/TESS, or the FITS standard ``MJDREF[I/F]``
        and ``JDREF[I/F]`` keywords, whose value is added to the time column).
        A ``ValueError`` is raised if no reference time can be found.
    ext : int or str
        Index or name of the FITS extension that contains the table. Default: ``1``.

    Returns
    -------
    lc : `~lightkurve.LightCurve`
        The light curve. Header values such as ``OBJECT``, ``MISSION``/``TELESCOP``,
        ``RA_OBJ`` and ``DEC_OBJ`` are stored in ``lc.meta``.

    Examples
    --------
    Read a light curve written with `~lightkurve.LightCurve.to_fits`::

        >>> import lightkurve as lk
        >>> from lightkurve.io.generic import read_generic_lightcurve
        >>> lc = read_generic_lightcurve("my_lightcurve.fits", time_format="jd")  # doctest: +SKIP
    """
    to_close_hdul = True
    if (isinstance(filename, str) and filename.startswith('s3://')):
        # Filename is an S3 cloud URI
        log.debug('Reading file from AWS S3 cloud.')
        hdulist = fits.open(filename, use_fsspec=True, fsspec_kwargs={"anon": True})
    elif isinstance(filename, fits.HDUList):
        hdulist, to_close_hdul = filename, False # Allow HDUList to be passed
    else:
        hdulist = fits.open(filename)

    try:
        # Raise an exception if the requested extension is invalid
        if isinstance(ext, str):
            validate_method(ext, supported_methods=[hdu.name.lower() for hdu in hdulist])
        with warnings.catch_warnings():
            # By default, AstroPy emits noisy warnings about units commonly used
            # in archived TESS data products (e.g., "e-/s" and "pixels").
            # We ignore them here because they don't affect Lightkurve's features.
            # Inconsistencies between TESS data products and the FITS standard
            # out to be addressed at the archive level. (See issue #1216.)
            warnings.simplefilter("ignore", category=UnitsWarning)
            tab = Table.read(hdulist[ext], format="fits")

        # Make sure the meta data also includes header fields from extension #0
        tab.meta.update(hdulist[0].header)

        tab.meta = {k: v for k, v in tab.meta.items()}

        for colname in tab.colnames:
            # Ensure units have the correct astropy format
            # Speed-up: comparing units by their string representation is 1000x
            # faster than performing full-blown unit comparison
            unitstr = str(tab[colname].unit)
            if unitstr == "e-/s":
                tab[colname].unit = "electron/s"
            # Fixes issue #1504
            if unitstr == "electron / s": #lightcurve.to_fits() saves as this string
                tab[colname].unit = "electron/s"
            elif unitstr == "pixels":
                tab[colname].unit = "pixel"
            elif unitstr == "ppm" and repr(tab[colname].unit).startswith("Unrecognized"):
                # Workaround for issue #956
                tab[colname].unit = ppm
            elif unitstr == "ADU":
                tab[colname].unit = "adu"
            elif unitstr.lower() == "unitless":
                tab[colname].unit = ""
            elif unitstr.lower() == "degcelcius":
                # CDIPS has non-astropy units
                tab[colname].unit = "deg_C"
            # Rename columns to lowercase
            tab.rename_column(colname, colname.lower())

        # Some KEPLER files used to have a T column instead of TIME.
        if time_column == "time" and "time" not in tab.columns and "t" in tab.colnames:
            tab.rename_column("t", "time")
        if time_column != "time":
            tab.rename_column(time_column, "time")

        # We *have* to remove rows with TIME=NaN because the Astropy Time
        # object does not support the presence of NaNs.
        # Fortunately, such rows are always bad data.
        nans = np.isnan(tab["time"].data)
        if np.any(nans):
            log.debug("Ignoring {} rows with NaN times".format(np.sum(nans)))
        tab = tab[~nans]

        # Set default reference time value to 0.0
        reference_time_value = 0.0

        # Prepare a special time column
        if not time_format:
            # Check for the Kepler and TESS special cases
            if hdulist[ext].header.get("BJDREFI") == 2454833: # Kepler specific
                time_format = "bkjd"
            elif hdulist[ext].header.get("BJDREFI") == 2457000: # TESS specific
                time_format = "btjd"
            # Work through options from the FITS Standard  v4.0 Section 9.2.2
            elif ("MJDREFI" in hdulist[ext].header) and ("MJDREFF" in hdulist[ext].header):  # Check if MJDREFI and MJDREFF set
                time_format = "mjd"
                reference_time_value = hdulist[ext].header.get("MJDREFI") + hdulist[ext].header.get("MJDREFF")
            elif "MJDREF" in hdulist[ext].header:  # Check if MJDREF set
                time_format = "mjd"
                reference_time_value = hdulist[ext].header.get("MJDREF")
            elif ("JDREFI" in hdulist[ext].header) and ("JDREFF" in hdulist[ext].header):  # Check if JDREFI and JDREFF set
                time_format = "jd"
                reference_time_value = hdulist[ext].header.get("JDREFI") + hdulist[ext].header.get("JDREFF")
            elif "JDREF" in hdulist[ext].header:  # Check if JDREF set
                time_format = "jd"
                reference_time_value = hdulist[ext].header.get("JDREF")
            # make compatible with normalized light curves without absolute start sime (see #1502) 
            elif hdulist[ext].header.get("TIMESYS") == "local":
                try:
                    unit = u.Unit(hdulist[ext].header.get("TUNIT1"))    # Modified to account such that TUNIT1 dictates the astropy.time unit
                    time = TimeDelta(
                        tab["time"].data*unit,    # CHOICE: if you multiply by u.h, will turn values to fractional day which is in agreement with time_format
                    )
                    tab.remove_column("time")
                except:
                    raise KeyError(f"Unclear unit for local time system: TUNIT1 must be astropy.unit value.")            # Error handling for invalid astropy.unit value or if the TUNIT1 keyword is missing from header         
            # Check for nonstandard, format-flavored values of TIMESYS
            elif hdulist[ext].header.get("TIMESYS") == "mjd":
                time_format = 'mjd'
            elif hdulist[ext].header.get("TIMESYS") == "jd":
                time_format = 'jd'
            # Raise error if reference time (or related variants) not found
            else:
                raise ValueError(f"No reference time found in {filename}. Pass in a common time_format manually, or edit the FITS header.")
        if 'time' not in locals():
            if (tab["time"].unit is not None) and (tab["time"].unit != u.d) and (type(tab["time"].unit) is not u.UnrecognizedUnit):
                # If time column is in a recognized unit other than days...
                tab["time"] = tab["time"].to(u.d, copy=False) # ...convert to days.
            tab["time"] += reference_time_value  # Add reference time to the time column values
            time = Time(
                tab["time"].data,
                scale=hdulist[ext].header.get("TIMESYS", "tdb").lower(),
                format=time_format,
            )
            tab.remove_column("time")

        # For backwards compatibility with Lightkurve v1.x,
        # we make sure standard columns and attributes exist.
        if "flux" not in tab.columns:
            tab.add_column(tab[flux_column], name="flux", index=0)
        if "flux_err" not in tab.columns:
            # Try falling back to `{flux_column}_err` if possible
            if flux_err_column not in tab.columns:
                flux_err_column = flux_column + "_err"
            if flux_err_column in tab.columns:
                tab.add_column(tab[flux_err_column], name="flux_err", index=1)
        if "quality" not in tab.columns and quality_column in tab.columns:
            tab.add_column(tab[quality_column], name="quality", index=2)
        if "cadenceno" not in tab.columns and cadenceno_column in tab.columns:
            tab.add_column(tab[cadenceno_column], name="cadenceno", index=3)
        if "centroid_col" not in tab.columns and centroid_col_column in tab.columns:
            tab.add_column(tab[centroid_col_column], name="centroid_col", index=4)
        if "centroid_row" not in tab.columns and centroid_row_column in tab.columns:
            tab.add_column(tab[centroid_row_column], name="centroid_row", index=5)

        tab.meta["LABEL"] = hdulist[0].header.get("OBJECT")
        tab.meta["MISSION"] = hdulist[0].header.get(
            "MISSION", hdulist[0].header.get("TELESCOP")
        )
        tab.meta["RA"] = hdulist[0].header.get("RA_OBJ")
        tab.meta["DEC"] = hdulist[0].header.get("DEC_OBJ")
        tab.meta["FILENAME"] = filename
        # issue 1371 - 
        # When reading in a file saved with to_fits, the flux source is not known
        # We could save the flux_origin keyword, but that is an incomplete story, 
        # as we don't know if other manipulation (like detrending) also occurred
        # So, we populate the 'FLUX_ORIGIN' meta data with 'to_fits' to contain that ambiguity 
        if ("CREATOR" in hdulist[0].header) and (hdulist[0].header["CREATOR"] == 'lightkurve.LightCurve.to_fits()'):
            tab.meta["FLUX_ORIGIN"] = "lightkurve.LightCurve.to_fits()"
        else:
            tab.meta["FLUX_ORIGIN"] = flux_column

        return LightCurve(time=time, data=tab)
    finally:
        if to_close_hdul:
            # avoid hdulist closing from emitting exceptions
            hdulist.close(output_verify="warn")
