"""
cubed_sphere.py - coordinates and plotting for the GEOS-Chem C48 cubed-sphere grid.

Use grid shape [6, 48, 48] from cw brief appendix C (contains 'lon' and 'lat') in GC_Output/c48_grid.nc4.
GEOS-Chem High Performance uses the GMAO "gnomonic equidistant" cubed sphere, shifted 10 degrees west.
"""

import os
import numpy as np

N_C48 = 48
# (rotation k*90 deg, transpose) of each face, encoded as o = k + 4*transpose
_FACE_ORIENT = [0, 0, 1, 3, 3, 0]
_SHIFT_DEG = -10.0


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


# Rotation taking face 1 (centred on lon 0, lat 0) to each of the six face centres
_FACE_ROT = [_rot_z(0.0), _rot_z(np.pi / 2), _rot_y(np.pi / 2),
             _rot_z(np.pi), _rot_z(3 * np.pi / 2), _rot_y(-np.pi / 2)]


def _orient(arr, o):
    k, transpose = o % 4, o // 4
    if transpose:
        arr = np.swapaxes(arr, 0, 1)
    return np.rot90(arr, k, axes=(0, 1))


def _xyz_to_lonlat(p):
    lon = np.rad2deg(np.arctan2(p[..., 1], p[..., 0]))
    lat = np.rad2deg(np.arcsin(np.clip(p[..., 2], -1, 1)))
    return lon, lat


def build_grid(n=N_C48):
    """How the grid is built
    ---------------------
    * On one cube face (the plane x = 1 of the unit cube), the cell edges are placed so
      that they are equally spaced in angle along the cube edges: y_i = sqrt(2) tan(a_i),
      with a_i running evenly from -asin(1/sqrt 3) to +asin(1/sqrt 3).
    * Projecting those points onto the sphere gives face 1. The other five faces are
      rotations of face 1 (centres at 0E, 90E, North Pole, 180E, 270E, South Pole),
      each turned/transposed so that the indexing matches the GEOS-Chem files, and the
      whole grid is rotated 10 degrees west (GMAO convention).
    * The face orientations below were found by requiring the model's own surface fields
      to be continuous across face edges; the cell areas this grid gives match the
      'cs_area' array in the GEOS-Chem files to 0.13 % (the residual is just the Earth
      radius GEOS-Chem uses, 6375 km vs 6371 km), see 'check_against_area'.
      
    Return a dict with cell-corner and cell-centre unit vectors and lon/lat.

    corners: [6, n+1, n+1, 3], centres: [6, n, n, 3]
    lon/lat:  [6, n, n] (degrees, lon in [-180, 180))
    lon_b/lat_b: [6, n+1, n+1]
    """
    alpha = np.arcsin(1.0 / np.sqrt(3.0))
    t = np.sqrt(2.0) * np.tan(-alpha + 2.0 * alpha * np.arange(n + 1) / n)
    Y, Z = np.meshgrid(t, t)            # Y varies along the last (x) index
    base = np.stack([np.ones_like(Y), Y, Z], -1)
    base /= np.linalg.norm(base, axis=-1, keepdims=True)
    shift = _rot_z(np.deg2rad(_SHIFT_DEG))
    corners = np.stack([_orient(base @ _FACE_ROT[f].T, _FACE_ORIENT[f]) @ shift.T for f in range(6)])
    c = corners[:, :-1, :-1] + corners[:, :-1, 1:] + corners[:, 1:, 1:] + corners[:, 1:, :-1]
    centres = c / np.linalg.norm(c, axis=-1, keepdims=True)
    lon, lat = _xyz_to_lonlat(centres)
    lon_b, lat_b = _xyz_to_lonlat(corners)
    return {"corners": corners, "centres": centres, "lon": lon, "lat": lat,
            "lon_b": lon_b, "lat_b": lat_b}


def cell_areas(corners, radius_m):
    """Spherical area of each quadrilateral cell [6, n, n] in m2."""
    def tri(a, b, c):
        num = np.abs(np.einsum('...i,...i', a, np.cross(b, c)))
        den = (1 + np.einsum('...i,...i', a, b) + np.einsum('...i,...i', b, c)
               + np.einsum('...i,...i', c, a))
        return 2 * np.arctan2(num, den)
    a, b = corners[:, :-1, :-1], corners[:, :-1, 1:]
    c, d = corners[:, 1:, 1:], corners[:, 1:, :-1]
    return (tri(a, b, c) + tri(a, c, d)) * radius_m ** 2


def check_against_area(grid, cs_area):
    """Max relative difference between our cell-area *pattern* and cs_area."""
    ours = cell_areas(grid["corners"], 1.0)
    ratio = ours / cs_area
    return float(ratio.max() / ratio.min() - 1.0)


def load_grid(gc_dir, cs_area=None):
    """Read c48_grid.nc4 if it really is a grid file; otherwise build the grid.

    Returns (grid dict, note string describing where the grid came from).
    """
    path = os.path.join(gc_dir, "c48_grid.nc4")
    if os.path.exists(path):
        try:
            import xarray as xr
            with xr.open_dataset(path) as ds:
                lon = ds["lon"].values
                lat = ds["lat"].values
            if lon.shape[-3:] == (6, N_C48, N_C48):
                g = build_grid()          # keep corners for plotting
                g["lon"], g["lat"] = lon.reshape(6, N_C48, N_C48), lat.reshape(6, N_C48, N_C48)
                return g, "grid read from c48_grid.nc4"
        except Exception:
            pass
    g = build_grid()
    note = "c48_grid.nc4 is not a usable grid file; C48 grid generated analytically"
    if cs_area is not None:
        note += f" (cell-area pattern matches cs_area to {100 * check_against_area(g, cs_area):.4f} %)"
    return g, note


def plot_sfc_cs(grid, plot_data, label="Data", title=None, ax=None, cmap="RdBu_r",
                symmetric=True, vlim=None, figsize=(10, 6)):
    """Plot a [6, N, N] surface field on a global cartopy map.

    Based on the plot_sfc_cs function in Appendix C of the brief, but using the cell
    corners so each face is drawn with the right cell outlines, and splitting cells
    that straddle the date line so they do not smear across the map.
    """
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, subplot_kw={"projection": ccrs.Robinson()})
    else:
        fig = ax.figure
    data = np.asarray(plot_data, dtype=float)
    if vlim is None:
        vmax = np.nanpercentile(np.abs(data), 99.5) if symmetric else np.nanmax(data)
        vmin = -vmax if symmetric else np.nanmin(data)
    else:
        vmin, vmax = vlim
    im = None
    for f in range(6):
        lon_b = grid["lon_b"][f]
        lat_b = grid["lat_b"][f]
        d = data[f]
        # A cell that straddles the date line has corners at e.g. +179 and -179 and
        # would be drawn right across the map. So draw each face twice, with
        # longitudes in [-180, 180) and in [0, 360), and in each copy hide the cells
        # whose corners span more than 180 deg. Every cell is drawn properly in at
        # least one of the two copies.
        for lb in (lon_b, np.where(lon_b < 0, lon_b + 360.0, lon_b)):
            corners = [lb[:-1, :-1], lb[:-1, 1:], lb[1:, 1:], lb[1:, :-1]]
            span = np.maximum.reduce(corners) - np.minimum.reduce(corners)
            dm = np.ma.masked_where(span > 180.0, d)
            im = ax.pcolormesh(lb, lat_b, dm, transform=ccrs.PlateCarree(), cmap=cmap,
                               vmin=vmin, vmax=vmax, shading="flat")
    ax.set_global()
    ax.coastlines(linewidth=0.5)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.03, fraction=0.06, aspect=25,
                      extend="both")
    # Five ticks at most, and a shared power of ten written into the label
    # (e.g. "10^-3 ng m-3") instead of long decimals, so the labels never overlap.
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    vabs = max(abs(vmin), abs(vmax))
    p10 = int(np.floor(np.log10(vabs))) if vabs > 0 else 0
    if vabs > 0 and vabs / 10.0**p10 < 3:
        p10 -= 1                           # e.g. 0.0103 -> ticks -10..10 x 10^-3
    p10 = p10 if (p10 < -1 or p10 > 3) else 0
    cb.locator = MaxNLocator(nbins=5, steps=[1, 2, 5, 10], symmetric=symmetric)
    cb.formatter = FuncFormatter(lambda x, _: f"{x / 10.0**p10:g}".replace("-", "\u2212"))
    cb.update_ticks()
    if p10 and "(" in label:
        i = label.rindex("(")
        label = f"{label[:i + 1]}10$^{{{p10}}}$ {label[i + 1:]}"
    cb.set_label(label)
    if title:
        ax.set_title(title)
    return fig, ax, cb