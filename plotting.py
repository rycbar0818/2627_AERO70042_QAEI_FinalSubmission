"""
plotting.py - the three maps the brief asks for (made with cartopy).

Fuelburn.png  total annual fuel burned in each 1x1 degree cell, kg km-2 (global map)
Ozone.png     change in surface ozone mixing ratio, pptv (global map)
PM.png        change in surface PM2.5 concentration, ng m-3 (global map)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import config as C
from emissions import cell_area_km2
from cubed_sphere import plot_sfc_cs

MAP_FONT = {"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
            "xtick.labelsize": 14, "ytick.labelsize": 14}
MAP_FIGSIZE = (4.0, 2.9)


def plot_fuelburn(fuel3d, lon_e, lat_e, path, title):
    """Column-total fuel per 1x1 degree cell divided by the cell area (kg km-2)."""
    column = fuel3d.sum(axis=0)                                  # [lat, lon], kg/yr
    area = cell_area_km2(lat_e, C.GRID_DLON)[:, None]            # km2
    dens = np.ma.masked_less_equal(column / area, 0.0)

    plt.rcParams.update(MAP_FONT)
    fig = plt.figure(figsize=(6.5, 4.4))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
    ax.coastlines(linewidth=0.5)
    im = ax.pcolormesh(lon_e, lat_e, dens, transform=ccrs.PlateCarree(), cmap="inferno_r",
                       norm=mcolors.LogNorm(vmin=dens.min(), vmax=dens.max()), shading="flat")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, fraction=0.05)
    from matplotlib.ticker import NullFormatter
    from matplotlib.ticker import FixedLocator, FuncFormatter
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if dens.min() <= t <= dens.max()]
    cb.ax.xaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.set_label("Annual fuel burn (kg km$^{-2}$ yr$^{-1}$), 1°×1° cells")
    ax.set_title(title)
    # Inset zoom on the North Atlantic so the route is readable
    fig.canvas.draw()                      # fixes the map's position, so the inset can sit inside it
    pos = ax.get_position()                # inset over the South Pacific, bottom left of the map
    axz = fig.add_axes([pos.x0 + 0.015 * pos.width, pos.y0 + 0.16 * pos.height,
                        0.34 * pos.width, 0.22 * pos.height], projection=ccrs.PlateCarree())
    axz.set_extent([-80, 5, 35, 62], crs=ccrs.PlateCarree())
    axz.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
    axz.coastlines(linewidth=0.4)
    axz.pcolormesh(lon_e, lat_e, dens, transform=ccrs.PlateCarree(), cmap="inferno_r",
                   norm=mcolors.LogNorm(vmin=dens.min(), vmax=dens.max()), shading="flat")
    axz.text(0.02, 1.03, "North Atlantic", transform=axz.transAxes, fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ozone(grid, d_o3_pptv, path, title):
    plt.rcParams.update(MAP_FONT)
    fig, ax, cb = plot_sfc_cs(grid, d_o3_pptv, figsize=MAP_FIGSIZE, label="Surface O$_3$ change (pptv)", title=None)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pm(grid, d_pm_ngm3, path, title):
    plt.rcParams.update(MAP_FONT)
    fig, ax, cb = plot_sfc_cs(grid, d_pm_ngm3, figsize=MAP_FIGSIZE, label="Surface PM$_{2.5}$ change (ng m$^{-3}$)", title=None)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)