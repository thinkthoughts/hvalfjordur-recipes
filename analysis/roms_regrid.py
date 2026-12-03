import numpy as np


def _target_axis(coordinate, n):
    """Generate n finite, increasing points over the half-open coordinate range.

    The caller selects the count and supplies coordinates without longitude wrap.
    Reject invalid or unrepresentable ranges rather than returning malformed axes.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("target axis count must be an integer >= 2")
    values = np.asarray(coordinate, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("source coordinates must be nonempty and finite")
    a, b = float(values.min()), float(values.max())
    if not b > a:
        raise ValueError("source coordinate range must be strictly increasing in bounds")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        axis = np.linspace(a, b, num=int(n), endpoint=False)
    if not (
        len(axis) == n
        and np.all(np.isfinite(axis))
        and axis[0] == a
        and np.all(axis[1:] > axis[:-1])
        and axis[-1] < b
    ):
        raise ValueError("target axis spacing is not representable")
    return axis


def roms_regrid(gridfile,romsfile):
    import xesmf as xe
    import xarray as xr
    grid=gridfile
    grid = grid.rename({"lon_rho": "lon", "lat_rho": "lat"})

    ds_out = xr.Dataset(
        {
            "lon": (["lon"], _target_axis(grid.lon, len(grid.eta_rho)), {"units": "degrees_east"}),
            "lat": (["lat"], _target_axis(grid.lat, len(grid.xi_rho)), {"units": "degrees_north"}),
        }
    )

    regridder = xe.Regridder(grid, ds_out, "bilinear")
    regrid_file=regridder(romsfile)
    return regrid_file

def roms_regrid_u(gridfile,romsfile):
    import xesmf as xe
    import xarray as xr
    romsfile=romsfile.interp(xi_u=romsfile.xi_u+0.5)
    romsfile=romsfile.rename({"xi_u": "xi_rho"})
    
    grid=gridfile
    grid=grid.isel(xi_rho=slice(0,len(grid.xi_rho)-1))
    grid = grid.rename({"lon_rho": "lon", "lat_rho": "lat"})

    ds_out = xr.Dataset(
        {
            "lon": (["lon"], _target_axis(grid.lon, len(grid.eta_rho)), {"units": "degrees_east"}),
            "lat": (["lat"], _target_axis(grid.lat, len(grid.xi_rho)), {"units": "degrees_north"}),
        }
    )

    regridder = xe.Regridder(grid, ds_out, "bilinear")
    regrid_file=regridder(romsfile)
    return regrid_file

def roms_regrid_v(gridfile,romsfile):
    import xesmf as xe
    import xarray as xr
    
    romsfile=romsfile.interp(eta_v=romsfile.eta_v+0.5)
    romsfile=romsfile.rename({"eta_v": "eta_rho"})
    
    grid=gridfile
    grid=grid.isel(eta_rho=slice(0,len(grid.eta_rho)-1))
    grid = grid.rename({"lon_rho": "lon", "lat_rho": "lat"})

    ds_out = xr.Dataset(
        {
            "lon": (["lon"], _target_axis(grid.lon, len(grid.eta_rho)), {"units": "degrees_east"}),
            "lat": (["lat"], _target_axis(grid.lat, len(grid.xi_rho)), {"units": "degrees_north"}),
        }
    )

    regridder = xe.Regridder(grid, ds_out, "bilinear")
    regrid_file=regridder(romsfile)
    return regrid_file
