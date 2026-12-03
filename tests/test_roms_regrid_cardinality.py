"""Fixed-cardinality target-axis contract; no ESMF installation needed."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from roms_regrid import _target_axis, roms_regrid, roms_regrid_u, roms_regrid_v


A, B, N = -21.756094684904106, -21.608574709821195, 492


def assert_axis(axis, a, b, n):
    assert axis.shape == (n,)
    assert np.isfinite(axis).all()
    assert axis[0] == a
    assert np.all(axis[1:] > axis[:-1])
    assert np.all(axis < b)
    np.testing.assert_array_equal(axis, np.linspace(a, b, n, endpoint=False))


def test_cardinality_witness():
    assert len(np.arange(A, B, (B - A) / N)) == N + 1
    assert_axis(_target_axis([A, B], N), A, B, N)


@pytest.mark.parametrize("n", [0, 1, -1, 2.0, True, np.bool_(True), "2", None])
def test_invalid_count(n):
    with pytest.raises(ValueError, match="count"):
        _target_axis([1., 2.], n)


@pytest.mark.parametrize("n", [2, np.int64(3), 514])
def test_valid_count(n):
    assert_axis(_target_axis([2., 1., 1.5], n), 1., 2., n)


@pytest.mark.parametrize("values", [[], [1., np.nan, 2.], [np.nan, np.nan],
                                   [1., np.inf], [-np.inf, 1.]])
def test_nonfinite_or_empty_source(values):
    with pytest.raises(ValueError, match="nonempty and finite"):
        _target_axis(values, 4)


def test_degenerate_bounds():
    with pytest.raises(ValueError, match="bounds"):
        _target_axis([2., 2.], 4)


@pytest.mark.parametrize("a,b,n", [
    (1., np.nextafter(1., np.inf), 4),
    (338., 338. + 3 * np.spacing(338.), 4),
    (-np.finfo(float).max, np.finfo(float).max, 4),
])
def test_unrepresentable_range(a, b, n):
    with pytest.raises(ValueError, match="representable"):
        _target_axis([a, b], n)


@pytest.mark.parametrize("malformed", [
    [1., 1.25, 1.5],              # wrong count
    [1., 1.25, 1.5, np.nan],      # nonfinite
    [1.125, 1.25, 1.5, 1.75],    # wrong start
    [1., 1.25, 1.25, 1.75],       # repeated point
    [1., 1.5, 1.25, 1.75],       # nonmonotone
    [1., 1.25, 1.5, 2.],         # inclusive end
])
def test_postconditions(monkeypatch, malformed):
    monkeypatch.setattr(np, "linspace", lambda *a, **k: np.array(malformed))
    with pytest.raises(ValueError, match="representable"):
        _target_axis([1., 2.], 4)


@pytest.mark.parametrize("fn,ny,nx,dims", [
    (roms_regrid, N, 7, ("eta_rho", "xi_rho")),
    (roms_regrid_u, N, 7, ("eta_rho", "xi_u")),
    (roms_regrid_v, N + 1, 7, ("eta_v", "xi_rho")),
])
@pytest.mark.parametrize("bad_coordinate", [None, "lon_rho", "lat_rho"])
def test_regridder_boundary(monkeypatch, fn, ny, nx, dims, bad_coordinate):
    # Longitude varies along xi. Keep the witness bounds after U slicing.
    lon = np.broadcast_to(np.r_[np.linspace(A, B, nx - 1), B], (ny, nx)).copy()
    lat = np.broadcast_to(np.linspace(64., 65., ny)[:, None], (ny, nx)).copy()
    if bad_coordinate == "lon_rho":
        lon[1, 1] = np.nan
    elif bad_coordinate == "lat_rho":
        lat[1, 1] = np.nan
    grid = xr.Dataset(
        {"lon_rho": (("eta_rho", "xi_rho"), lon),
         "lat_rho": (("eta_rho", "xi_rho"), lat)},
        coords={"eta_rho": np.arange(ny), "xi_rho": np.arange(nx)},
    )
    sy = ny - (fn is roms_regrid_v)
    sx = nx - (fn is roms_regrid_u)
    data = xr.DataArray(np.ones((sy, sx)), dims=dims,
                        coords={d: np.arange(k, dtype=float) for d, k in zip(dims, (sy, sx))})
    calls = []
    def regridder(source, target, method):
        calls.append((source, target, method))
        return lambda field: field
    monkeypatch.setitem(sys.modules, "xesmf", SimpleNamespace(Regridder=regridder))
    if bad_coordinate:
        with pytest.raises(ValueError, match="nonempty and finite"):
            fn(grid, data)
        assert not calls
        return
    fn(grid, data)
    assert len(calls) == 1
    source, target, method = calls[0]
    assert method == "bilinear"
    assert dict(source.sizes) == {"eta_rho": sy, "xi_rho": sx}
    assert_axis(target.lon.values, A, B, sy)
    assert_axis(target.lat.values, 64., float(lat[sy - 1, 0]), sx)
    assert target.lon.attrs["units"] == "degrees_east"
    assert target.lat.attrs["units"] == "degrees_north"
