from __future__ import annotations

import datetime
from collections.abc import Hashable, Sequence

import numpy as np
import xarray as xr
from xarray import DataArray


def _longitude_seams(delta, axis):
    # Only wrap a large jump when an adjacent small step goes the opposite
    # way. A monotonic line with a large gap need not have crossed a seam.
    steps = np.moveaxis(delta, axis, -1)
    candidate = (abs(steps) > 180) & (abs(steps) < 360)
    if isinstance(candidate, np.ndarray) and not candidate.any():
        return np.moveaxis(candidate, -1, axis)
    left, right = steps[..., :-1], steps[..., 1:]
    opposite = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    empty = np.zeros_like(steps[..., :1], dtype=bool)
    before = np.concatenate([empty, opposite & (abs(left) < 180)], axis=-1)
    after = np.concatenate([opposite & (abs(right) < 180), empty], axis=-1)
    return np.moveaxis(candidate & (before | after), -1, axis)


def _guess_bounds_1d(da, dim, *, longitude=False):
    """
    Guess bounds values given a 1D coordinate variable.
    Assumes equal spacing on either side of the coordinate label.
    This is an approximation only.
    Output has an added "bounds" dimension at the end.
    """
    if dim not in da.dims:
        (dim,) = da.cf.axes[dim]

    if longitude and da.sizes[dim] > 1:
        values = da.data.astype(np.float64) if da.dtype.kind in "iu" else da.data
        axis = da.get_axis_num(dim)
        values = np.moveaxis(values, axis, -1)
        delta = np.diff(values, axis=-1)
        seam = _longitude_seams(delta, -1)
        # A lazy input never needs to be loaded to find its seam.
        wrapped = not isinstance(seam, np.ndarray) or seam.any()
        if wrapped:
            delta = np.where(seam, delta - np.copysign(360, delta), delta)
        lower = values - 0.5 * np.concatenate([delta[..., :1], delta], axis=-1)
        upper = values + 0.5 * np.concatenate([delta, delta[..., -1:]], axis=-1)
        if wrapped:
            # Reuse the exact same number for both copies of a shared endpoint.
            empty = np.zeros_like(seam[..., :1], dtype=bool)
            at_left = np.concatenate([empty, seam], axis=-1)
            previous = np.concatenate([upper[..., :1], upper[..., :-1]], axis=-1)
            lower = np.where(at_left, previous, lower)
        return xr.DataArray(
            np.stack(
                [np.moveaxis(lower, -1, axis), np.moveaxis(upper, -1, axis)], axis=-1
            ),
            dims=(*da.dims, "bounds"),
            coords=da.coords,
            name=da.name,
        )

    bound_position = 0.5

    diff = da.diff(dim).pad({dim: (1, 1)}, mode="edge")
    lower = da.copy(
        deep=False,
        data=da.data - bound_position * diff.isel({dim: slice(0, -1)}).data,
    )
    upper = da.copy(
        deep=False,
        data=da.data + bound_position * diff.isel({dim: slice(1, None)}).data,
    )
    return (
        xr.concat([lower, upper], dim="bounds")
        .transpose(..., "bounds")
        .drop_attrs(deep=False)
    )


def _fix_longitude_vertices(grid, vertices):
    """Interpolate wrapped, locally unambiguous vertices on one longitude branch."""
    if np.ptp(grid) <= 180:
        return
    dy = _longitude_seams(np.diff(grid, axis=0), 0)
    dx = _longitude_seams(np.diff(grid, axis=1), 1)
    wrapped = dy[:, :-1] | dy[:, 1:] | dx[:-1, :] | dx[1:, :]
    if not wrapped.any():
        return

    # At the edges, extrapolate from the nearest two rows or columns, just as
    # for ordinary coordinates. Each vertex uses a single 2x2 stencil.
    y, x = np.nonzero(np.pad(wrapped, 1, mode="edge"))
    ny, nx = grid.shape
    i, j = np.clip(y - 1, 0, ny - 2), np.clip(x - 1, 0, nx - 2)
    points = np.stack([grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]])
    points -= 360 * np.rint((points - points[0]) / 360)
    # Do not impose a longitude on a stencil surrounding a pole, or fill an
    # incomplete stencil: in either case keep the original approximation.
    use = np.ptp(points, axis=0) < 180
    y, x = y[use], x[use]
    fy, fx = y - i[use] - 0.5, x - j[use] - 0.5
    a, b, c, d = points[:, use]
    vertices[y, x] = (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)


def _guess_bounds_2d(da, dims, *, longitude=False):
    """
    Guess bounds values given a 2D coordinate variable.
    Assumes equal spacing on either side of the coordinate label.
    This is a coarse approximation, especially for curvilinear grids.
    Output has an added "bounds" dimension at the end.
    """
    if longitude:
        if da.dtype.kind in "iu":
            da = da.astype(np.float64)
        if da.chunks is not None:
            da = da.compute()
    daX = _guess_bounds_1d(da, dims[0]).rename(bounds="Xbnds")
    daXY = _guess_bounds_1d(daX, dims[1]).rename(bounds="Ybnds")
    # At this point, we might have different corners for adjacent cells, we average them together to have a nice grid
    # To make this vectorized and keep the edges, we'll pad with NaNs and ignore them in the averages
    daXYp = (
        daXY.pad({d: (1, 1) for d in dims}, mode="constant", constant_values=np.nan)
        .transpose(*dims, "Xbnds", "Ybnds")
        .values
    )  # Tranpose for an easier notation
    # Estimate each shared vertex once from the adjacent cells, in the same
    # clockwise order for every cell which touches it.
    vertices = np.nanmean(
        np.stack(
            [
                daXYp[:-1, :-1, 1, 1],
                daXYp[:-1, 1:, 1, 0],
                daXYp[1:, 1:, 0, 0],
                daXYp[1:, :-1, 0, 1],
            ]
        ),
        axis=0,
    )
    if longitude:
        _fix_longitude_vertices(da.transpose(*dims).values, vertices)
    daXYm = np.stack(
        [vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, 1:], vertices[1:, :-1]],
        axis=-1,
    )
    return xr.DataArray(daXYm, dims=(*dims, "bounds"), coords=da.coords)


def bounds_to_vertices(
    bounds: DataArray,
    bounds_dim: Hashable,
    core_dims=None,
    order: str | None = "counterclockwise",
) -> DataArray:
    """
    Convert a CF-compliant bounds variable to vertices.

    There are 2 covered cases:
     - 1D coordinates, with bounds of shape (N, 2),
       converted to vertices of shape (N+1,)
     - 2D coordinates, with bounds of shape (N, M, 4).
       converted to vertices of shape (N+1, M+1).

    Parameters
    ----------
    bounds : DataArray
        The bounds to convert.
    bounds_dim : str
        The name of the bounds dimension of `bounds` (the one of length 2 or 4).
    core_dims : list, optional
        List of core dimensions for apply_ufunc. This must not include bounds_dims.
        The shape of ``(*core_dims, bounds_dim)`` must be (N, 2) or (N, M, 4).
    order : {'counterclockwise', 'clockwise', None}
        Valid for 2D coordinates only (i.e. bounds of shape (..., N, M, 4), ignored otherwise.
        Order the bounds are given in, assuming that ax0-ax1-upward is a right handed
        coordinate system, where ax0 and ax1 are the two first dimensions of `bounds`.
        If None, the counterclockwise version is computed and then verified. If the
        check fails the clockwise version is returned. See Notes for more details.

    Returns
    -------
    DataArray
        Either of shape (N+1,) or (N+1, M+1). New vertex dimensions are named
        from the initial dimension and suffix "_vertices".

    See Also
    --------
    vertices_to_bounds : The inverse operation.

    Examples
    --------
    >>> import xarray as xr
    >>> bounds = xr.DataArray(
    ...     [[0.0, 1], [1, 2], [2, 3]],
    ...     dims=("x", "bounds"),
    ...     coords={"x": [0.5, 1.5, 2.5]},
    ... )
    >>> bounds_to_vertices(bounds, "bounds")
    <xarray.DataArray (x_vertices: 4)> Size: 32B
    array([0., 1., 2., 3.])
    Dimensions without coordinates: x_vertices

    Notes
    -----
    Getting the correct axes "order" is tricky. There are no real standards for
    dimension names or even axes order, even though the CF conventions mentions the
    ax0-ax1-upward (counterclockwise bounds) as being the default. Moreover, xarray can
    tranpose data without raising any warning or error, which make attributes
    unreliable.

    References
    ----------
    Please refer to the CF conventions document : http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#cell-boundaries.
    """

    if core_dims is None:
        core_dims = [dim for dim in bounds.dims if dim != bounds_dim]

    output_sizes = {f"{dim}_vertices": bounds.sizes[dim] + 1 for dim in core_dims}
    output_core_dims = list(output_sizes.keys())

    n_core_dims = len(core_dims)
    nbounds = bounds[bounds_dim].size

    if not (n_core_dims == 2 and nbounds == 4) and not (
        n_core_dims == 1 and nbounds == 2
    ):
        raise ValueError(
            f"Bounds format not understood. Got {bounds.dims} with shape {bounds.shape}."
        )

    core_dim_coords = {
        dim: bounds.coords[dim].values for dim in core_dims if dim in bounds.coords
    }
    core_dim_orders = _get_core_dim_orders(core_dim_coords)

    return xr.apply_ufunc(
        _bounds_helper,
        bounds,
        input_core_dims=[core_dims + [bounds_dim]],
        dask="parallelized",
        kwargs={
            "n_core_dims": n_core_dims,
            "nbounds": nbounds,
            "order": order,
            "core_dim_orders": core_dim_orders,
        },
        output_core_dims=[output_core_dims],
        dask_gufunc_kwargs=dict(output_sizes=output_sizes),
        output_dtypes=[bounds.dtype],
    )


def _get_core_dim_orders(core_dim_coords: dict[str, np.ndarray]) -> dict[str, str]:
    """
    Determine the order (ascending, descending, or mixed) of each core dimension
    based on its coordinates.

    Repeated (equal) coordinates are ignored when determining the order. If all
    coordinates are equal, the order is treated as "ascending".

    Parameters
    ----------
    core_dim_coords : dict of str to np.ndarray
        A dictionary mapping dimension names to their coordinate arrays.

    Returns
    -------
    core_dim_orders : dict of str to str
        A dictionary mapping each dimension name to a string indicating the order:
        - "ascending": strictly increasing (ignoring repeated values)
        - "descending": strictly decreasing (ignoring repeated values)
        - "mixed": neither strictly increasing nor decreasing (ignoring repeated values)
    """
    core_dim_orders = {}

    for dim, coords in core_dim_coords.items():
        if coords.size <= 1:
            # A single value, same as all values are equal, treat as ascending
            core_dim_orders[dim] = "ascending"
            continue

        diffs = np.diff(coords)

        # Handle datetime64 and timedelta64 safely for both numpy 1.26.4 and numpy 2
        if np.issubdtype(coords.dtype, np.datetime64) or np.issubdtype(
            coords.dtype, np.timedelta64
        ):
            # Cast to float64 for safe comparison
            diffs_float = diffs.astype("float64")
            nonzero_diffs = diffs_float[diffs_float != 0]
        elif isinstance(diffs[0], datetime.timedelta):
            # For datetime timedelta, we use the total_seconds method
            diffs_float = np.array([x.total_seconds() for x in diffs])
            nonzero_diffs = diffs_float[diffs_float != 0]
        else:
            zero = 0
            nonzero_diffs = diffs[diffs != zero]

        if nonzero_diffs.size == 0:
            # All values are equal, treat as ascending
            core_dim_orders[dim] = "ascending"
        elif np.all(nonzero_diffs > 0):
            core_dim_orders[dim] = "ascending"
        elif np.all(nonzero_diffs < 0):
            core_dim_orders[dim] = "descending"
        else:
            core_dim_orders[dim] = "mixed"

    return core_dim_orders


def _bounds_helper(values, n_core_dims, nbounds, order, core_dim_orders):
    if n_core_dims == 2 and nbounds == 4:
        # Vertices case (2D lat/lon)
        if order in ["counterclockwise", None]:
            # Names assume we are drawing axis 1 upward et axis 2 rightward.
            bot_left = values[..., :, :, 0]
            bot_right = values[..., :, -1:, 1]
            top_right = values[..., -1:, -1:, 2]
            top_left = values[..., -1:, :, 3]
            vertex_vals = np.block([[bot_left, bot_right], [top_left, top_right]])
        if order is None:  # We verify if the ccw version works.
            calc_bnds = vertices_to_bounds(vertex_vals).values
            order = (
                "counterclockwise" if np.allclose(calc_bnds, values) else "clockwise"
            )
        if order == "clockwise":
            bot_left = values[..., :, :, 0]
            top_left = values[..., -1:, :, 1]
            top_right = values[..., -1:, -1:, 2]
            bot_right = values[..., :, -1:, 3]
            # Our assumption was wrong, axis 1 is rightward and axis 2 is upward
            vertex_vals = np.block([[bot_left, bot_right], [top_left, top_right]])
    elif n_core_dims == 1 and nbounds == 2:
        # Middle points case (1D lat/lon)
        vertex_vals = _get_ordered_vertices(values, core_dim_orders)

    return vertex_vals


def _get_ordered_vertices(
    bounds: np.ndarray, core_dim_orders: dict[str, str]
) -> np.ndarray:
    """
    Convert a bounds array of shape (..., N, 2) or (N, 2) into a 1D array of vertices.

    This function reconstructs the vertices from a bounds array, handling both
    monotonic and non-monotonic cases.

    Monotonic bounds (all values strictly increase or decrease when flattened):
        - Concatenate the left endpoints (bounds[..., :, 0]) with the last right
          endpoint (bounds[..., -1, 1]) to form the vertices.

    Non-monotonic bounds:
        - Determine the order of the core dimension(s) ('ascending' or 'descending').
        - For ascending order:
            - Use the minimum of each interval as the vertex.
            - Use the maximum of the last interval as the final vertex.
        - For descending order:
            - Use the maximum of each interval as the vertex.
            - Use the minimum of the last interval as the final vertex.
        - Vertices are then sorted to match the coordinate direction.

    Features:
        - Handles both ascending and descending bounds.
        - Preserves repeated coordinates if present.
        - Output shape is (..., N+1) or (N+1,).

    Parameters
    ----------
    bounds : np.ndarray
        Array of bounds, typically with shape (N, 2) or (..., N, 2).
    core_dim_orders : dict[str, str]
        Dictionary mapping core dimension names to their order ('ascending' or
        'descending'). Used for sorting the vertices.

    Returns
    -------
    np.ndarray
        Array of vertices with shape (..., N+1) or (N+1,).
    """
    order = _get_order_of_core_dims(core_dim_orders)

    if _is_bounds_monotonic(bounds):
        vertices = np.concatenate((bounds[..., :, 0], bounds[..., -1:, 1]), axis=-1)
    else:
        if order == "ascending":
            endpoints = np.minimum(bounds[..., :, 0], bounds[..., :, 1])
            last_endpoint = np.maximum(bounds[..., -1, 0], bounds[..., -1, 1])
        elif order == "descending":
            endpoints = np.maximum(bounds[..., :, 0], bounds[..., :, 1])
            last_endpoint = np.minimum(bounds[..., -1, 0], bounds[..., -1, 1])
        else:
            raise NotImplementedError(
                f"Cannot determine vertices for non-monotonic bounds with {order} core "
                "dimension orders. Try normalizing the coordinates to a monotonic "
                "convention and try again."
            )

        vertices = np.concatenate(
            [endpoints, np.expand_dims(last_endpoint, axis=-1)], axis=-1
        )

    vertices = _sort_vertices(vertices, order)

    return vertices


def _is_bounds_monotonic(bounds: np.ndarray) -> bool:
    """Check if the bounds are monotonic.

    Arrays are monotonic if all values are increasing or decreasing. This
    functions ignores  an intervals where consecutive values are equal, which
    represent repeated coordinates.

    Parameters
    ----------
    arr : np.ndarray
        Numpy array to check, typically with shape (..., N, 2).

    Returns
    -------
    bool
        True if the flattened array is increasing or decreasing, False otherwise.
    """
    # NOTE: Python 3.10 uses numpy 1.26.4. If the input is a datetime64 array,
    # numpy 1.26.4 may raise: numpy.core._exceptions._UFuncInputCastingError:
    # Cannot cast ufunc 'greater' input 0 from dtype('<m8[ns]') to dtype('<m8')
    # with casting rule 'same_kind' To avoid this, always cast to float64 before
    # np.diff.

    diffs = np.diff(bounds.flatten())

    if isinstance(diffs[0], datetime.timedelta):
        # For datetime timedelta, we use the total_seconds method
        diffs_float = np.array([x.total_seconds() for x in diffs])

    else:
        diffs_float = diffs.astype("float64")

    nonzero_diffs = diffs_float[diffs_float != 0]

    # All values are equal, treat as monotonic
    if nonzero_diffs.size == 0:
        return True

    return bool(np.all(nonzero_diffs > 0) or np.all(nonzero_diffs < 0))


def _get_order_of_core_dims(core_dim_orders: dict[str, str]) -> str:
    """
    Determines the common order of core dimensions from a dictionary of
    dimension orders.

    Parameters
    ----------
    core_dim_orders : dict of str
        A dictionary mapping dimension names to their respective order strings.

    Returns
    -------
    order : str
        The common order string shared by all core dimensions.

    Raises
    ------
    ValueError
        If the core dimension orders are not all aligned (i.e., not all values
        are the same).
    """
    orders = set(core_dim_orders.values())

    if len(orders) != 1:
        raise ValueError(
            f"All core dimension orders must be aligned. Got orders: {core_dim_orders}"
        )

    order = next(iter(orders))

    return order


def _sort_vertices(vertices: np.ndarray, order: str) -> np.ndarray:
    """
    Sorts the vertices array along the last axis in ascending or descending order.

    Parameters
    ----------
    vertices : np.ndarray
        An array of vertices to be sorted. Sorting is performed along the last
        axis.
    order : str
        The order in which to sort the vertices. Must be either "ascending" or
        any other value for descending order.

    Returns
    -------
    np.ndarray
        The sorted array of vertices, with the same shape as the input.

    Examples
    --------
    >>> import numpy as np
    >>> vertices = np.array([[3, 1, 2], [6, 5, 4]])
    >>> _sort_vertices(vertices, "ascending")
    array([[1, 2, 3],
           [4, 5, 6]])
    >>> _sort_vertices(vertices, "descending")
    array([[3, 2, 1],
           [6, 5, 4]])
    """
    if order == "ascending":
        new_vertices = np.sort(vertices, axis=-1)
    else:
        new_vertices = np.sort(vertices, axis=-1)[..., ::-1]

    return new_vertices


def vertices_to_bounds(
    vertices: DataArray, out_dims: Sequence[str] = ("bounds", "x", "y")
) -> DataArray:
    """
    Convert vertices to CF-compliant bounds.

    There are 2 covered cases:
     - 1D coordinates, with vertices of shape (N+1,),
       converted to bounds of shape (N, 2)
     - 2D coordinates, with vertices of shape (N+1, M+1).
       converted to bounds of shape (N, M, 4).

    Parameters
    ----------
    vertices : DataArray
        The vertices to convert. Must be of shape (N + 1) or (N + 1, M + 1).
    out_dims : Sequence[str],
        The name of the dimension in the output. The first is the 'bounds'
        dimension and the following are the coordinate dimensions.

    Returns
    -------
    DataArray
        The CF-compliant bounds, either of shape (2, N) or (4, N, M).

    See Also
    --------
    bounds_to_vertices : The inverse operation.

    Examples
    --------
    >>> import xarray as xr
    >>> vertices = xr.DataArray([0, 1, 2, 3], dims="x")
    >>> vertices_to_bounds(vertices)
    <xarray.DataArray (x: 3, bounds: 2)> Size: 48B
    array([[0, 1],
           [1, 2],
           [2, 3]])
    Dimensions without coordinates: x, bounds

    References
    ----------
    Please refer to the CF conventions document : http://cfconventions.org/Data/cf-conventions/cf-conventions-1.8/cf-conventions.html#cell-boundaries.
    """
    if vertices.ndim == 1:
        bnd_vals = np.stack((vertices[:-1], vertices[1:]), axis=0)
    elif vertices.ndim == 2:
        bnd_vals = np.stack(
            (
                vertices[:-1, :-1],
                vertices[:-1, 1:],
                vertices[1:, 1:],
                vertices[1:, :-1],
            ),
            axis=0,
        )
    else:
        raise ValueError(
            f"vertices format not understood. Got {vertices.dims} with shape {vertices.shape}."
        )
    return xr.DataArray(bnd_vals, dims=out_dims[: vertices.ndim + 1]).transpose(
        ..., out_dims[0]
    )
