from __future__ import annotations

from typing import Literal, Optional
from pathlib import Path

import numpy as np

from pyproj import Transformer
from pyproj.enums import TransformDirection

from transformo._typing import CoordinateMatrix
from transformo.core import Operator
from transformo.datatypes import Parameter
from transformo.datasources.geotiff import (
    get_geotiff_points,
    read_geotiff_metadata,
    write_geotiff,
)


def _pairwise_euclidean_distances(
        X_geogr: tuple[np.ndarray],
        Y_geogr: tuple[np.ndarray] = None,
    ) -> np.ndarray:
    """
    Compute euclidean distances between points given in geographic coordinates

    `X` and `Y` are assumed to be tuples containing two or three equal length 1D-arrays,
    each representing longitude, latitude and possibly ellipsoidal height coordinate
    components. If height is not given, 0 is assumed.

    `X` and `Y` can have different number of points and if `Y` is not given, the distances
    between all points in `X` are then computed.
    """
    if Y_geogr is None:
        Y_geogr = X_geogr

    X_geocentr = _transform_geogr_2_geocentr(*X_geogr)
    Y_geocentr = _transform_geogr_2_geocentr(*Y_geogr)

    X_geocentr = np.vstack([*X_geocentr]).T
    Y_geocentr = np.vstack([*Y_geocentr]).T

    coordinate_diffs = X_geocentr[:, None, :] - Y_geocentr[None, :, :]
    distances = np.sqrt((coordinate_diffs**2).sum(-1))
    return distances

def _transform_geogr_2_geocentr(lon: np.ndarray, lat: np.ndarray, ellpsh: np.ndarray=None):
    """
    Transform lists of coordinates from geographic to geocentric

    Ellipsoidal height of 0 is assumed if not given.
    """
    if ellpsh is None:
        ellpsh = np.zeros(lon.shape)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:4936", always_xy=True)
    x, y, z = transformer.transform(lon, lat, ellpsh)

    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)


class KrigingOperator(Operator):
    """
    A kriging operator with prior covariance function

    Determines kriging weights based on the difference in Z-components between
    target and source coordinates.

    Instead of an empirical estimate of the semivariogram parameters, we assume
    a known form of the covariance function C(s), also depending on the distance s
    between points:

        C(s) = C0 * (1 + s/alpha) * exp(-s/alpha)

    where alpha is the correlation length and C0 is the variance of the data at long
    distances. In semivariogram terms, alpha loosely corresponds to the range-parameter
    while C0 corresponds to the sill.
    C0 is estimated as the total variance of the Z-differences, and alpha is used as a
    tuning parameter to the operator.

    The prediction points are taken as the grid cell centers of a geotiff-image provided
    to the operator. The predictions are then saved in the same format.

    The resulting geotiff grid then can be used as a transformation surface between
    source- and target coordinates, e.g. by employing PROJ's vgridshift operator, which
    performs bilinear interpolation.

    It is important that the grid cell sizes are  much smaller than the average distance
    between source/target points, or equivalently, the number of pixels should be much
    higher than the number of source-points.

    If not, we would effectively be downsampling the data, and thus lose spatial
    resolution.
    """
    type: Literal["kriging_operator"] = "kriging_operator"

    # Tuning parameters
    x_half: Optional[float] = None
    stddev_minimum: Optional[float] = None

    geotiff: Optional[str] = None

    # Names of output residual surface
    residual_surface: Optional[str] = None

    # These params are only declared so we can use them internally. They are not meant to be set
    # by the user
    c0: Optional[float] = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.residual_surface = Path(self.residual_surface)
        self.geotiff = Path(self.geotiff)

    def _parameter_list(self) -> list[Parameter]:
        params: list[Parameter] = []
        params.append(Parameter("Residual variance", self.c0))
        return params

    def _proj_name(self) -> str:
        return "vgridshift"

    @property
    def proj_string(self):
        return f"+proj=vgridshift +grids=./{self.residual_surface} +multiplier=1"


    def forward(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Forward method of the kriging operator.
        """
        transformer = Transformer.from_pipeline(self.proj_string)
        transformed = np.asarray(transformer.transform(*coordinates.T, direction=TransformDirection.FORWARD)).T

        return transformed


    def inverse(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Inverse method of the kriging operator.
        """
        transformer = Transformer.from_pipeline(self.proj_string)
        transformed = np.asarray(transformer.transform(*coordinates.T, direction=TransformDirection.INVERSE)).T

        return transformed


    def covariance_function(self, distances: np.ndarray, c0: float, x_half: float) -> np.ndarray:
        """
        Compute covariance between points, given their pairwise-distances

        A "2nd order Markov" function of the form:

            c(s) = c0 * (1 + s/alpha) * exp(-s/alpha)

        is used, where `c0` is the assumed prior variance (i.e. the sill estimated from variogram analysis),
        and alpha is the range-parameter, i.e. the characteristic spatial scale of features.

        We have approximately that alpha = 0.595*x_half, where x_half is the "halving distance" of the covariance
        function. This can be seen by solving 1/2 c(0) = 1/2 c0 = c(x_half).
        """
        # distances are assumed to be in meters, so we multiply by 1000 to let users give x_half in kilometers
        alpha = 0.595*x_half*1000

        # ensure alpha > 0
        alpha = float(max(alpha, 1e-12))

        return c0 * (1.0 + distances / alpha) * np.exp(-distances / alpha)


    def estimate_sill(self, data: np.ndarray):
        """
        Estimate sill (variance) of the data

        If sill is lower than some prior known variance (possibly due to low number of data points), then
        sill is set to the minimum variance.
        """
        c0_min = self.stddev_minimum**2

        c0 = float(np.var(data, ddof=1))
        return max(c0, c0_min)


    def invert_kriging_matrix(
        self,
        distances: np.ndarray,
        obs_var: np.ndarray,
    ):
        """
        Construct and invert the ordinary kriging matrix

        `distances` is assumed to be the square matrix holding all the distances between
        kriging points. Thus the diagonal is all 0's.
        """
        n = len(distances)
        c0_min = self.stddev_minimum**2

        # set observation variances to the minimum value, if they are too small
        obs_var = np.maximum(obs_var, c0_min)

        # compute covariance matrix
        cov_process_dd = self.covariance_function(distances, self.c0, self.x_half)

        # Add observation variances to the diagonal
        # If we used a nugget, this would be the place to add it to the diagonal
        nugget = 0
        cov_dd = cov_process_dd + np.eye(n) * (obs_var + nugget)

        # Build OK-system
        K = np.zeros((n + 1, n + 1))
        K[:n, :n] = cov_dd
        K[:n, n] = 1.0
        K[n, :n] = 1.0
        K[n, n] = 0.0

        inv_cov_xx = np.linalg.inv(K)

        return inv_cov_xx


    def compute_predictions(
        self,
        residuals: np.ndarray,
        inv_cov_xx: np.ndarray,
        cov_xy: np.ndarray,
    ):
        """
        Compute the predicted residual surface
        """
        n, m = cov_xy.shape

        # Construct the "right hand side" of the equation -- a matrix corresponding
        # to Cov_xy and 1's in the last row
        # [C(1,1), C(1,2), ..., C(1,M)]
        # [C(2,1), C(2,2), ..., C(2,M)]
        # [   ...,    ..., ...,    ...]
        # [C(N,1), C(N,2), ..., C(N,M)]
        # [   1  ,    1  , ...,   1   ]

        RHS = np.vstack([cov_xy, np.ones((1, m))])

        sol = inv_cov_xx@RHS

        weights = sol[:n, :]
        mu = sol[-1, :]

        # Compute predictions and their estimated variances
        predictions_flat = residuals @ weights

        # Kriging-variance (process-variance): c0 - c^T w + mu
        cTw = np.einsum("im,im->m", cov_xy, weights)
        sigma2 = self.c0 - cTw + mu
        sigma2 = np.maximum(sigma2, 0.0)

        return predictions_flat, sigma2


    def estimate(
        self,
        source_coordinates: CoordinateMatrix,
        target_coordinates: CoordinateMatrix,
        source_weights: CoordinateMatrix,
        target_weights: CoordinateMatrix,
    ) -> None:
        """
        Estimate the residual surface using ordinary kriging

        We use kriging to estimate all the grid points in an interpolation grid,
        representing the residual surface. The interpolation grid can then be used by PROJ
        as the transformation between source and target.
        """
        lon, lat = target_coordinates[:, 0], target_coordinates[:, 1]

        # Read geotiff to get flattened lists of all the grid points
        # these are used as prediction points for the kriging
        p_lon, p_lat, _ = get_geotiff_points(self.geotiff)

        residuals = target_coordinates[:, 2] - source_coordinates[:, 2]

        # Estimate noise floor (sill) aka variance of the residuals
        self.c0 = self.estimate_sill(residuals)

        # get observation variances as the inverse weights
        obs_var = 1/target_weights[:, 2]

        # Compute and invert covariance matrix (Cxx), to get inv(Cxx)
        XX_distances = _pairwise_euclidean_distances(X_geogr=(lon, lat))
        inv_cov_xx = self.invert_kriging_matrix(
            XX_distances,
            obs_var=obs_var,
        )

        # Compute covariance matrix between all input points X (gnsslev) and the
        # prediction points Y
        XY_distances = _pairwise_euclidean_distances(X_geogr=(lon, lat), Y_geogr=(p_lon, p_lat))
        cov_xy = self.covariance_function(XY_distances, self.c0, self.x_half)

        residuals_predictions, sigma2 = self.compute_predictions(residuals, inv_cov_xx, cov_xy)

        # Write output rasters, using metadata from geotiff
        metadata = read_geotiff_metadata(self.geotiff)

        error_grid_filename = self.residual_surface.with_stem(self.residual_surface.stem+"_errors")

        write_geotiff(self.residual_surface, data_flat=residuals_predictions, metadata=metadata)

        # output error estimates as standard deviations, in mm!
        write_geotiff(error_grid_filename, data_flat=np.sqrt(sigma2)*1000, metadata=metadata)

