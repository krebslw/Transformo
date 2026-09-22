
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


class GeoidfitOperator(Operator):
    """
    A geoid fitting operator that does everything


    Actually now, it has become a very generic kriging estimator! Yay.
    We could probably generalise it even more, to make it easier to exchange for example
    the covariance function or other parts!
    """
    type: Literal["geoidfit"] = "geoidfit"

    # Tuning parameters
    x_half: Optional[float] = None
    stddev_minimum: Optional[float] = None

    # Name of input gravimetric geoid grid. Source-coordinates to the operator is already assumed to
    # be sampled in the gravimetric geoid grid.
    # So here we actually just use the tif-file to read its metadata such as grid-extent for evaluating the
    # kriging-function, and other metadata is just copied to the resulting output corrector surface tif-file.
    gravimetric_geoid: Optional[str] = None

    # Name of output corrector surface grid
    corrector_surface: Optional[str] = None

    # These params are only declared so we can use them internally. They are not meant to be set
    # by the user
    trend: Optional[float] = None
    c0: Optional[float] = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.corrector_surface = Path(self.corrector_surface)
        self.gravimetric_geoid = Path(self.gravimetric_geoid)

    def _parameter_list(self) -> list[Parameter]:
        params: list[Parameter] = []
        params.append(Parameter("Trend", self.trend))
        return params

    def _proj_name(self) -> str:
        return "vgridshift"


    def forward(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Forward method of the geoid fitter.

        Simply adds the corrector surface to the source-coordinates using proj's vgridshift
        """
        proj_string = f"+proj=vgridshift +grids=./{self.corrector_surface} +multiplier=1"

        transformer = Transformer.from_pipeline(proj_string)

        transformed = np.asarray(transformer.transform(*coordinates.T, direction=TransformDirection.FORWARD)).T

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
        predictions_flat = residuals[None, :] @ weights

        # Kriging-varians (proces-varians): c0 - c^T w + mu
        cTw = np.einsum("im,im->m", cov_xy, weights)
        sigma2 = self.c0 - cTw + mu
        sigma2 = np.maximum(sigma2, 0.0)

        return predictions_flat, sigma2

    def estimate_trend(
        self,
        source_coordinates: CoordinateMatrix,
        target_coordinates: CoordinateMatrix,
    ) -> tuple[float, np.ndarray]:
        """Very simple trend estimation

        It's just a flat bias!
        Returns the estimated trend and the residuals
        """
        trend = np.mean(target_coordinates[:, 2] - source_coordinates[:, 2])
        residuals = (target_coordinates[:, 2] - source_coordinates[:, 2])-trend
        return trend, residuals

    def estimate(
        self,
        source_coordinates: CoordinateMatrix,
        target_coordinates: CoordinateMatrix,
        source_weights: CoordinateMatrix,
        target_weights: CoordinateMatrix,
    ) -> None:
        """
        Estimate the corrector surface using ordinary kriging

        The corrector surface is the surface describing the difference between
        source- and target heights.
        """
        lon = target_coordinates[:, 0]
        lat = target_coordinates[:, 1]

        # First ensure stationarity by estimating a trend surface and corresponding residuals.
        # it is these residuals that we are trying to model using kriging.
        self.trend, residuals = self.estimate_trend(source_coordinates, target_coordinates)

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

        # read gravgeoid geotiff to get a list of all the grid points
        # these are used as prediction points for the kriging
        p_lon, p_lat = get_geotiff_points(self.gravimetric_geoid)

        # compute covariance matrix between all input points X (gnsslev) and the gridded
        # prediction points Y
        XY_distances = _pairwise_euclidean_distances(X_geogr=(lon, lat), Y_geogr=(p_lon, p_lat))
        cov_xy = self.covariance_function(XY_distances, self.c0, self.x_half)

        corrector_flat, sigma2 = self.compute_predictions(residuals, inv_cov_xx, cov_xy)

        # Now we reapply the estimated trend (which is for now just a bias)
        corrector_flat += self.trend

        # Write output rasters, using metadata from gravgeoid raster
        metadata = read_geotiff_metadata(self.gravimetric_geoid)
        self.corrector_surface = Path(self.corrector_surface)
        error_grid_filename = self.corrector_surface.with_stem(self.corrector_surface.stem+"_errors")

        write_geotiff(self.corrector_surface, data_flat=corrector_flat, metadata=metadata)

        # output error estimates as standard deviations, in mm!
        write_geotiff(error_grid_filename, data_flat=np.sqrt(sigma2)*1000, metadata=metadata)

        # Until now we have just estimated the grid file. Now the task is to estimate
        # the fitted geoid in the fitting points for evaluating performance and comparing to target coordinates

        # For this, we can again use kriging directly, by computing the value at the exact
        # fitting points. Or we can use the grid in a simple proj operation <-- for this
        # to work, the grid must be quite fine (not coarse). Latter would be "most
        # correct" in the sense that it is the proj operation using the grid, that will be
        # used by the users! If the grid is too coarse then we will not be able to get the
        # value of the gravimetric geoid very precisely anyway. But the grid could also be too fine, and then
        # there might be a point in downsampling it. hmm.
        return
