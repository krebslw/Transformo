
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
    sample_geotiff,
    add_geotiffs,
)

from transformo.operators import Helmert3Param, Helmert7Param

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

    # Name of input gravimetric geoid grid
    gravimetric_geoid: Optional[str] = None

    # Names of output corrector surface and fitted geoid grids
    corrector_surface: Optional[str] = None
    fitted_geoid: Optional[str] = None

    # These params are only declared so we can use them internally. They are not meant to be set
    # by the user
    _params: Optional[list] = []
    trend: Optional[float] = None
    c0: Optional[float] = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.corrector_surface = Path(self.corrector_surface)
        self.gravimetric_geoid = Path(self.gravimetric_geoid)
        self.fitted_geoid = Path(self.fitted_geoid)

    def _parameter_list(self) -> list[Parameter]:
        params: list[Parameter] = []
        params.append(Parameter("Residual variance", self.c0))
        return self._params + params

    def _proj_name(self) -> str:
        return "vgridshift"


    def forward(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Forward method of the geoid fitter.

        Transforms ellipsoidal heights to physical heights above the geoid, using the
        fitted geoid grid.
        """
        proj_string = f"+proj=vgridshift +grids=./{self.fitted_geoid} +multiplier=-1"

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
        Estimate the fitted geoid using ordinary kriging

        In the general case we usually estimate a transformation like so:

            target = f(source) + ε

        where both target and source are formally vectors representing a point in 3D
        space, i.e. with an X, Y, and Z component:

            source = [lon_s, lat_s, Z_s] and target = [lon_t, lat_t, Z_t]

        In this case, we are using the physical heights "H" as target, and ellipsoidal
        height "h" as source, and are not concerned with explaining differences in
        geographical position of the source- and target coordinates, i.e. we assume lon_s
        = lon_t and lat_s = lat_t.

        We can model the difference, using the gravimetric geoid, using the relation h - H
        = N_grav:

            f(source) = h - N_grav

        However, this will usually produce errors ε with a significant bias, due to
        different reference levels of the gravimetric geoid and the physical height
        system. The model can therefore further improved by adding a trend term T:

            f(source) = h - N_grav + T

        where the trend T might be dependent on the points' positions, such as a tilted plan
        or higher order polynomial surface.

        Assuming that the residuals ε are now stationary, we can describe them by a ordinary
        kriging.

        In practice, we remove and estimate the signal parts sequentially:

        1) remove contribution from gravimetric geoid
        H = (h - N_grav) + ε_1

        2) compute trend T of ε_1 and remove:
        ε_1 = T(...) + ε_2

        3) compute kriged surface K based on residuals ε_2 from previous step:
        ε_2 = K(...) + ε_3

        4) Add back all the contributions, to get the final fitted geoid f(source):
        f(source) = K(...) + T(...) + N_grav

        The surface C(...) = K(...) + T(...) is usually described as the "corrector surface"
        as it is the correction made to the gravimetric geoid by the geoid fitting process.

        The errors from the kriging process can be made arbitrarily small in the fiting points,
        thus it is necessary to perform external validation of the fitted geoid, possibly through
        "leave-X-out" cross-validation.
        """
        lon, lat = target_coordinates[:, 0], target_coordinates[:, 1]

        # Read gravgeoid geotiff to get flattened lists of all the grid points
        # these are used as prediction points for the kriging
        p_lon, p_lat = get_geotiff_points(self.gravimetric_geoid)

        # get observed and gravimetric geoid values in CoordinateMatrix form
        geoid_obs = np.column_stack((lon, lat, source_coordinates[:, 2] - target_coordinates[:, 2]))
        geoid_grav = sample_geotiff(self.gravimetric_geoid, source_coordinates)

        # First we ensure stationarity by detrending the data. This is done by estimating
        # some (simple) trend surface, and corresponding residuals.
        # The residuals are then modelled using kriging
        detrender = Helmert3Param()

        detrender.estimate(
            source_coordinates = geoid_grav,
            target_coordinates = geoid_obs,
            source_weights = source_weights,
            target_weights = target_weights,
        )
        # Add the detrender's params to the GeoidFitOperator's params list
        self._params = detrender._parameter_list()

        # Apply the estimated trend to gravimetric geoid and compute residuals
        geoid_obs_approx = detrender.forward(geoid_grav)
        residuals = geoid_obs[:, 2] - geoid_obs_approx[:, 2]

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

        # Reapply the estimated trend
        # Since the detrender might also be e.g. a slanted surface, therefore we have to provide lon,
        # lat and in the proper CoordinateMatrix format as well.
        # But, for saving the corrector surface as a tif, we only need the z-value which is
        # therefore extracted promptly afterwards
        corrector_flat = detrender.forward(np.column_stack((p_lon, p_lat, residuals_predictions)))[:,2]

        # get fitted geoid by adding the corrector surface to the gravimetric geoid
        fitted_geoid_flat = corrector_flat + sample_geotiff(self.gravimetric_geoid, np.column_stack((p_lon, p_lat, residuals_predictions)))[:,2]

        # Write output rasters, using metadata from gravgeoid raster
        metadata = read_geotiff_metadata(self.gravimetric_geoid)

        self.corrector_surface = Path(self.corrector_surface)
        error_grid_filename = self.corrector_surface.with_stem(self.corrector_surface.stem+"_errors")

        write_geotiff(self.corrector_surface, data_flat=corrector_flat, metadata=metadata)

        # output error estimates as standard deviations, in mm!
        write_geotiff(error_grid_filename, data_flat=np.sqrt(sigma2)*1000, metadata=metadata)

        # now save the fitted geoid
        write_geotiff(self.fitted_geoid, data_flat=fitted_geoid_flat, metadata=metadata)
