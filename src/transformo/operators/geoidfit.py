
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

from transformo.operators import Helmert3Param
from transformo.operators import ProjOperator
from transformo.operators.generic_kriging import KrigingOperator


class GeoidfitOperator(Operator):
    """
    A geoid fitting operator that estimates a fitted geoid from
    ellipsoidal and levelled heights, and a gravimetric geoid

    The operator's "estimate" method produces 4 tif-files:

        fitted_geoid: The main transformation, that transforms the ellipsoidal height into physical heights
        corrector_surface: The difference between the fitted and gravimetric geoid models
        residual_surface: Kriged surface, i.e. corrector surface without trend
        residual_surface_errors: Estimated kriging errors

    """
    type: Literal["geoidfit"] = "geoidfit"

    # Tuning parameters
    x_half: Optional[float] = None
    stddev_minimum: Optional[float] = None

    # Name of input gravimetric geoid grid
    gravimetric_geoid: Optional[str] = None

    # Names of output grids
    residual_surface: Optional[str] = "residual_surface.tif"
    corrector_surface: Optional[str] = "corrector_surface.tif"
    fitted_geoid: Optional[str] = "fitted_geoid.tif"

    # These params are only declared so we can use them internally. They are not meant to be set
    # by the user
    _params: Optional[list] = []
    trend: Optional[float] = None
    c0: Optional[float] = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)


    def _parameter_list(self) -> list[Parameter]:
        params: list[Parameter] = []
        params.append(Parameter("Residual variance", self.c0))
        return self._params + params

    def _proj_name(self) -> str:
        return "vgridshift"


    @property
    def proj_string(self) -> str:
        return f"+proj=vgridshift +grids=./{self.fitted_geoid} +multiplier=-1"


    def forward(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Forward method of the geoid fitter.

        Transforms ellipsoidal heights to physical heights above the geoid, using the
        fitted geoid grid.
        """
        transformer = Transformer.from_pipeline(self.proj_string)

        transformed = np.asarray(transformer.transform(*coordinates.T, direction=TransformDirection.FORWARD)).T

        return transformed


    def inverse(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """
        Inverse method of the geoid fitter.

        Transforms physical heights to ellipsoidal heights, using the fitted geoid grid.
        """
        transformer = Transformer.from_pipeline(self.proj_string)

        transformed = np.asarray(transformer.transform(*coordinates.T, direction=TransformDirection.INVERSE)).T

        return transformed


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

        We seek to model the differences by fitting an interpolation grid, using the
        relation h - H = N:

            f(source) = h - N_fitted

        Initially, we can use a gridded gravimetric geoid model N_grav:

            N_fitted = N_grav

        However, this will usually produce errors ε with a significant bias, due to
        different reference levels of the gravimetric geoid and the physical height
        system. The model can therefore further improved by removing a trend term T:

            N_fitted = N_grav - T

        where the trend T might be dependent on the points' positions, such as a tilted plan
        or higher order polynomial surface.

        Assuming that the residuals ε are now stationary, we can model them by ordinary
        kriging.

        In practice, we remove and estimate the signal parts sequentially:

        1) remove contribution from gravimetric geoid:
        H = (h - N_grav) + ε_1

        2) compute trend T of ε_1 and remove:
        ε_1 = T + ε_2

        3) compute kriged surface K based on residuals ε_2 from previous step:
        ε_2 = K + ε_3

        4) Add back all the contributions, to get the final fitted geoid:

        N_fitted = N_grav - T - K = N_grav - C

        The surface C = K + T is usually described as the "corrector surface"
        as it is the correction made to the gravimetric geoid by the geoid fitting process.

        The errors from the kriging process can be made arbitrarily small in the fiting
        points by choosing small enough a priori errors, thus it is necessary to perform
        external validation of the fitted geoid, possibly through "leave-X-out"
        cross-validation.
        """
        # Remove gravgeoid, i.e. compute H_approx = h - N_grav
        gravgeoid_remover = ProjOperator(
            proj_string = f"+proj=vgridshift +grids=./{self.gravimetric_geoid} +multiplier=-1"
        )

        H_approx = gravgeoid_remover.forward(source_coordinates)
        self._params = gravgeoid_remover._parameter_list()

        # Detrending
        detrender = Helmert3Param()
        detrender.estimate(
            source_coordinates = H_approx,
            target_coordinates = target_coordinates,
            source_weights = source_weights,
            target_weights = target_weights,
        )
        # Add the detrender's params to the GeoidFitOperator's params list
        self._params = detrender._parameter_list()

        # Remove trend, by H_approx = H_approx + T(...) = h - N_grav + T(...)
        H_approx = detrender.forward(H_approx)

        # Kriging
        kriger = KrigingOperator(
            x_half = self.x_half,
            stddev_minimum = self.stddev_minimum,
            gravimetric_geoid = self.gravimetric_geoid,
            residual_surface = self.residual_surface,
        )
        kriger.estimate(
            source_coordinates = H_approx,
            target_coordinates = target_coordinates,
            source_weights = source_weights,
            target_weights = target_weights,
        )

        # We have now estimated both the trend and kriging surface,
        # so now we recombine everything into a single grid
        # Get the residual surface that we just computed
        residual_surface = get_geotiff_points(self.residual_surface)

        # Add back the estimated trend to get the corrector_surface
        corrector_surface_flat = detrender.forward(np.column_stack(residual_surface))[:,2]

        # Subtract corrector surface from the gravimetric geoid to get the fitted geoid

        # This doesnt work, because the ProjOperator requires a time-dimension:
        # fitted_geoid_flat = gravgeoid_remover.inverse(corrector_surface)[:,2]

        grav_geoid_flat = get_geotiff_points(self.gravimetric_geoid)[2]
        fitted_geoid_flat = grav_geoid_flat - corrector_surface_flat

        # Write output rasters, using metadata from gravgeoid raster
        metadata = read_geotiff_metadata(self.gravimetric_geoid)

        write_geotiff(self.corrector_surface, data_flat=corrector_surface_flat, metadata=metadata)
        write_geotiff(self.fitted_geoid, data_flat=fitted_geoid_flat, metadata=metadata)
