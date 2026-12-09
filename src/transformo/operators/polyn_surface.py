
from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from transformo._typing import CoordinateMatrix
from transformo.core import Operator
from transformo.datatypes import Parameter

class PolynomialSurfaceOperator(Operator):
    """Polynomial surface operator

    Fits a polynomial surface to describe differences in source/target heights
    (z-coordinates). It is assumed that source/target x- and y-coordinates are identical.

    Furthermore, the operator uses the x- and y-coordinates as-is. Thus it would be most
    appropriate to first transform to a distance-preserving projection. For example, using
    geographic coordinates, will yield skewed results.
    """
    type: Literal["polynomial_surface"] = "polynomial_surface"

    degree: Optional[int] = 0

    coefficients: Optional[tuple[float]] = None

    def _proj_name(self) -> str:
        return "noop"

    def _parameter_list(self) -> list[Parameter]:
        params: list[Parameter] = []
        params.append(Parameter("coeffs", self.coefficients))
        return params

    def setup_system_matrix(
        self, xs: np.ndarray, ys: np.ndarray,
    ) -> np.ndarray:
        """Set up the system matrix used to solve for the polynomial surface

        The polynomial degree is set using the Operators' ``degree`` parameter.
        """

        A = np.polynomial.polynomial.polyvander2d(xs, ys, [self.degree, self.degree])

        # polyvander2d returns a matrix where the degree of each variable is at most `degree`
        # This means that the total degree of some of the terms in the polynomial is actually 2*degree.
        # I.e. polyvander2d(x, y, deg = [2,2]) corresponds to the polynomial
        # a + b*y + c*y^2 + d*x + e*x*y + f*x*y^2 + g*x^2 + h*x^2*y + i*x^2*y^2
        # with this knowledge of how polyvander2d works, we filter for the columns where
        # the total degree is not greater than the set degree
        column_total_degree_filter = [
            (x_degree+y_degree)<=self.degree for x_degree in range(self.degree+1) for y_degree in range(self.degree+1)
        ]
        return A[:, column_total_degree_filter]

    def forward(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """Forward method of the polynomial surface operator"""
        coords = coordinates.copy()

        xs = coords[:,0]
        ys = coords[:,1]

        A = self.setup_system_matrix(xs, ys)

        trend = A.dot(self.coefficients)

        coords[:,2] += trend

        return coords

    def inverse(self, coordinates: CoordinateMatrix) -> CoordinateMatrix:
        """Inverse method of the polynomial surface operator"""
        coords = coordinates.copy()

        xs = coords[:,0]
        ys = coords[:,1]

        A = self.setup_system_matrix(xs, ys)

        trend = A.dot(self.coefficients)

        coords[:,2] -= trend

        return coords

    def estimate(
        self,
        source_coordinates: CoordinateMatrix,
        target_coordinates: CoordinateMatrix,
        source_weights: CoordinateMatrix,
        target_weights: CoordinateMatrix,
    ) -> None:
        # assume lons/lats of source and target are identical
        xs = source_coordinates[:,0]
        ys = source_coordinates[:,1]

        residuals = target_coordinates[:,2] - source_coordinates[:,2]

        A = self.setup_system_matrix(xs, ys)
        self.coefficients, *_ = np.linalg.lstsq(A, residuals, rcond=None)


class TiltedPlaneOperator(PolynomialSurfaceOperator):
    """Tilted plane operator"""
    type: Literal["tilted_plane"] = "tilted_plane"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        # A tilted plane is just a polynomial surface of degree 1
        self.degree = 1

