"""Tests for neutral print-stock rendering."""

import numpy as np
import pytest

from spectral_film_lut import FUJI_CA_MAXIMA, KODAK_2383, KODAK_5207, KODAK_PORTRA_400
from spectral_film_lut.core.color_processing import CCT_to_XYZ
from spectral_film_lut.core.utils import film_conversion
from spectral_film_lut.film_spectral import FilmSpectral

pytestmark = pytest.mark.component


def test_apd_middle_gray_stays_neutral_across_print_stocks() -> None:
    """Keep 18% neutral input gray balanced on supported color print stocks."""
    negative = FilmSpectral(KODAK_PORTRA_400)
    reference_negative = FilmSpectral(KODAK_5207)
    middle_gray = CCT_to_XYZ(6500, 0.18)[None, None, :]
    for print_data in (KODAK_2383, FUJI_CA_MAXIMA):
        output = film_conversion(
            middle_gray,
            negative,
            FilmSpectral(print_data),
            output_gamut="Rec. 709",
            gamma_func="Gamma 2.4",
            projector_kelvin=6500,
            exp_kelvin=6500,
            dye_inhibition=0.5,
            color_masking=0.5,
            apd_intermediate=True,
            reference_negative=reference_negative,
        )

        np.testing.assert_allclose(output[..., 0], output[..., 1], atol=5e-4)
        np.testing.assert_allclose(output[..., 1], output[..., 2], atol=5e-4)
