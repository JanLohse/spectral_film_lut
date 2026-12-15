"""Additional utility functions."""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

import colour
import numpy as np
from colour.hints import LiteralRGBColourspace
from numba import njit
from numba import prange as _prange
from scipy.ndimage import median_filter

from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.core.color_processing import (
    apd_to_xyz,
    bw_inversion,
    output_transform,
)
from spectral_film_lut.core.color_space import (
    COLOR_SPACE_KEYS,
    GAMMA_FUNCTION_PEAK,
    GAMMA_KEYS,
)
from spectral_film_lut.core.xy_lut import UpsampleMethod

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    prange = range
    from spectral_film_lut.film_spectral import FilmSpectral
else:
    prange = _prange

MODES = Literal["full", "print", "negative", "grain"]
"""Conversion modes, i.e., what steps of the pipeline to activate."""


class FilmConversionOptions(TypedDict, total=False):
    """Optional keyword arguments accepted by :func:`film_conversion`."""

    mode: MODES
    input_colorspace: LiteralRGBColourspace | None
    exp_kelvin: float
    tint: float
    exp_comp: float
    color_masking: float | None
    dye_inhibition: float | None
    adx_coding: bool
    adx_scaling: float
    red_light: float
    green_light: float
    blue_light: float
    projector_kelvin: float
    white_clip: bool
    white_balance: int
    output_gamut: COLOR_SPACE_KEYS
    sat_adjust: float
    shadow_comp: float
    gamma_func: GAMMA_KEYS
    push_pull: float
    inversion: bool
    inversion_gamma: float
    idealized_curve: bool
    apd_intermediate: bool
    reference_negative: FilmSpectral | None
    upsampling_method: UpsampleMethod | str


def film_conversion(
    image: np.ndarray,
    negative_film: FilmSpectral,
    print_film: FilmSpectral | None = None,
    mode: MODES = "full",
    input_colorspace: LiteralRGBColourspace | None = None,
    exp_kelvin: float = 6500,
    tint: float = 0.0,
    exp_comp: float = 0.0,
    color_masking: float | None = None,
    dye_inhibition: float | None = None,
    adx_coding: bool = True,
    adx_scaling: float = 1.0,
    red_light: float = 0.0,
    green_light: float = 0.0,
    blue_light: float = 0.0,
    projector_kelvin: float = 6500,
    white_clip: bool = True,
    white_balance: int = 1,
    output_gamut: COLOR_SPACE_KEYS = "Rec. 709",
    sat_adjust: float = 1.0,
    shadow_comp: float = 0.0,
    gamma_func: GAMMA_KEYS = "Gamma 2.4",
    push_pull: float = 0.0,
    inversion: bool = False,
    inversion_gamma: float = 3.0,
    idealized_curve: bool = False,
    apd_intermediate: bool = False,
    reference_negative: FilmSpectral | None = None,
    upsampling_method: UpsampleMethod | str = "SFL upsampling",
) -> np.ndarray:
    """Emulates the full film pipeline including exposure, printing, and projection.

    Args:
        upsampling_method: How to perform spectral upsampling.
        reference_negative: Negative film used as reference for balancing intermediate
            ADX encoding.
        apd_intermediate: Whether to convert to APD values from layer activation values
            for the intermediate step between negative and print.
        image: The image (or LUT) containing the scene referred data.
        negative_film: The film stock to capture the scene.
        print_film: The optional print stock.
        mode: Which part of the pipeline to emulate.
        input_colorspace: The colorspace if the image. If None CIE XYZ is used.
        exp_kelvin: The scene WB in kelvin.
        tint: The tint adjustment on the green -- red/purple axis.
        exp_comp: Exposure compensation in stops.
        dye_inhibition: Strength of interlayer dye inhibition. 0 disables it.
        color_masking: How strong the color mask is on the negative film. 0 for no mask.
            1 for a perfectly optimized mask (no pollution of other layers). >1 for
            increased saturation. Most film stocks don't provide exact data. For films
            with orange mask can be close to 1, for other (e.g. slide film) should be
            set quite low.
        adx_scaling: When ADX encoding is used for negative/print/grain stages, what is
            by what factor to divide the output. For 1.0 we have pure ADX16 with a max
            density of 8, and for 4.0 we have ADX10 with a max density of 2.
        adx_coding: Whether to activate ADX encoding for partial pipelines. Ensures
            values stay within [0, 1] range. Necessary for save LUT generation.
        red_light: Offset of the red printer light from neutral.
        green_light: Offset of the green printer light from neutral.
        blue_light: Offset of the blue printer light from neutral.
        projector_kelvin: The white balance in kelvin of the projection or viewing
            illuminant.
        white_clip: Whether to adjust the output brightness that it clips at exactly 1.
        white_balance: White balance mode for slide projection:
            0 disabled, 1 based on mid gray, 2 based on peak white.
        output_gamut: The gamut of the output color space.
        sat_adjust: A saturation adjustment factor applied in OkLab. 1.0 for neutral,
            0.0 for monochrome, and >1.0 for increased saturation.
        shadow_comp: Shadow compensation to smoothly brighten or dark areas without
            clipped details. Function is based on the ITU Bt.1886 function and acts like
            a OOTF or inverse OOTF function for values of 1.0 and -1.0.
        gamma_func: The gamma function the output is encoded with.
        push_pull: By how many stops to push/pull the negative to adjust contrast.
        inversion: Apply inversion to the final output.
        inversion_gamma: The gamma used for inversion.
        idealized_curve: Replace the characteristic curve of the print film with an
            idealized one using `inversion_gamma` as the gamma factor.

    Returns:
        An image (or LUT) representing the transformed scene data after (partial) film
        emulation.

    """
    image = np.ascontiguousarray(image)

    if negative_film.density_measure == "status_a":
        apd_intermediate = False

    if mode == "negative" or mode == "full":
        image = negative_film.input_transform(
            image,
            colorspace=input_colorspace,
            exp_comp=exp_comp,
            exp_kelvin=exp_kelvin,
            tint=tint,
            dye_inhibition=dye_inhibition,
            push_pull=push_pull,
            upsampling_method=upsampling_method,
            color_masking=color_masking,
        )

        if apd_intermediate:
            image = negative_film.scan_with_apd(
                image,
                red_light=red_light,
                green_light=green_light,
                blue_light=blue_light,
                color_masking=color_masking,
                dye_inhibition=dye_inhibition,
            )

    if adx_coding and mode == "negative":
        image = negative_film.adx_encoding(
            image,
            adx_scaling,
            apd_intermediate,
            color_masking=color_masking,
            dye_inhibition=dye_inhibition,
        )

    if adx_coding and (mode == "print" or mode == "grain"):
        image = negative_film.adx_decoding(
            image,
            adx_scaling,
            apd_intermediate,
            color_masking=color_masking,
            dye_inhibition=dye_inhibition,
        )
    elif mode == "print" and negative_film.density_measure == "bw" and not apd_intermediate:
        image = image[..., 0][..., np.newaxis]  # reduce dim

    if mode == "print" or mode == "full":
        if inversion:
            if not apd_intermediate:
                image = negative_film.scan_with_apd(
                    image,
                    red_light=red_light,
                    green_light=green_light,
                    blue_light=blue_light,
                    color_masking=color_masking,
                    dye_inhibition=dye_inhibition,
                )

            if negative_film.density_measure == "bw":
                image = bw_inversion(image, inversion_gamma, projector_kelvin)

            else:
                image = apd_to_xyz(image, inversion_gamma, projector_kelvin)

        else:
            if print_film is not None:
                d_min = -math.log10(GAMMA_FUNCTION_PEAK.get(gamma_func, 1.0))
                output_film = print_film
                if apd_intermediate:
                    image = print_film.print_from_apd(
                        image,
                        idealized_curve=idealized_curve,
                        idealized_gamma=inversion_gamma,
                        reference_negative=reference_negative,
                        d_min=d_min,
                        color_masking=color_masking,
                    )
                else:
                    image = negative_film.print_to(
                        image,
                        print_film,
                        red_light,
                        green_light,
                        blue_light,
                        idealized_curve,
                        inversion_gamma,
                        d_min=d_min,
                        color_masking=color_masking,
                        dye_inhibition=dye_inhibition,
                    )
            else:
                output_film = negative_film

            image, _ = output_film.project(
                image,
                projector_kelvin,
                white_clip,
                white_balance if print_film is None else 0,
                color_masking=color_masking,
                dye_inhibition=dye_inhibition,
            )

        image = output_transform(
            image,
            output_gamut,
            sat_adjust=sat_adjust,
            shadow_comp=shadow_comp,
            gamma_func=gamma_func,
            rolloff=inversion,
        )

    if mode == "grain":
        image = negative_film.grain_transform(
            image, std_div=0.001, scale=adx_scaling, apd_intermediate=apd_intermediate
        )

    return image


def create_lut(
    negative_film: FilmSpectral,
    print_film: FilmSpectral | None = None,
    lut_size: int = 33,
    name: str = "test",
    cube: bool = True,
    linear_scaling: float = 1.0,
    filter_mode: str | None = None,
    **kwargs: Unpack[FilmConversionOptions],
) -> np.ndarray | str:
    """Create a 3D LUT using film spectral conversions.

    Args:
        negative_film: Film stock used to capture the scene.
        print_film: Optional print stock.
        lut_size: Size of the output LUT grid.
        name: Name and base filename of the LUT.
        cube: Write a `.cube` file instead of returning the table.
        linear_scaling: Scale applied to the LUT input grid.
        filter_mode: `oversampling`, `shift`, or `None`.
        **kwargs: Arguments passed to `film_conversion`.

    Returns:
        The LUT table, or the generated `.cube` filename.

    Modes:
        - `oversampling`: Oversampled grid followed by a median filter.
        - `shift`: Dual-grid evaluation followed by 8-corner voxel averaging.
        - `None`: Standard N-cube evaluation.

    """
    start = None
    if logger.isEnabledFor(logging.DEBUG):
        start = time.perf_counter()
        logger.debug(
            "Generating LUT (name=%s, size=%d, cube=%s, filter_mode=%s, mode=%s)",
            name,
            lut_size,
            cube,
            filter_mode,
            kwargs.get("mode", "full"),
        )

    # Construct evaluation grid
    if filter_mode is None:
        eval_grid = colour.LUT3D(size=lut_size).table
    elif filter_mode == "oversampling":
        eval_grid = colour.LUT3D(size=lut_size * 2 - 1).table
    elif filter_mode == "shift":
        g_k = np.clip((np.arange(lut_size + 1) - 0.5) / (lut_size - 1), 0.0, 1.0)
        r, g, b = np.meshgrid(g_k, g_k, g_k, indexing="ij")
        eval_grid = np.stack([r, g, b], axis=-1)
    else:
        raise ValueError(f"Unsupported filter_mode: {filter_mode}")

    # Apply film look
    table = film_conversion(eval_grid * linear_scaling, negative_film, print_film, **kwargs)
    if table.shape[-1] == 1:
        table = np.repeat(table, 3, axis=-1)

    # 3. Apply selected filtering mode
    if filter_mode == "oversampling":
        filtered_hi = np.zeros_like(table)
        for c in range(3):
            filtered_hi[..., c] = median_filter(table[..., c], size=3, mode="nearest")
        table = filtered_hi[::2, ::2, ::2]

    elif filter_mode == "shift":
        c000 = table[:-1, :-1, :-1]
        c100 = table[1:, :-1, :-1]
        c010 = table[:-1, 1:, :-1]
        c110 = table[1:, 1:, :-1]
        c001 = table[:-1, :-1, 1:]
        c101 = table[1:, :-1, 1:]
        c011 = table[:-1, 1:, 1:]
        c111 = table[1:, 1:, 1:]

        corners = np.stack([c000, c100, c010, c110, c001, c101, c011, c111], axis=0)
        table = np.median(corners, axis=0)

    if not cube:
        if start is not None:
            logger.debug("Created LUT table in %.4f seconds", time.perf_counter() - start)
        return table

    lut = colour.LUT3D(table=table, name=name)
    path = f"{name}.cube"
    colour.io.write_LUT(lut, path)
    logger.info("Saved LUT to %s", path)

    if start is not None:
        logger.debug("Created %s in %.4f seconds", path, time.perf_counter() - start)

    return path


@njit(parallel=True)
def multi_channel_interp(
    x: np.ndarray,
    curves: np.ndarray,
) -> np.ndarray:
    """Interpolate values in an N-D array over the last dimension.

    Interpolates values in an N-dimensional array ``x`` across the last
    dimension (channels) using a precomputed uniform grid defined by
    ``xp_common`` and ``fp_uniform``. Optionally performs linear
    interpolation or nearest-neighbor selection, and supports linear
    extrapolation on either end of the grid.

    Args:
        x: Input array of shape ``(..., channels)``.
        curves: Single xps and per channel fps stacked to shape (channesl + 1, N).

    Returns:
        Interpolated array with the same shape as ``x``.

    """
    orig_shape = x.shape
    c = orig_shape[-1]

    n = 1
    for i in range(len(orig_shape) - 1):
        n *= orig_shape[i]

    x_flat = x.reshape(n, c)

    num_bins = curves.shape[1]
    xp_min = curves[0, 0]
    xp_max = curves[0, -1]
    bin_width = (xp_max - xp_min) / (num_bins - 1)

    result = np.empty((n, c), dtype=DEFAULT_DTYPE)

    for i in prange(n):
        for ch in range(c):
            xi = x_flat[i, ch]
            if xi <= xp_min:
                result[i, ch] = curves[ch + 1, 0]
            elif xi >= xp_max:
                result[i, ch] = curves[ch + 1, -1]
            else:
                pos = (xi - xp_min) / bin_width
                idx = int(pos)
                f = pos - idx
                y0 = curves[ch + 1, idx]
                y1 = curves[ch + 1, idx + 1]
                result[i, ch] = y0 + f * (y1 - y0)

    return result.reshape(orig_shape)


@njit(parallel=True)
def apply_lut_tetrahedral_int(
    image: np.ndarray, lut: np.ndarray, bit_depth: int = 16, lut_depth: int = 8
) -> np.ndarray:
    """Apply a 3D LUT using tetrahedral interpolation.

    The input image is expected to have dtype ``uint16`` with values in
    the range ``[0, 65535]``. The output image has dtype ``uint8`` with
    values in the range ``[0, 255]``.

    Args:
        image: Input image of shape ``(H, W, 3)``,
            dtype ``uint16`` or ``uint8``.
        lut: 3D lookup table of shape
            ``(size, size, size, 3)``, dtype ``uint16`` or ``uint8``.
        bit_depth: Bit depth of the image.
        lut_depth: Bit depth of the lookup table.

    Returns:
        Output image of shape ``(H, W, 3)``, dtype ``uint8``.

    """
    h, w, c = image.shape
    size = lut.shape[0]
    max_value = 2**bit_depth - 1
    scale = max_value // (size - 1)
    scale_out = scale * 2 ** (lut_depth - 8)

    out = np.empty((h, w, 3), dtype=np.uint8)

    for y in prange(h):
        for x in prange(w):
            r = image[y, x, 0]
            g = image[y, x, 1]
            b = image[y, x, 2]

            r0 = r // scale
            g0 = g // scale
            b0 = b // scale

            dr = r % scale
            dg = g % scale
            db = b % scale

            r1 = min(r0 + 1, size - 1)
            g1 = min(g0 + 1, size - 1)
            b1 = min(b0 + 1, size - 1)

            # Fetch cube corners
            c000 = lut[r0, g0, b0]
            c100 = lut[r1, g0, b0]
            c010 = lut[r0, g1, b0]
            c001 = lut[r0, g0, b1]
            c110 = lut[r1, g1, b0]
            c101 = lut[r1, g0, b1]
            c011 = lut[r0, g1, b1]
            c111 = lut[r1, g1, b1]

            # Tetrahedral interpolation
            if dr >= dg:
                if dg >= db:
                    c = c000 * scale + dr * (c100 - c000) + dg * (c110 - c100) + db * (c111 - c110)
                elif dr >= db:
                    c = c000 * scale + dr * (c100 - c000) + db * (c101 - c100) + dg * (c111 - c101)
                else:
                    c = c000 * scale + db * (c001 - c000) + dr * (c101 - c001) + dg * (c111 - c101)
            else:
                if db >= dg:
                    c = c000 * scale + db * (c001 - c000) + dg * (c011 - c001) + dr * (c111 - c011)
                elif db >= dr:
                    c = c000 * scale + dg * (c010 - c000) + db * (c011 - c010) + dr * (c111 - c011)
                else:
                    c = c000 * scale + dg * (c010 - c000) + dr * (c110 - c010) + db * (c111 - c110)

            # Convert back to uint8 safely
            out[y, x, 0] = np.uint8(c[0] // scale_out)
            out[y, x, 1] = np.uint8(c[1] // scale_out)
            out[y, x, 2] = np.uint8(c[2] // scale_out)

    return out


def smooth_roll_off(
    x: np.ndarray,
    x0: float | np.ndarray,
    y0: float | np.ndarray,
    gamma: float,
    d_min: float = 0.0,
) -> np.ndarray:
    """Roll off density smoothly toward zero.

    Args:
        x: Values that are to be mapped.
        x0: At which position to hit y0.
        y0: Which value to hit at x0.
        gamma: The slope of the curve.
        d_min: Minimum density of the rolled-off curve.

    Returns:
        The rolled-off density values.

    """
    offset = np.log10(10 ** (y0 - d_min) - 1) - gamma * x0
    return np.log10(1 + 10 ** (gamma * x + offset)) + d_min


def linear_roll_off(
    x: np.ndarray,
    x0: float | np.ndarray,
    y0: float | np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Roll off values smoothly toward zero.

    Args:
        x: Values that are to be mapped.
        x0: At which position to hit y0.
        y0: Which value to hit at x0.
        gamma: The slope of the curve.

    Returns:
        The linearly rolled-off values.

    """
    return gamma * x + (y0 - x0 * gamma)


@njit(parallel=True)
def log_clip(image: np.ndarray) -> None:
    """Apply log10 efficiently and clip to 1e-16 for safety."""
    n = image.size
    for i in prange(n):
        x = image.flat[i]
        x = max(x, 1e-16)
        x = math.log10(x)
        image.flat[i] = x
