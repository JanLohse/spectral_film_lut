"""Color processing transforms not directly related to film."""

import math

import colour
import numpy as np

from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.core.color_space import (
    COLOR_SPACE_KEYS,
    COLOR_SPACES,
    GAMMA_FUNCTION_PEAK,
    GAMMA_FUNCTIONS,
    GAMMA_KEYS,
)
from spectral_film_lut.core.xy_lut import apply_2d_lut, xyS_to_XYZ


def CCT_to_xy(CCT: float) -> np.ndarray:
    """Convert a color temperature in kelvin to the closest CIE xy coordinates.

    Args:
        CCT: Correlated color temperature in kelvin.

    Returns:
        CIE xy coordinates.

    """
    CCT_3 = CCT**3
    CCT_2 = CCT**2

    if CCT <= 7000:
        x = -4.607 * 10**9 / CCT_3 + 2.9678 * 10**6 / CCT_2 + 0.09911 * 10**3 / CCT + 0.244063
    else:
        x = -2.0064 * 10**9 / CCT_3 + 1.9018 * 10**6 / CCT_2 + 0.24748 * 10**3 / CCT + 0.23704

    y = -3.000 * x**2 + 2.870 * x - 0.275
    return np.array([x, y], DEFAULT_DTYPE)


COLORCHECKER_2005 = np.array(
    [
        [0.3457, 0.3585, 100.0],
        [0.4316, 0.3777, 10.08],
        [0.4197, 0.3744, 34.95],
        [0.2760, 0.3016, 18.36],
        [0.3703, 0.4499, 13.25],
        [0.2999, 0.2856, 23.04],
        [0.2848, 0.3911, 41.78],
        [0.5295, 0.4055, 31.18],
        [0.2305, 0.2106, 11.26],
        [0.5012, 0.3273, 19.38],
        [0.3319, 0.2482, 6.37],
        [0.3984, 0.5008, 44.46],
        [0.4957, 0.4427, 43.57],
        [0.2018, 0.1692, 5.75],
        [0.3253, 0.5032, 23.18],
        [0.5686, 0.3303, 12.57],
        [0.4697, 0.4734, 59.81],
        [0.4159, 0.2688, 20.09],
        [0.2131, 0.3023, 19.30],
        [0.3469, 0.3608, 91.31],
        [0.3440, 0.3584, 58.94],
        [0.3432, 0.3581, 36.32],
        [0.3446, 0.3579, 19.15],
        [0.3401, 0.3548, 8.83],
        [0.3406, 0.3537, 3.11],
    ],
    DEFAULT_DTYPE,
)
"""The XYZ value for the colorchecker 2005 data."""
COLORCHECKER_2005 = colour.xyY_to_XYZ(COLORCHECKER_2005)
COLORCHECKER_2005 *= np.array([0.95047, 1.00000, 1.08883]) / COLORCHECKER_2005[0]
COLORCHECKER_2005 = COLORCHECKER_2005[1:]
COLORCHECKER_2005 = np.asarray(COLORCHECKER_2005, DEFAULT_DTYPE)


def compress_gamut(image: np.ndarray, gamut_compression: float | None = None) -> np.ndarray:
    """Compress gamut while limiting relative distance from achromatic.

    This limits the maximal relative distance from the
    achromatic. Inspired by ACES Reference Gamut Compression. Has been simplified
    to be color space agnostic and use a simple clipping function instead of a
    roll-off. It is not perceptually neutral and should be used conservatively. It
    is intended to fix numeric issues in highly saturated colors, and not to be part
    of look creation.

    Args:
        image: The image to transform.
        gamut_compression: How strong to compress. strength=1 is uncompressed and
            strength=0 is fully desaturated.

    Returns:
        The compressed image.

    """
    if gamut_compression is None:
        gamut_compression = 0.99

    # Get achromatic value
    a = image.max(axis=-1, keepdims=True)

    # Compute and limit distance from achromatic value.
    d = np.where(a > 0, (a - image) / np.abs(a), 0)
    d = np.clip(d, 0, gamut_compression)

    # Reconstruct image with limited distance, resulting in limited saturation.
    image = a - d * np.abs(a)

    return image


def output_color_transform(
    image: np.ndarray,
    output_gamut: COLOR_SPACE_KEYS = "Rec. 709",
    sat_adjust: float = 1.0,
    lut_size: int = 33,
    rolloff: bool = False,
    gamma_func: GAMMA_KEYS = "Gamma 2.4",
    gamut_compression: float | None = None,
) -> np.ndarray:
    """Transform from XYZ to the target gamut and adjust the saturation.

    Saturation adjustment is performed in OkLch for visual uniformity.
    Gamut compression is performed to avoid visual artifacts.
    To preserve high performance the transforms are applied as a 2D xy LUT.

    Args:
        image: The XYZ image to transform.
        output_gamut: The name of the output color space.
        sat_adjust: By what factor to multiply the saturation.
        lut_size: The size of the LUT. Default is 33x33.
        rolloff: Apply a highlight roll-off before encoding.
        gamma_func: Gamma or transfer function used for display output.
        gamut_compression: Relative gamut distance limit, or `None` for the default.

    Returns:
        The transformed image in the output gamut.

    """
    if image.shape[-1] == 1:
        return np.repeat(image, 3, axis=-1)

    # initialize 2.5D XYZ LUT
    x = np.linspace(0, 1, lut_size, dtype=np.float32)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    lut_id = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    lut_XYZ = xyS_to_XYZ(lut_id)

    lut_Y_original = lut_XYZ[..., 1:2].copy()

    # adjust saturation
    if sat_adjust != 1:
        lut_oklab = colour.XYZ_to_Oklab(lut_XYZ)
        lut_oklab[..., 1:3] *= sat_adjust
        lut_XYZ = colour.Oklab_to_XYZ(lut_oklab)

    # convert to output color space
    color_space = COLOR_SPACES[output_gamut]
    if color_space is not None:
        lut_XYZ @= color_space.xyz_to_rgb.T

    # compress gamut
    lut_XYZ = compress_gamut(lut_XYZ, gamut_compression=gamut_compression)

    # restore correct luminance after gamut compression
    if color_space is not None:
        lut_Y_compressed = (lut_XYZ @ color_space.rgb_to_xyz.T)[..., 1:2]
    else:
        lut_Y_compressed = lut_XYZ[..., 1:2]
    lut_XYZ *= lut_Y_original / lut_Y_compressed

    # apply to image safely
    image = np.clip(image, 0, None)
    image = apply_2d_lut(image, lut_XYZ)

    peak = GAMMA_FUNCTION_PEAK.get(gamma_func, 1.0)
    if rolloff:
        image *= peak / (image + peak)

    image = np.clip(image, 0.0, peak)

    return image


def shadow_compensation(image: np.ndarray, intensity: float = 0.0) -> np.ndarray:
    """Raise or lower shadows using an inverse-compatible OOTF.

    This has been computed to act as an OOTF for the ITU-R
    BT.1886 curve. Setting gamma to Gamma 2.4 and Black offset to 1.0 will yield
    essentially Rec. 709. Setting gamma to Rec. 709 and Black offset to -1.0 in turn
    gives essentially Gamma 2.4. Has been computed from BT.1886 as to not be
    piecewise, and to not overfit to Rec. 709.

    Args:
        image: The image to transform. Assumed to be in linear gamma.
        intensity: How much to lift or lower particularly dark areas. For 0 no
            effect, 1 and -1 act as forward and inverse OOTFs respectively.

    Returns:
        The shadow compensated image.

    """
    # Make the intensity less sensitive close to 0.
    intensity *= abs(intensity)

    # black of 1.2% and gamma 2.4 chosen to match Rec. 709 closely
    black = 0.012 * abs(intensity)
    gamma = 2.4

    # a and b from ITU-R BT.1886
    a = (1 - black ** (1 / gamma)) ** gamma
    b = (black ** (1 / gamma)) / (1 - black ** (1 / gamma))

    if intensity > 0:
        image = (a * (image ** (1 / gamma) + b) ** gamma - black) / (1 - black)
    elif intensity < 0:
        image = (((image * (1 - black) + black) / a) ** (1 / gamma) - b) ** gamma

    return image


def simple_shadow_compensation(
    image: np.ndarray, intensity: float = 0.0, d_max: float = 2.0
) -> np.ndarray:
    r"""Apply a simple shadow compensation curve.

    For an intensity
    of 1.0 we lift the shadow such that the black level is that of a print with density
    d_min. The functions is supposed to be simple, but still resemble the natural
    shadow roll-off of a photographic print. $\sqrt{x^2 + black^2}$, where
    $black = 10^{-d_{max}}$.

    For negative intensities we apply the same function, but then shift and scale it
    so that 0% brightness stays at 0% and 100% stays at 100%.

    Args:
        image: The image (or LUT) to transform.
        intensity: The intensity in the range [-1, 1], where 0 has no effect.
        d_max: The maximal density that is achieved when intensity = 1.

    Returns:
        The image with adjusted shadow compensation.

    """
    if not intensity:
        return image
    transmittance_min = 10 ** (-d_max)
    rolloff = abs(intensity) * transmittance_min
    image = np.sqrt(image**2 + rolloff**2)
    if intensity < 0:
        image = image / (1 - rolloff) - (rolloff / (1 - rolloff))
    return image


def output_transform(
    image: np.ndarray,
    output_gamut: COLOR_SPACE_KEYS,
    sat_adjust: float = 1.0,
    lut_size: int = 33,
    shadow_comp: float = 0.0,
    gamma_func: GAMMA_KEYS = "Gamma 2.4",
    rolloff: bool = False,
    gamut_compression: float | None = None,
) -> np.ndarray:
    """Transform display-referred CIE XYZ data to a display color space.

    This applies post-processing adjustments.
    post-processing adjustments.

    Args:
        image: The image (or LUT) in linear CIE XYZ in the range [0, 1] to transform.
        output_gamut: The output display gamut.
        sat_adjust: How much to adjust the saturation. Unchanged for 1.0, BW for 0.0,
            and increased saturation for >1.0.
        lut_size: The size of the 2D xy LUT used to apply output color transform.
        shadow_comp: How much to compensate the shadows in the range [-1, 1].
        gamma_func: The gamma function to encode the output in.
        rolloff: Apply a highlight roll-off before encoding.
        gamut_compression: Relative gamut distance limit, or `None` for the default.

    Returns:
        The transformed image in the target gamma and gamut.

    """
    image = output_color_transform(
        image,
        output_gamut,
        sat_adjust,
        lut_size,
        rolloff=rolloff,
        gamma_func=gamma_func,
        gamut_compression=gamut_compression,
    )

    if shadow_comp:
        image = simple_shadow_compensation(image, shadow_comp)

    image = np.asarray(GAMMA_FUNCTIONS[gamma_func](image))

    return image


def CCT_to_XYZ(CCT: float, Y: float = 1.0, tint: float = 0.0) -> np.ndarray:
    """Convert a color temperature in kelvin to CIE XYZ.

    Args:
        CCT: Correlated color temperature in kelvin.
        Y: Luminance value.
        tint: Green-red/purple tint adjustment.

    Returns:
        CIE XYZ values.

    """
    xy = CCT_to_xy(CCT)
    xyY = (xy[0], xy[1], Y)
    XYZ = colour.xyY_to_XYZ(xyY)
    Lab = colour.XYZ_to_Oklab(XYZ)
    Lab += np.array([0, 0.9849548, -0.17281227]) * tint / 15
    XYZ = colour.Oklab_to_XYZ(Lab)
    return XYZ


CDD_TO_CID = np.array(
    [
        [0.75573, 0.05901, 0.16134],
        [0.22197, 0.96928, 0.07406],
        [0.02230, -0.02829, 0.76460],
    ],
    DEFAULT_DTYPE,
).T

EXP_TO_ACES = np.array(
    [
        [0.72286, 0.11923, 0.01427],
        [0.12630, 0.76418, 0.08213],
        [0.15084, 0.11659, 0.90359],
    ],
    DEFAULT_DTYPE,
)


def apd_to_xyz(
    apd: np.ndarray,
    inversion_gamma: float = 2.0,
    projector_kelvin: float = 6500,
    exp_to_xyz: np.ndarray | None = None,
) -> np.ndarray:
    """Adapt the ADX-to-ACES transform for APD input.

    Based on the [ADX to ACES transform](https://github.com/aces-aswf/aces-input-and-colorspaces/blob/main/ADX/CSC.Academy.ADX10_to_ACES.ctl),
    this maps APD input to ACES instead of the original ADX10 to ACES AP0.

    Args:
        apd: The input APD data.
        inversion_gamma: The gamma to apply.
        projector_kelvin: White point in kelvin.
        exp_to_xyz: Matrix used for converting from layer exposure to CIE XYZ.

    Returns:
        The transformed image in CIE XYZ.

    """
    # Convert for APD to channel dependent density
    cdd = apd * np.array([1.0, 0.92, 0.95], DEFAULT_DTYPE)

    # Convert to channel independent density
    cid = cdd @ CDD_TO_CID.T

    # Compute the reference exposure point (adjusted to 0.78 from the original 0.7)
    ref_pt = 0.78 * inversion_gamma - math.log10(0.18)

    # Compute log exposure
    logE = inversion_gamma * cid - ref_pt

    # Compute exposure
    exp = 10**logE

    # Convert to xyz
    if exp_to_xyz is None:
        white_point = CCT_to_xy(projector_kelvin)
        exp_to_xyz = colour.RGB_to_XYZ(EXP_TO_ACES, "ACES2065-1", illuminant=white_point)
    else:
        white_point = CCT_to_XYZ(projector_kelvin)
        exp_to_xyz = exp_to_xyz / exp_to_xyz.sum(axis=0) * white_point

    xyz = exp @ exp_to_xyz

    return xyz


def bw_inversion(
    apd: np.ndarray,
    inversion_gamma: float = 2.0,
    projector_kelvin: float = 6500,
) -> np.ndarray:
    """Invert BW APD density values similar to `apd_to_xyz`.

    Args:
        apd: The input APD data.
        inversion_gamma: The gamma to apply.
        projector_kelvin: White point in kelvin.

    Returns:
        The transformed image in CIE XYZ.

    """
    density = apd.mean(axis=-1, keepdims=True)

    ref_pt = 0.78 * inversion_gamma - math.log10(0.18)

    # Compute log exposure
    logE = inversion_gamma * density - ref_pt

    # Compute exposure
    exp = 10**logE
    white = CCT_to_XYZ(projector_kelvin, Y=1.0)[None, None, :]
    return exp * white
