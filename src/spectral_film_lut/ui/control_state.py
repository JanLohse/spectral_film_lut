"""Determine which LUT controls are relevant to the selected pipeline."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ControlContext:
    """Pipeline state used to determine control availability."""

    mode: str
    has_print_film: bool
    inversion: bool
    apd_intermediate: bool
    idealized_curve: bool
    negative_density_measure: str
    output_density_measure: str


def _has_input_stage(context: ControlContext) -> bool:
    return context.mode in {"full", "negative"}


def _has_output_stage(context: ControlContext) -> bool:
    return context.mode in {"full", "print"}


def _has_projected_output(context: ControlContext) -> bool:
    return (
        _has_output_stage(context)
        and not context.inversion
        and context.output_density_measure != "bw"
    )


def _printer_lights_are_used(context: ControlContext) -> bool:
    if context.mode == "negative":
        return context.apd_intermediate
    if context.mode == "full":
        return context.apd_intermediate or context.has_print_film or context.inversion
    if context.mode == "print":
        return not context.apd_intermediate and (context.has_print_film or context.inversion)
    return False


def _red_blue_lights_are_used(context: ControlContext) -> bool:
    if not _printer_lights_are_used(context):
        return False
    if context.mode == "negative":
        return context.negative_density_measure != "bw"
    if context.mode == "full":
        if context.apd_intermediate or context.inversion:
            return context.negative_density_measure != "bw"
        return context.output_density_measure != "bw"
    if context.mode == "print":
        if context.apd_intermediate:
            return False
        if context.inversion:
            return context.negative_density_measure != "bw"
        return context.output_density_measure != "bw"
    return False


def _curve_gamma_is_used(context: ControlContext) -> bool:
    return _has_output_stage(context) and (
        context.inversion
        or (context.has_print_film and not context.inversion and context.idealized_curve)
    )


def _film_characteristic_controls_are_ignored(context: ControlContext) -> bool:
    return (
        context.negative_density_measure == "bw"
        or (context.mode == "grain" and context.apd_intermediate)
        or (context.mode == "print" and context.has_print_film and not context.inversion)
    )


CONTROL_DISABLE_RULES: dict[str, Callable[[ControlContext], bool]] = {
    "input_colorspace_selector": lambda context: not _has_input_stage(context),
    "exp_comp": lambda context: not _has_input_stage(context),
    "exp_wb": lambda context: not _has_input_stage(context),
    "tint": lambda context: not _has_input_stage(context),
    "push_pull": lambda context: not _has_input_stage(context),
    "spectral_upsampling_method": lambda context: not _has_input_stage(context),
    "negative_selector": lambda context: (
        context.mode == "print"
        and context.has_print_film
        and context.apd_intermediate
        and context.negative_density_measure != "status_a"
    ),
    "print_selector": lambda context: not _has_output_stage(context),
    "dye_inhibition": _film_characteristic_controls_are_ignored,
    "color_masking": _film_characteristic_controls_are_ignored,
    "red_light": lambda context: not _red_blue_lights_are_used(context),
    "blue_light": lambda context: not _red_blue_lights_are_used(context),
    "green_light": lambda context: not _printer_lights_are_used(context),
    "link_lights": lambda context: not _printer_lights_are_used(context),
    "projector_kelvin": lambda context: not _has_output_stage(context),
    "inversion_gamma": lambda context: not _curve_gamma_is_used(context),
    "idealized_curve": lambda context: (
        not (_has_output_stage(context) and context.has_print_film and not context.inversion)
    ),
    "white_clip": lambda context: not _has_projected_output(context),
    "white_balance": lambda context: (
        not (_has_projected_output(context) and not context.has_print_film)
    ),
    "output_gamut": lambda context: not _has_output_stage(context),
    "output_gamma": lambda context: not _has_output_stage(context),
    "sat_adjust": lambda context: not _has_output_stage(context),
    "shadow_comp": lambda context: not _has_output_stage(context),
    "adx_scale": lambda context: context.mode == "full",
}


def disabled_controls(context: ControlContext) -> set[str]:
    """Return control attributes disabled by the current pipeline state."""
    return {
        control for control, is_disabled in CONTROL_DISABLE_RULES.items() if is_disabled(context)
    }
