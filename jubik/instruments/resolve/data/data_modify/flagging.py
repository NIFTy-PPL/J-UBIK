import numpy as np
from astropy import units as u
from nifty.re import logger

from .....grid import Grid
from ...conventions import OBSERVATION_FREQ_UNIT, OBSERVATION_UVW_UNIT
from ...parse.data.data_modify.flagging import FlagWeights
from ..observation import Observation

__all__ = [
    "flag_baseline",
    "flag_station",
    "flag_weights",
    "check_nyquist",
    "drop_beyond_nyquist",
]


def flag_baseline(
    observation: Observation, ant1_index: int, ant2_index: int
) -> Observation:
    ant1 = observation.antenna_positions.ant1
    ant2 = observation.antenna_positions.ant2
    if ant1 is None or ant2 is None:
        raise RuntimeError(
            "The calibration information needed for flagging a baseline is not "
            "available. Please import the measurement set with "
            "`with_calib_info=True`."
        )
    if not np.all(ant1 < ant2):
        raise RuntimeError(
            "Flagging a baseline assumes that the data set is sorted such that "
            "`ant1 < ant2` for every row."
        )
    ind = np.logical_and(ant1 == ant1_index, ant2 == ant2_index)
    wgt = observation._weight.copy()
    wgt[:, ind] = 0.0
    if np.sum(ind) > 0:
        antenna_names = observation.auxiliary_table("ANTENNA")["STATION"]
        ant1_name = antenna_names[ant1_index]
        ant2_name = antenna_names[ant2_index]
        print(
            f"INFO: Flag baseline {ant1_name}-{ant2_name}, {np.sum(ind)}/{observation.nrow} rows flagged."
        )
    return Observation(
        observation._antpos,
        observation._vis,
        wgt,
        observation._polarization,
        observation._freq,
        observation._auxiliary_tables,
    )


def flag_station(observation: Observation, ant_index: int) -> Observation:
    ant1 = observation.antenna_positions.ant1
    ant2 = observation.antenna_positions.ant2
    if ant1 is None or ant2 is None:
        raise RuntimeError(
            "The calibration information needed for flagging a baseline is not "
            "available. Please import the measurement set with "
            "`with_calib_info=True`."
        )
    if not np.all(ant1 < ant2):
        raise RuntimeError(
            "Flagging a station assumes that the data set is sorted such that "
            "`ant1 < ant2` for every row."
        )
    ind = np.logical_or(ant1 == ant_index, ant2 == ant_index)
    wgt = observation._weight.copy()
    wgt[:, ind] = 0.0
    if np.sum(ind) > 0:
        ant_name = observation.auxiliary_table("ANTENNA")["STATION"][ant_index]
        print(
            f"INFO: Flag station {ant_name}, {np.sum(ind)}/{observation.nrow} rows flagged."
        )
    return Observation(
        observation._antpos,
        observation._vis,
        wgt,
        observation._polarization,
        observation._freq,
        observation._auxiliary_tables,
    )


def flag_weights(obs: Observation, setting: FlagWeights | None) -> Observation:
    """Mask visibilities and weights according to setting.min, setting.max."""

    if setting is None:
        return obs

    mask_bigger = obs.weight > setting.max
    mask_smaller = obs.weight < setting.min
    mask = ~(mask_bigger + mask_smaller).any(axis=(0, 2))

    if not mask.any():
        raise ValueError(
            "Flagging the weights would remove all rows of the observation. "
            f"Please adapt the weight bounds ({setting.min}, {setting.max})."
        )

    visibilities = obs.vis[:, mask, :]
    weights = obs.weight[:, mask, :]
    # `AntennaPositions.__getitem__` masks the calibration information (ant1,
    # ant2, time) alongside uvw and handles the only_imaging case.
    antenna_positions = obs.antenna_positions[mask]

    logger.info(f"Masking {(~mask).sum()} CorruptedWeights")

    return Observation(
        antenna_positions,
        visibilities,
        weights,
        obs.legacy_polarization,
        obs.freq,
        auxiliary_tables=obs._auxiliary_tables,
    )


def _uv_in_wavelengths(observation: Observation) -> np.ndarray:
    """``|u|``, ``|v|`` of each row in wavelengths at its highest frequency
    with a weight > 0, 0 for a row without any weight; shape ``(n_rows, 2)``."""
    # One channel at a time, so no array of shape (n_rows, n_channels) is built.
    freq = np.abs(observation.freq)
    top = np.zeros(observation.nrow)
    for channel in np.argsort(freq):  # ascending: the highest weighted one wins
        top[(observation.weight[:, :, channel] > 0).any(axis=0)] = freq[channel]
    per_length = (top * OBSERVATION_FREQ_UNIT).to_value(
        1 / OBSERVATION_UVW_UNIT, equivalencies=u.spectral()
    )
    return np.abs(observation.uvw[:, :2]) * per_length[:, None]


def _nyquist_violation(
    observation: Observation, grid: Grid
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Per-row uv in wavelengths, beyond-Nyquist mask, and error message;
    returns None if every weighted row lies within the Nyquist frequency."""
    pixel = grid.spatial.pixel_scales_xy.to_value(u.rad)
    nyquist = 1 / (2 * pixel)
    uv = _uv_in_wavelengths(observation)
    beyond = (uv > nyquist).any(axis=1)
    if not beyond.any():
        return None
    extent = uv[beyond].max(axis=0)
    axis = int(np.argmax(extent / nyquist))
    needed = (1 / (2 * extent[axis]) * u.rad).to_value(u.mas)
    message = (
        f"Longest |{'uv'[axis]}| baseline {extent[axis]:.4g} wavelengths exceeds "
        f"the grid's Nyquist frequency {nyquist[axis]:.4g} wavelengths "
        f"({beyond.sum()} of {observation.nrow} rows); pixel "
        f"{(pixel[axis] * u.rad).to_value(u.mas):.4g} mas, the baseline needs "
        f"{needed:.4g} mas or less, else the NUFFT folds it onto a shorter spacing"
    )
    return uv, beyond, message


def check_nyquist(observation: Observation, grid: Grid) -> None:
    """Raise `ValueError` if a weighted baseline of `observation` lies beyond
    the Nyquist frequency of the pixels of `grid`.

    The NUFFT response is periodic in uv with period 1 / pixel, so a baseline
    beyond the Nyquist frequency 1 / (2 pixel) folds onto a shorter spacing
    and returns a wrong visibility without warning. A row is beyond Nyquist
    when, at its highest frequency with a weight > 0, ``|u| > 1 / (2 dx)`` or
    ``|v| > 1 / (2 dy)`` in wavelengths, with ``dx``, ``dy`` the pixel sizes in
    radians. As in `interferometry_response`, u pairs with the x (RA) pixel
    size and v with the y (Dec) pixel size. Flagged channels and rows carry
    no information and are skipped.
    """
    violation = _nyquist_violation(observation, grid)
    if violation is not None:
        raise ValueError(violation[2])


def drop_beyond_nyquist(observation: Observation, grid: Grid) -> Observation:
    """Remove the rows of `observation` whose weighted baseline lies beyond
    the Nyquist frequency of the pixels of `grid`, see `check_nyquist`.

    Logs a warning with the number of dropped rows and the longest kept
    weighted baseline; raises `ValueError` if every row would be dropped.
    The removed rows are exactly those `check_nyquist` in
    `interferometry_response` rejects.
    """
    violation = _nyquist_violation(observation, grid)
    if violation is None:
        return observation
    uv, beyond, message = violation
    if beyond.all():
        raise ValueError(
            "Dropping the rows beyond the Nyquist frequency would remove all rows "
            f"of the observation. {message}"
        )

    kept_uv = uv[~beyond].max(axis=0)  # flagged rows are 0 here
    logger.warning(
        f"Dropping {beyond.sum()} of {observation.nrow} rows beyond the grid's "
        f"Nyquist frequency; longest kept |u|, |v| is "
        f"{kept_uv[0]:.4g}, {kept_uv[1]:.4g} wavelengths"
    )
    return observation[~beyond]
