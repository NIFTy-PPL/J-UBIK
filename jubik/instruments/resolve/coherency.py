"""The sky coherency: model visibilities that say which correlation they hold.

The two feeds of an antenna, R and L or X and Y, give four correlation
products per baseline, the entries of the coherency matrix
`[[RR, RL], [LR, LL]]` or `[[XX, XY], [YX, YY]]`. Data store some of them in
some order. `interferometry_response` predicts them, and `DICalibration`
applies the Jones matrices to them, so both need to know which entry of the
first axis holds which correlation. A `SkyCoherency` carries these labels.
"""

from collections.abc import Callable, Sequence

import nifty.re as jft
from jax import Array

from ...polarization import PolarizationCode
from .data.observation import Observation


class SkyCoherency(jft.Model):
    """Model visibilities of the sky, before any antenna effect.

    A model to shape `(n_pol, n_row, n_frequency)`. Entry `k` of the first
    axis holds the correlation `polarization_labels[k]`, e.g. `("RR", "LL",
    "RL", "LR")`, the same labels as `Observation.polarization_labels`. Any
    order works: the labels say which entry is which. A tuple of labels
    stands in for a polarization type that resolve does not have yet, see
    issue #194.

    `interferometry_response` returns one. A model computed elsewhere, e.g. a
    model column in the order of the coherency matrix, is wrapped with its
    labels:

    >>> sky = SkyCoherency(
    ...     lambda x: model_column, domain={}, init=lambda key: {},
    ...     polarization_labels=("RR", "RL", "LR", "LL"),
    ... )

    Raises
    ------
    TypeError
        If `polarization_labels` is a string, not a sequence of labels.
    ValueError
        If the target does not have three axes, a label is unknown or appears
        twice, or the number of labels is not the length of the first axis.
    """

    def __init__(
        self,
        call: Callable[[dict[str, Array]], Array] | None = None,
        *,
        polarization_labels: Sequence[str],
        **kwargs,
    ):
        super().__init__(call, **kwargs)
        if isinstance(polarization_labels, str):  # "RR" would become ("R", "R")
            raise TypeError(
                f"polarization_labels is a tuple of labels, e.g. ({polarization_labels!r},), "
                f"got the string {polarization_labels!r}"
            )
        self.polarization_labels = tuple(polarization_labels)
        shape = self.target.shape
        if len(shape) != 3:
            raise ValueError(
                f"a sky coherency is (n_pol, n_row, n_frequency), got {shape}"
            )
        unknown = [p for p in self.polarization_labels if p not in PolarizationCode.__members__]
        if unknown:
            raise ValueError(
                f"unknown polarization labels {unknown}, known are "
                f"{list(PolarizationCode.__members__)}"
            )
        if len(set(self.polarization_labels)) != len(self.polarization_labels):
            raise ValueError(f"a label appears twice in {self.polarization_labels}")
        if shape[0] != len(self.polarization_labels):
            raise ValueError(
                f"{len(self.polarization_labels)} polarization labels "
                f"{self.polarization_labels} for a first axis of {shape[0]}"
            )


def correlation_indices(
    sky: SkyCoherency, observation: Observation
) -> dict[tuple[str, str], int]:
    """The index along the first axis of `sky` of each correlation of the
    data's feeds.

    A correlation is the product of feed `a` of the first antenna and feed
    `b` of the second. With the data `("RR", "LL")` and a sky in the order of
    the coherency matrix, `("RR", "RL", "LR", "LL")`, this is
    `{("R", "R"): 0, ("R", "L"): 1, ("L", "R"): 2, ("L", "L"): 3}`. The same
    sky on the data `("RR",)` gives `{("R", "R"): 0}`: correlations of feeds
    the data do not have are not read.

    Raises
    ------
    ValueError
        If the data are Stokes, not correlations of feeds, the sky and the
        data have different feeds (e.g. X and Y against
        R and L), a correlation of the data is missing from the sky, or the
        rows and channels of the sky differ from those of the data.
    """
    labels, sky_labels = observation.polarization_labels, sky.polarization_labels
    data_feeds = feeds(labels)  # Stokes data have no feeds and raise here
    try:
        feeds(labels + sky_labels)  # one feed basis for both
    except ValueError:
        raise ValueError(
            f"the sky coherency {sky_labels} and the data {labels} have different feeds"
        ) from None
    missing = sorted(set(labels) - set(sky_labels))
    if missing:
        raise ValueError(f"the sky coherency {sky_labels} misses {missing} of the data")
    if tuple(sky.target.shape[1:]) != observation.vis.shape[1:]:
        raise ValueError(
            f"sky coherency {sky.target.shape}, data {observation.vis.shape}: "
            "the rows and channels differ"
        )
    return {
        (label[0], label[-1]): index
        for index, label in enumerate(sky_labels)
        if label[0] in data_feeds and label[-1] in data_feeds
    }


def feeds(labels: Sequence[str]) -> tuple[str, ...]:
    """The feeds of the products `labels`, in Jones order.

    Raises
    ------
    ValueError
        If the labels are not products of one feed basis, e.g. Stokes Q.
    """
    for basis in ("I", "RL", "XY"):  # Stokes I is the product "II" of the feed "I"
        if all(set(label) <= set(basis) for label in labels):
            return tuple(f for f in basis if any(f in label for label in labels))
    raise ValueError(f"no feeds for the polarizations {labels}")
