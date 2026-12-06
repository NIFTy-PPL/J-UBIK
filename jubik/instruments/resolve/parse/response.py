from dataclasses import dataclass
from typing import Optional, Union

import astropy.units as u

from ....parse.parsing_base import StaticTyped

FINUFFT_KEYS = ["finufft"]
CUFINUFFT_KEYS = ["cufinufft"]
DUCC_KEYS = ["ducc", "ducc0"]

EPSILON_KEY = "epsilon"

BACKEND_KEY = "backend"
DO_WGRIDDING_KEY = "do_wgridding"
NTHREADS_KEY = "nthreads"
VERBOSITY_KEY = "verbosity"
GPU_MAXBATCHSIZE_KEY = "gpu_maxbatchsize"
UPSAMPFAC_KEY = "upsampfac"
DTYPE_KEY = "dtype"


@dataclass
class Ducc0Settings(StaticTyped):
    epsilon: float
    do_wgridding: bool
    nthreads: int
    verbosity: int

    @classmethod
    def from_yaml_dict(cls, yaml_dict: dict):
        f"""Read ducc0 settings from yaml_dict.

        Parameters
        ----------
        {EPSILON_KEY}: float
        {DO_WGRIDDING_KEY}: bool
        {NTHREADS_KEY}: int
        {VERBOSITY_KEY}: bool
        """
        epsilon = yaml_dict[EPSILON_KEY]
        do_wgridding = yaml_dict[DO_WGRIDDING_KEY]
        nthreads = yaml_dict[NTHREADS_KEY]
        verbosity = yaml_dict[VERBOSITY_KEY]
        return Ducc0Settings(
            epsilon=epsilon,
            do_wgridding=do_wgridding,
            nthreads=nthreads,
            verbosity=verbosity,
        )


@dataclass
class FinufftSettings(StaticTyped):
    """Settings of the radio response through jax-finufft.

    Parameters
    ----------
    epsilon : float
        Requested relative accuracy of the transform. Required.
    upsampfac : float, optional
        Ratio of FINUFFT's fine grid to the image grid, on CPU and GPU. None
        (default) keeps what jax-finufft < 1.4 chose: 2.0 for epsilon <= 1e-9,
        else 1.25, and 2.0 on the GPU. With jax-finufft >= 1.4 (FINUFFT 2.6),
        0 lets FINUFFT choose by the number of visibilities, so a subset of
        the data no longer gives the same rows as the full set.
    """

    epsilon: float
    upsampfac: Optional[float] = None

    @classmethod
    def from_yaml_dict(cls, yaml_dict: dict):
        f"""Read finufft settings from yaml_dict.

        Parameters
        ----------
        {EPSILON_KEY}: float
        {UPSAMPFAC_KEY}: float, optional
        """
        upsampfac = yaml_dict.get(UPSAMPFAC_KEY)
        return FinufftSettings(
            epsilon=yaml_dict[EPSILON_KEY],
            upsampfac=None if upsampfac is None else float(upsampfac),
        )


@dataclass
class CufinufftSettings(StaticTyped):
    """Settings of the radio response through persistent cufinufft plans.

    Plans and point sorts are built lazily during lowering, once per transform
    type, sign and batch size, then reused inside the likelihood. GPU only
    (see ``instruments.resolve.cufinufft``).

    Parameters
    ----------
    epsilon : float
        Requested relative accuracy of the transform. Required.
    gpu_maxbatchsize : int
        How many transforms cufinufft processes together in one pass over the
        fine grid. 0 lets the library choose (``min(n_trans, 8)``); 1 keeps the
        workspace at one fine grid, saving memory at some cost in speed.
    upsampfac : float
        Ratio of the internal fine FFT grid to the image grid, per dimension.
        2.0 is the default; 1.25 needs less plan time and memory but a wider
        kernel.
    dtype : str, optional
        "complex128" (default) matches the finufft backend; "complex64"
        halves GPU memory and traffic of the transform.
    """

    epsilon: float
    gpu_maxbatchsize: int
    upsampfac: float
    dtype: str = "complex128"

    @classmethod
    def from_yaml_dict(cls, yaml_dict: dict):
        f"""Read cufinufft settings from yaml_dict.

        Parameters
        ----------
        {EPSILON_KEY}: float
        {GPU_MAXBATCHSIZE_KEY}: int, optional
            Grids held per plan; 0 (default) is cufinufft's heuristic
            ``min(n_trans, 8)``, 1 keeps every plan at one grid of memory.
        {UPSAMPFAC_KEY}: float, optional
            Oversampling factor of the fine grid, default 2.0.
        {DTYPE_KEY}: str, optional
            Complex precision of the transform, "complex64" or "complex128".
            complex64 halves GPU memory and traffic of the transform;
            complex128 is the default and matches the finufft backend.
        """
        allowed_dtypes = ("complex64", "complex128")
        dtype = yaml_dict.get(DTYPE_KEY, "complex128")
        if dtype not in allowed_dtypes:
            raise ValueError(
                f"{DTYPE_KEY} must be one of {allowed_dtypes}, not {dtype!r}"
            )
        return CufinufftSettings(
            epsilon=float(yaml_dict[EPSILON_KEY]),
            gpu_maxbatchsize=int(yaml_dict.get(GPU_MAXBATCHSIZE_KEY, 0)),
            upsampfac=float(yaml_dict.get(UPSAMPFAC_KEY, 2.0)),
            dtype=dtype,
        )


def yaml_to_response_settings(
    response_dict: dict,
) -> Union[Ducc0Settings, FinufftSettings, CufinufftSettings]:
    f"""Read the yaml file in order to parse to Backend settings.
    These can be `Ducc0Settings`, `FinufftSettings` or `CufinufftSettings`.

    Parameters
    ----------
    {BACKEND_KEY}: str ({FINUFFT_KEYS}, {CUFINUFFT_KEYS} or {DUCC_KEYS}).

    Note
    ----
    All other parameters can be seen in `FinufftSettings`, `CufinufftSettings`
    or `Ducc0Settings`.
    """

    backend = response_dict[BACKEND_KEY]

    if backend in FINUFFT_KEYS:
        return FinufftSettings.from_yaml_dict(response_dict)

    elif backend in CUFINUFFT_KEYS:
        return CufinufftSettings.from_yaml_dict(response_dict)

    elif backend in DUCC_KEYS:
        return Ducc0Settings.from_yaml_dict(response_dict)

    raise ValueError(
        f"Supplied {backend}. Supply one of {FINUFFT_KEYS}, {CUFINUFFT_KEYS} or {DUCC_KEYS}"
    )
