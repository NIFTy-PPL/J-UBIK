# SPDX-License-Identifier: BSD-2-Clause
# Authors: Vincent Eberle, Matteo Guardiani, Margret Westerkamp
# Copyright(C) 2024 Max-Planck-Society

# %

import sys
import warnings

# TODO: after 2027-03-01 raise requires-python to ">=3.12" in pyproject.toml,
# drop the python_version markers on jax-finufft (!364) and delete this.
if sys.version_info < (3, 12):
    warnings.warn(
        "J-UBIK will require Python >= 3.12 from 2027-03-01; this is Python "
        f"{sys.version_info.major}.{sys.version_info.minor}. Please upgrade. "
        "Older Pythons are also limited to jax < 0.11 and jax-finufft < 1.4.",
        # FutureWarning, not DeprecationWarning: scripts do not show the latter
        FutureWarning,
        stacklevel=2,
    )

from .version import __version__
from . import enforce_float64
from .utils import (
    save_to_pickle,
    load_from_pickle,
    get_config,
    save_to_yaml,
    copy_config,
    create_output_directory,
    coord_center,
    get_stats,
    clear_jax_compilation_cache,
)
from .plot import (
    plot_result,
    plot_healpix_result,
    plot_histograms,
    to_rgb_bands,
    plot_sample_averaged_log_2d_histogram,
    plot_rgb,
    plot_rgb_grid,
)
from .sugar_plot import (
    plot_pspec,
    plot_sample_and_stats,
    plot_sample_and_stats,
    plot_erosita_priors,
    plot_2d_gt_vs_rec_histogram,
    plot_noise_weighted_residuals,
    plot_uncertainty_weighted_residuals,
)

from .instruments.erosita.erosita_observation import ErositaObservation
from .instruments.chandra.chandra_observation import ChandraObservationInformation
from .instruments.chandra.chandra_psf import (
    get_radec_from_xy,
    get_psfpatches,
    get_synth_pointsource,
)
from .instruments.erosita.erosita_psf import eROSITA_PSF
from .instruments.chandra.chandra_data import (
    generate_chandra_data,
    create_chandra_data_from_config,
)
from .instruments.chandra.chandra_response import build_chandra_response_from_config
from .instruments.chandra.chandra_likelihood import (
    generate_chandra_likelihood_from_config,
)
from .sky_model.multifrequency.spectral_product_mf_sky import (
    SpectralProductSky,
    build_flat_reference_spectral_sky,
    build_simple_spectral_sky,
    build_simple_spectral_sky_from_grid,
)
from .sky_model.multifrequency.spectral_product_mf_point_sources import (
    MultiFrequencyInvGammaSky,
    build_mf_invgamma_sky,
)
from .sky_model.movable_point_sources import MovablePointSources, build_movable_point_sources
from .sky_model.stokes_adder import StokesAdder
from .sky_models import SkyModel, MappedModel, GeneralModel, _apply_slope
from .response import build_exposure_function, build_readout_function
from .instruments.erosita.erosita_response import (
    build_callable_from_exposure_file,
    build_erosita_psf,
    build_erosita_response_from_config,
    load_erosita_response,
    build_psf_from_config,
)
from .instruments.erosita.erosita_likelihood import (
    generate_erosita_likelihood,
    generate_erosita_likelihood_from_config,
)
from .instruments.erosita.erosita_data import (
    generate_erosita_data_from_config,
    create_erosita_data_from_config,
    mask_erosita_data_from_disk,
)
from .instruments.erosita.erosita_psf import eROSITA_PSF
from .instruments.jwst.jwst_response import build_jwst_response
from .grid import Grid
from .sht import get_healpix_sht

from .color import Color
from .sky_filter import FilterWeights, SkyFilter

from .data import (
    create_mock_data,
    load_masked_data_from_config,
    load_mock_position_from_config,
    Domain,
)
from .likelihood import get_n_constrained_dof
from .diagnostics import calculate_nwr, calculate_uwr
from .profiling import (profile_model, profile_tree, ProfileRow,
                        ProfileReport, ProfilingCallback)
from .convolve import linpatch_convolve, convolve, slice_patches
from .minimization_parser import MinimizationParser
from .hashcollector import save_local_packages_hashes_to_txt
from .fits_saver import *
