"""Rayleigh-wave Vs inversion (Step ?-1a skeleton).

Public surface of this subpackage:

  data classes (model.py)
    - LayeredEarthModel
    - PickedDispersionCurve
    - RayleighInversionResult
    - Pseudo2DVsSection

  forward (forward/)
    - RayleighForwardSolver        : ABC
    - ToyForwardSolver             : engine/misfit verification only

  misfit (misfit/)
    - DispersionMisfit             : ABC
    - WeightedL2Misfit             : LSQ-ready, sqrt(W)-weighted residual

  engine (engine/)
    - InversionEngine              : ABC
    - DampedLeastSquaresEngine     : Marquardt-damped Gauss-Newton

  engine (engine/)
    - GridSearchEngine             : derivative-free exhaustive Vs-grid search
      (import from src.inversion.rayleigh.engine.grid_search)

  section (section.py / section_wavelength.py)
    - Pseudo2DSectionBuilder       : per-CMP results -> pseudo-2D section
    - WavelengthDepthSectionBuilder: picked curves -> pseudo-2D section without
                                     any forward solver (wavelength-depth transform)
    - wavelength_depth_profile     : one curve -> (depth, Vs) 1D profile

  picking QC (picking_qc.py)
    - DispersionPickQCResult       : QC result dataclass
    - quality_control_dispersion_pick : dispersion image -> QC'd PickedDispersionCurve
    - nyquist_band_limits          : f -> (c_min(f), c_max(f)) 空間波数有効域

  init model (init_model.py)
    - build_default_init_model     : dispersion curve -> default initial model
"""

from src.inversion.rayleigh.init_model import build_default_init_model
from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    PickedDispersionCurve,
    Pseudo2DVsSection,
    RayleighInversionResult,
)
from src.inversion.rayleigh.picking_qc import (
    DispersionPickQCResult,
    nyquist_band_limits,
    quality_control_dispersion_pick,
)
from src.inversion.rayleigh.section import Pseudo2DSectionBuilder
from src.inversion.rayleigh.section_wavelength import (
    WavelengthDepthSectionBuilder,
    wavelength_depth_profile,
)

__all__ = [
    "LayeredEarthModel",
    "PickedDispersionCurve",
    "RayleighInversionResult",
    "Pseudo2DVsSection",
    "Pseudo2DSectionBuilder",
    "WavelengthDepthSectionBuilder",
    "wavelength_depth_profile",
    "DispersionPickQCResult",
    "quality_control_dispersion_pick",
    "nyquist_band_limits",
    "build_default_init_model",
]