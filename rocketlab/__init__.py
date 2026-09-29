"""RocketLab - liquid rocket engine simulation & design-optimisation platform.

Layers (bottom-up):
  species / equilibrium / performance / perfmap   thermochemistry (CEA-class Gibbs minimisation)
  nozzle / fluids / cooling / materials           geometry, real-fluid coolant, regenerative cooling
  cycles / detonation                             power cycles (GG..FFSC), rotating detonation combustor
  mass / engine / mission                         integrated engine model + stage figure of merit
  optimize / api / server / cli                   exploration, optimisation, trade studies, UI
"""
from .engine import EngineDesign, EngineResult, evaluate  # noqa: F401
from .mission import StageSpec, stage_performance  # noqa: F401

__version__ = "1.0.0"
