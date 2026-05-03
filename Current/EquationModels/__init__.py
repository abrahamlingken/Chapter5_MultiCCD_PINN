# New file for: Chapter5_MultiCCD_PINN scaffold
"""Physics modules for Chapter 5 thermal forward work."""

from .RadTrans3D_Complex import RadTrans3D_Physics
from .RadTrans3D_ThermalSingleBand import RadTrans3D_ThermalSingleBandPhysics

__all__ = ["RadTrans3D_Physics", "RadTrans3D_ThermalSingleBandPhysics"]
