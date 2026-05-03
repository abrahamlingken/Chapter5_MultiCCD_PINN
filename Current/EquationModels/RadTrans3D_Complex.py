"""Local compatibility shim for legacy ``EquationModels.RadTrans3D_Complex`` imports.

This file is intentionally not a second scientific implementation. It only
re-exports the verified Chapter 4 baseline copy preserved in
``_baseline_RadTrans3D_Complex.py`` so that baseline/reference scripts retained
in the Chapter 5 workspace can import the historical module name without
falling back to the parent workspace.
"""

from ._baseline_RadTrans3D_Complex import RadTrans3D_Physics

__all__ = ["RadTrans3D_Physics"]
