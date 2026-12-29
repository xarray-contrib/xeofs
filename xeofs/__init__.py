"""Comprehensive EOF analysis in Python with xarray.

If you use xeofs in scientific work, cite Rieger & Levang (2024),
*xeofs: Comprehensive EOF analysis in Python with xarray*,
https://doi.org/10.21105/joss.06060. Call ``xeofs.cite()`` for BibTeX.
"""

from xeofs import cross, multi, single, validation
from xeofs._citation import cite
from xeofs._version import __version__
from xeofs.rotator_factory import RotatorFactory

__all__ = [
    "RotatorFactory",
    "__version__",
    "cite",
    "cross",
    "multi",
    "single",
    "validation",
]
