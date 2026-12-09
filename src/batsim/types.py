"""Type aliases for the NumPy arrays used throughout the package."""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
"""Array of floating-point numbers."""

IntArray = npt.NDArray[np.intp]
"""Array of integers used as indices."""

StrArray = npt.NDArray[np.str_]
"""Array of strings."""

DatetimeArray = npt.NDArray[np.datetime64]
"""Array of timestamps."""

BoolArray = npt.NDArray[np.bool_]
"""Array of booleans, such as masks of hours."""
