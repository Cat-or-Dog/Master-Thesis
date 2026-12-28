from pathlib import Path
import sys
import numpy as np
import pandas as pd

CODE_DIR = Path(
    r"G:\Master_Thesis_Python\geoadditive_ns_python"
)

sys.path.insert(0, str(CODE_DIR))

from geoadditive_laplace import (
    GeoadditiveModel,
    Spatial,
    Priors,
    VariancePrior,
    run_nested,
    export_inla,
)