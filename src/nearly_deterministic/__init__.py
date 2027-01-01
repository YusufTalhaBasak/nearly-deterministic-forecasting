"""AR processes, Burg's method, the Bayes predictor, and in-context networks and their training."""

from .ar import (
    ARBatch,
    ARConfig,
    ar_autocovariance,
    batch_autocovariance,
    sample_ar_batch,
    sample_ar_coefficients,
)
from .estimators import (
    ESTIMATORS,
    autocorrelation,
    burg,
    least_squares,
    predict_next,
    yule_walker,
)
from .levinson import LevinsonResult, is_minimum_phase, levinson_durbin, step_down, step_up
from .metrics import RiskEstimate, excess_risk, filter_excess_risk

__version__ = "0.1.0"

__all__ = [
    "ESTIMATORS",
    "ARBatch",
    "ARConfig",
    "LevinsonResult",
    "RiskEstimate",
    "__version__",
    "ar_autocovariance",
    "autocorrelation",
    "batch_autocovariance",
    "burg",
    "excess_risk",
    "filter_excess_risk",
    "is_minimum_phase",
    "least_squares",
    "levinson_durbin",
    "predict_next",
    "sample_ar_batch",
    "sample_ar_coefficients",
    "step_down",
    "step_up",
    "yule_walker",
]
