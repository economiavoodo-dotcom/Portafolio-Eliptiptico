from .returns import close_matrix, calculate_returns
from .moments import estimate_moments
from .quadratic_forms import matrix_rank, quadratic_form, quadratic_form_summary, simulate_quadratic_form
from .estimation import (
    EllipticalEstimate, estimate, estimate_normal, estimate_student_t,
    estimate_ledoit_wolf, estimate_oas, estimate_tyler,
    matrix_variate_location_mle, matrix_variate_common_location_mle,
    matrix_variate_scatter_mle,
)

__all__ = [
    "close_matrix", "calculate_returns", "estimate_moments", "matrix_rank",
    "quadratic_form", "quadratic_form_summary", "simulate_quadratic_form",
    "EllipticalEstimate", "estimate", "estimate_normal", "estimate_student_t",
    "estimate_ledoit_wolf", "estimate_oas", "estimate_tyler",
    "matrix_variate_location_mle", "matrix_variate_common_location_mle",
    "matrix_variate_scatter_mle",
]
from .hypothesis_testing import (
    TestResult, hotelling_one_sample, correlation_test, partial_correlation_test,
    multiple_correlation_test, covariance_proportionality_statistic,
    block_independence_statistic, equality_of_means, equality_of_covariances,
    equality_of_means_and_covariances,
)

__all__ += [
    "TestResult", "hotelling_one_sample", "correlation_test",
    "partial_correlation_test", "multiple_correlation_test",
    "covariance_proportionality_statistic", "block_independence_statistic",
    "equality_of_means", "equality_of_covariances",
    "equality_of_means_and_covariances",
]
from .linear_models import (
    MultivariateRegressionFit, MultivariateHypothesisResult,
    fit_multivariate_regression, unbiased_scatter, mle_scatter_from_radial_mode,
    test_regression_coefficients, conditional_matrix_mean,
    MultivariateRegressionDiagnostics, OutOfSampleRegressionResult,
    predict_multivariate_regression, diagnose_multivariate_regression,
    evaluate_multivariate_regression_oos,
    conditional_matrix_covariance_multiplier, random_effects_posterior,
)

__all__ += [
    "MultivariateRegressionFit", "MultivariateHypothesisResult",
    "fit_multivariate_regression", "unbiased_scatter", "mle_scatter_from_radial_mode",
    "test_regression_coefficients", "conditional_matrix_mean",
    "MultivariateRegressionDiagnostics", "OutOfSampleRegressionResult",
    "predict_multivariate_regression", "diagnose_multivariate_regression",
    "evaluate_multivariate_regression_oos",
    "conditional_matrix_covariance_multiplier", "random_effects_posterior",
]
