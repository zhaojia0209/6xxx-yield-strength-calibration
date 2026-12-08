"""Published AA6082 age-hardening model, Grohmann et al. (2026).

DOI: 10.1080/13873954.2026.2618478. Equations 4, 7, 9–13, 21 and Tables 6, 8.
Temperature is in degrees Celsius at the interface, and time is in hours.
Phase states are relative fractions in the sense of the source article.
"""

import numpy as np
from scipy.integrate import solve_ivp


PHASES = ("alpha0", "clusters", "GP", "beta_double_prime", "beta_prime",
          "alpha1", "beta", "alpha2")
AVRAMI = np.array([1.04, 0.52, 4.11, 7.20, 0.53, 1.57, 0.54])
ACTIVATION_J_MOL = 1000 * np.array(
    [51.18, 102.96, 109.95, 120.33, 196.89, 103.63, 404.48]
)
LOG_PREFACTOR = np.array([12.92, 23.03, 20.15, 19.43, 29.63, 10.86, 57.56])
IMPINGEMENT = np.array([42.76, 108.05, 1.04, 1.09, 102.23, 14.28, 107.25])
GAS_CONSTANT = 8.31446261815324

SSS = np.array([1 - 1e-5, 0, 0, 0, 0, 0, 0, 0])
STRENGTH_WEIGHTS_MPA = np.array([94.99, 279.61, 127.44])
STRENGTH_EXPONENTS = np.array([1.18, 0.46, 1.58])
INITIAL_STRENGTH_MPA = 63.51


def integrate(temperature_c, time_h, initial_state=SSS, *, rtol=1e-9, atol=1e-12):
    """Return the eight phase states at each requested time."""
    time_h = np.asarray(time_h, dtype=float)
    if time_h.ndim != 1 or not time_h.size or not np.all(np.isfinite(time_h)):
        raise ValueError("Provide a finite, nonempty one-dimensional time grid.")
    if time_h[0] < 0 or np.any(np.diff(time_h) <= 0):
        raise ValueError("Time must be nonnegative and strictly increasing.")
    if not np.isfinite(temperature_c) or temperature_c <= -273.15:
        raise ValueError("Temperature must be finite and above absolute zero.")
    initial_state = np.asarray(initial_state, dtype=float)
    if (initial_state.shape != SSS.shape or not np.all(np.isfinite(initial_state))
            or np.any(initial_state < -atol) or initial_state.sum() >= 1):
        raise ValueError("Expected eight relative fractions with total below one.")
    if time_h[-1] == 0:
        return initial_state[np.newaxis, :].copy()

    prefactors = np.exp(
        LOG_PREFACTOR - ACTIVATION_J_MOL / (GAS_CONSTANT * (temperature_c + 273.15))
    )
    inner_power = (AVRAMI - 1) / AVRAMI
    outer_power = 1 + 1 / IMPINGEMENT

    def phase_rate(_time_s, phases):
        available = phases[:-1]
        # Stable evaluation near x=1 and for tiny trial states of the stiff solver.
        log_x = np.log(np.clip(available, 1e-200, 1 - 1e-15))
        impingement_term = IMPINGEMENT * np.expm1(-log_x / IMPINGEMENT)
        rates = AVRAMI * prefactors * np.exp(
            inner_power * np.log(impingement_term) + outer_power * log_x
        )
        rates[available <= 0] = 0
        return np.r_[0.0, rates] - np.r_[rates, 0.0]

    seconds = 3600 * time_h
    result = solve_ivp(
        phase_rate, (0, seconds[-1]), initial_state, t_eval=seconds,
        method="Radau", rtol=rtol, atol=atol,
    )
    if not result.success:
        raise RuntimeError(result.message)
    phases = result.y.T
    if np.min(phases) < -10 * atol or np.max(
        np.abs(phases.sum(axis=1) - initial_state.sum())
    ) > 1e-8:
        raise RuntimeError("Phase-state conservation or positivity check failed.")
    return np.maximum(phases, 0)


def yield_strength(phases):
    """Convert phase states to 0.2% proof stress in MPa."""
    hardening_fractions = np.asarray(phases)[..., 2:5]
    return INITIAL_STRENGTH_MPA + np.sum(
        STRENGTH_WEIGHTS_MPA * hardening_fractions ** STRENGTH_EXPONENTS, axis=-1
    )
