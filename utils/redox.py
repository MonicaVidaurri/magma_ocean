"""
Oxygen partition between the surface-connected melt (as ferric iron) and atmospheric O2.

Kress & Carmichael (1991), eq. 7, relates the ferric-ferrous ratio of a silicate melt to the oxygen fugacity:

    ln(X_Fe2O3 / X_FeO) = a ln(fO2 / 1 bar) + b / T + c + sum_i d_i X_i + e [1 - T0/T - ln(T/T0)]
                          + f P / T + g (T - T0) P / T + h P^2 / T,

with P in Pa and fO2 in bar. The configuration stores ``-b, -c, -d_i, -e, -f, -g, -h`` (the form used to solve for
fO2), so ``ln R = a ln(fO2 / 1 bar) - S`` with ``S`` the sum of the stored terms.

The connected region's excess oxygen sits in FeO1.5: with ``R = X_Fe2O3 / X_FeO`` and ``n_Fe`` moles of iron,
``n_FeO1.5 = 2 R n_Fe / (1 + 2R)`` and its excess oxygen is ``M_O n_Fe R / (1 + 2R)``. Setting fO2 = PO2, the total
fluid oxygen is

    O_total = PO2 A / g + M_O n_Fe R(PO2) / (1 + 2 R(PO2)).

Both terms increase with PO2, so the equation has one root in x = ln PO2, found by Newton's method inside a bracket.
No step forms a small difference of large numbers, so PO2 is smooth in the oxygen inventory however reduced the melt.

The melt temperature is the potential temperature: under a steam atmosphere the magma ocean's thermal boundary layer
is about a kelvin thick, and the connected region only exists while the top of the mantle is liquid.
"""
from collections import namedtuple

import numpy as np
from scipy.special import expit

PASCAL_PER_BAR = 1.0e5
_MAX_ITERATIONS = 200
_LOG_TOLERANCE = 1.0e-12

RedoxState = namedtuple('RedoxState', (
    'pressure_O2',        # Atmospheric O2 pressure (Pa)
    'mass_frac_FeO1_5',   # FeO1.5 mass fraction of the connected region
    'ln_ferric_ratio',    # ln(X_Fe2O3 / X_FeO)
))


def kress_carmichael_offset(temp_melt, pressure, composition, params):
    """
    S in ``ln(X_Fe2O3 / X_FeO) = a ln(fO2 / 1 bar) - S`` (Kress & Carmichael 1991, stored-sign form).

    Parameters
    ----------
    temp_melt : float
        Melt temperature (K).
    pressure : float
        Pressure at the melt surface (Pa).
    composition : ndarray
        Oxide mole fractions from utils.get_comp (index 8 is total iron as FeO).
    params : dict
    """
    kc = params['planet']['oxygen_fugacity']['kress_carmichael_1991']
    temp_ref = kc['temp_ref']
    composition_term = (kc['coeff_Al2O3'] * composition[2] + kc['coeff_FeO'] * composition[8]
                        + kc['coeff_CaO'] * composition[4] + kc['coeff_Na2O'] * composition[5]
                        + kc['coeff_K2O'] * composition[6])
    temperature_term = kc['temp_correction_coeff'] * (1.0 - temp_ref / temp_melt - np.log(temp_melt / temp_ref))
    pressure_term = (kc['press_coeff_1'] * pressure / temp_melt
                     + kc['press_coeff_2'] * (temp_melt - temp_ref) * pressure / temp_melt
                     + kc['press_coeff_3'] * pressure**2 / temp_melt)
    return kc['temp_coeff'] / temp_melt + kc['constant_term'] + composition_term + temperature_term + pressure_term


def solve_redox(temp_melt, pressure, mass_connected, oxygen_total, composition, mass_frac_FeO_total, gravity,
                surface_area, params):
    """
    Partition the fluid oxygen between FeO1.5 in the connected melt region and atmospheric O2.

    Parameters
    ----------
    temp_melt : float
        Melt temperature (K).
    pressure : float
        Pressure at the melt surface (Pa); only enters the small pressure terms of the fO2 relation.
    mass_connected : float
        Mass of the surface-connected melt region (kg).
    oxygen_total : float
        Excess oxygen of the fluid reservoir (kg): FeO1.5 oxygen plus atmospheric O2.
    composition : ndarray
        Oxide mole fractions (utils.get_comp).
    mass_frac_FeO_total : float
        Total iron as FeO, mass fraction.
    gravity, surface_area : float
        (m/s^2), (m^2)
    params : dict

    Returns
    -------
    RedoxState
    """
    constants = params['constants']
    comp      = params['planet']['oxide_composition']
    slope     = params['planet']['oxygen_fugacity']['kress_carmichael_1991']['scaling_a']
    molar_mass_O = constants['molar_mass_O']

    if oxygen_total <= 0.0:
        return RedoxState(0.0, 0.0, -np.inf)
    atmosphere_per_pa = surface_area / gravity                           # kg of O per Pa of O2
    if mass_connected <= 0.0:
        return RedoxState(oxygen_total / atmosphere_per_pa, 0.0, -np.inf)

    moles_iron   = mass_frac_FeO_total * mass_connected / comp['molar_mass_FeO']
    melt_storage = molar_mass_O * moles_iron                             # oxygen held when R -> infinity, times 2
    offset       = kress_carmichael_offset(temp_melt, pressure, composition, params)

    def ln_ratio(log_pressure):
        return slope * (log_pressure - np.log(PASCAL_PER_BAR)) - offset

    def residual(log_pressure):
        # R / (1 + 2R) = 0.5 * expit(ln(2R)); its derivative in ln PO2 is slope * R / (1 + 2R)^2.
        log_twice_ratio = np.log(2.0) + ln_ratio(log_pressure)
        stored_share = expit(log_twice_ratio)                            # 2R / (1 + 2R)
        atmosphere = atmosphere_per_pa * np.exp(log_pressure)
        value = atmosphere + 0.5 * melt_storage * stored_share - oxygen_total
        derivative = atmosphere + 0.5 * melt_storage * slope * stored_share * (1.0 - stored_share)
        return value, derivative

    # Bracket: all oxygen in the atmosphere is an upper bound; the lower bound is far below any physical value.
    upper = np.log(oxygen_total / atmosphere_per_pa)
    lower = upper - 400.0
    log_pressure = upper
    if oxygen_total < 0.5 * melt_storage:
        # Upper bound from the melt alone: R / (1 + 2R) = y, so R = y / (1 - 2y).
        share = oxygen_total / melt_storage
        ln_ratio_melt_only = np.log(share) - np.log1p(-2.0 * share)
        upper = min(upper, (ln_ratio_melt_only + offset) / slope + np.log(PASCAL_PER_BAR))
        log_pressure = upper

    for _ in range(_MAX_ITERATIONS):
        value, derivative = residual(log_pressure)
        if value > 0.0:
            upper = min(upper, log_pressure)
        else:
            lower = max(lower, log_pressure)
        step = value / derivative
        candidate = log_pressure - step
        if not lower < candidate < upper:
            candidate = 0.5 * (lower + upper)
        if abs(candidate - log_pressure) < _LOG_TOLERANCE:
            log_pressure = candidate
            break
        log_pressure = candidate

    log_ratio = ln_ratio(log_pressure)
    stored_share = expit(np.log(2.0) + log_ratio)
    moles_FeO1_5 = moles_iron * stored_share
    return RedoxState(
        pressure_O2=float(np.exp(log_pressure)),
        mass_frac_FeO1_5=moles_FeO1_5 * comp['molar_mass_FeO1_5'] / mass_connected,
        ln_ferric_ratio=float(log_ratio),
    )
