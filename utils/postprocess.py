"""Diagnostics and summary metrics from an integrated solution."""
import numpy as np

from ODEs.combined_ode import STATE_NAMES

# Relative size of the step along the RHS used to differentiate the surface water inventory.
_DIRECTIONAL_STEP = 1.0e-6


def _surface_water(diagnostics):
    return diagnostics['mass_water_vapor'] + diagnostics['mass_water_ocean']


def surface_water_rate(model, t_sec, state, derivatives, state_scales):
    """
    Time derivative of the surface water (vapor + ocean) along the solution, d/dt S(y(t)) = grad S . f(y).

    S is a diagnostic (the dissolved share of the fluid water comes from the melt-vapor equilibrium), so its rate is
    the directional derivative of S along the RHS, taken by a central difference with a step that changes every state
    component by at most `_DIRECTIONAL_STEP` of its scale. The time argument is held fixed: S depends on t only through
    the state.

    Parameters
    ----------
    model : MagmaOceanModel
    t_sec : float
    state, derivatives : ndarray
        State and its RHS at `t_sec` (SI units).
    state_scales : ndarray
        Magnitude of each state component over the run; components with zero scale are not stepped.
    """
    moving = (derivatives != 0.0) & (state_scales > 0.0)
    if not np.any(moving):
        return 0.0
    step = _DIRECTIONAL_STEP * np.min(state_scales[moving] / np.abs(derivatives[moving]))
    ahead = _surface_water(model.evaluate(t_sec, state + step * derivatives)[1])
    behind = _surface_water(model.evaluate(t_sec, state - step * derivatives)[1])
    return (ahead - behind) / (2.0 * step)


def postprocess_magma_ocean(model, t_sec, states):
    """
    Evaluate every diagnostic of the model at each output time.

    The diagnostics come from the same function the integrator used (`MagmaOceanModel.evaluate`), so the reported
    heating, pressures, and melt fractions are exactly those that drove the evolution.

    Parameters
    ----------
    model : MagmaOceanModel
        The model that produced the solution.
    t_sec : ndarray, shape (n,)
        Output times (s).
    states : ndarray, shape (num_states, n)
        State vectors at the output times.

    Returns
    -------
    results : dict
        ``'t'`` (s), ``'Tr'`` (the state array), one array per state name, one array per diagnostic,
        ``'dtemp_mantle_dt'``, ``'surface_water_rate'`` and ``'outgassing_rate'`` (kg/s, see below), and ``'summary'``
        (see `summarize`).

    Notes
    -----
    ``outgassing_rate`` is the water flux from the interior (connected melt and volcanism) to the surface reservoir:
    the growth of the vapor and ocean inventories plus what escape and regassing remove from them,
    ``dS/dt + escape + regassing``. It is built from RHS terms at each output time, not by differencing the output.
    """
    num_steps = states.shape[1]
    results = {'t': np.asarray(t_sec), 'Tr': states}
    for index, name in enumerate(STATE_NAMES):
        results[name] = states[index, :]
    # The mantle reservoir (everything not connected to the surface) is the sealed melt region plus the deep mantle.
    results['mass_water_solid']  = results['mass_water_deep'] + results['mass_water_sealed']
    results['mass_oxygen_solid'] = results['mass_oxygen_deep'] + results['mass_oxygen_sealed']

    state_scales = np.max(np.abs(states), axis=1)
    for step in range(num_steps):
        derivatives, diagnostics = model.evaluate(t_sec[step], states[:, step])
        if step == 0:
            for name in diagnostics:
                results[name] = np.empty(num_steps, dtype=np.float64)
            for name in ('dtemp_mantle_dt', 'surface_water_rate'):
                results[name] = np.empty(num_steps, dtype=np.float64)
        for name, value in diagnostics.items():
            results[name][step] = value
        results['dtemp_mantle_dt'][step] = derivatives[4]
        results['surface_water_rate'][step] = surface_water_rate(model, t_sec[step], states[:, step], derivatives,
                                                                 state_scales)

    results['outgassing_rate'] = (results['surface_water_rate'] + results['water_loss_rate']
                                  + results['regassing_rate'])
    results['summary'] = summarize(model, results)
    return results


# ======================================================================================================================
# Summary metrics
# ======================================================================================================================
def _crossings(t_years, values, threshold):
    """
    Times where `values` crosses `threshold`, interpolated linearly in log time between output points.

    Returns
    -------
    down, up : ndarray
        Times of downward (above -> at or below) and upward (below -> above) crossings, in years.
    """
    above = values > threshold
    changes = np.flatnonzero(above[1:] != above[:-1])
    log_t = np.log(t_years)
    times = np.empty(changes.size)
    for k, i in enumerate(changes):
        v0, v1 = values[i], values[i + 1]
        fraction = (threshold - v0) / (v1 - v0) if v1 != v0 else 0.0
        times[k] = np.exp(log_t[i] + fraction * (log_t[i + 1] - log_t[i]))
    going_down = above[changes]
    return times[going_down], times[~going_down]


def _first_drop(t_years, values, threshold):
    """First time `values` falls to or below `threshold` (log-time interpolated); 0 if it starts there; NaN if never."""
    if values[0] <= threshold:
        return float(t_years[0])
    down, _ = _crossings(t_years, values, threshold)
    return float(down[0]) if down.size else float('nan')


def _first_rise(t_years, values, threshold):
    """First time `values` rises to or above `threshold` (log-time interpolated), or NaN."""
    return _first_drop(t_years, -values, -threshold)


def _last_above(t_years, values, threshold):
    """Last time `values` is above `threshold`: the last downward crossing, the end if still above, or NaN."""
    if values[-1] > threshold:
        return float(t_years[-1])
    down, _ = _crossings(t_years, values, threshold)
    return float(down[-1]) if down.size else float('nan')


def _cumulative(t_sec, rate):
    """Time integral of `rate` (trapezoid on the output times, which include every solver step)."""
    return float(np.sum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t_sec)))


def summarize(model, results):
    """
    Scalar metrics describing the timing and amount of outgassing, used to compare runs (e.g., tides on vs off).

    Times are in years and are NaN when the event never happens within the run. Threshold crossings are interpolated
    in log time between output points.

    - "Magma ocean" means the liquid-top regime: liquid weight b > 0.5 (the melt fraction at the base of the lid is above
      the rheological transition). Later returns to b > 0.5 (lid overturn by tidal or radiogenic reheating) are counted
      as episodes.
    - "Liquid layer" is the older criterion: a surface layer whose melt fraction exceeds the rheological transition on
      the adiabat (ignores the lid).
    - "Bulk melt below critical" is the pre-2026-09 model's magma-ocean end criterion.
    - Cumulative fluxes are time integrals of the rates over the run.
    """
    props          = model.planet
    seconds_per_yr = model.params['constants']['seconds_per_year']
    t_sec          = results['t']
    t_years        = t_sec / seconds_per_yr

    liquid_weight  = results['liquid_weight']
    liquid_layer   = props.radius - results['radius_rheological']       # Thickness of the liquid layer (m)
    water_total    = results['mass_water_solid'] + results['mass_water_fluid']
    water_surface  = results['mass_water_vapor'] + results['mass_water_ocean']
    water_initial  = water_total[0]
    water_lost     = water_initial - water_total

    def water_loss_time(fraction):
        if water_initial <= 0.0:
            return float('nan')
        return _first_rise(t_years, water_lost / water_initial, fraction)

    _, magma_ocean_returns = _crossings(t_years, liquid_weight, 0.5)
    peak_index = int(np.argmax(water_surface))

    # Water stored in the mantle reservoir reaches the surface late, through volcanism. Time for that reservoir to fall
    # to half of its peak.
    water_solid      = results['mass_water_solid']
    solid_peak_index = int(np.argmax(water_solid))
    after_peak       = slice(solid_peak_index, None)
    solid_half_time  = _first_drop(t_years[after_peak], water_solid[after_peak], 0.5 * water_solid[solid_peak_index])

    return {
        'end_time_years': float(t_years[-1]),
        # --- Magma ocean ---
        'time_magma_ocean_end_years': _first_drop(t_years, liquid_weight, 0.5),
        'time_magma_ocean_last_years': _last_above(t_years, liquid_weight, 0.5),
        'magma_ocean_returns': int(magma_ocean_returns.size),
        'magma_ocean_at_end': bool(liquid_weight[-1] > 0.5),
        'time_bulk_melt_below_critical_years': _first_drop(t_years, results['meltfrac'],
                                                           model.critical_melt_fraction),
        'time_liquid_layer_first_end_years': _first_drop(t_years, liquid_layer, 0.0),
        'time_liquid_layer_last_years': _last_above(t_years, liquid_layer, 0.0),
        'liquid_layer_at_end': bool(liquid_layer[-1] > 0.0),
        'time_melt_first_gone_years': _first_drop(t_years, results['mass_melt'], 0.0),
        'melt_at_end': bool(results['mass_melt'][-1] > 0.0),
        # --- Water ---
        'peak_surface_water_kg': float(water_surface[peak_index]),
        'time_peak_surface_water_years': float(t_years[peak_index]),
        'time_water_lost_50pct_years': water_loss_time(0.5),
        'time_water_lost_90pct_years': water_loss_time(0.9),
        'water_lost_fraction_final': float(water_lost[-1] / water_initial) if water_initial > 0.0 else float('nan'),
        'peak_solid_water_kg': float(water_solid[solid_peak_index]),
        'time_solid_water_half_degassed_years': solid_half_time,
        'water_solid_final_kg': float(water_solid[-1]),
        'water_surface_final_kg': float(water_surface[-1]),
        'water_escaped_kg': float(water_lost[-1]),
        'water_volcanic_degassed_kg': _cumulative(t_sec, results['degassing_rate']),
        'water_regassed_kg': _cumulative(t_sec, results['regassing_rate']),
        'water_outgassed_kg': _cumulative(t_sec, results['outgassing_rate']),
        'volcanic_melt_kg': _cumulative(t_sec, results['volcanic_melt_rate']),
        # --- Atmosphere ---
        'PO2_final_pa': float(results['PO2'][-1]),
        'PO2_max_pa': float(np.max(results['PO2'])),
        'Patm_final_pa': float(results['Patm'][-1]),
        # --- Interior and orbit ---
        'temp_mantle_final_k': float(results['temp_mantle'][-1]),
        'temp_mantle_max_after_magma_ocean_k': float(np.max(results['temp_mantle'][liquid_weight <= 0.5]))
        if np.any(liquid_weight <= 0.5) else float('nan'),
        'meltfrac_final': float(results['meltfrac'][-1]),
        'lid_thickness_final_m': float(results['lid_thickness'][-1]),
        'heat_flux_final_w_m2': float(results['heat_flux'][-1]),
        'eccentricity_final': float(results['eccentricity'][-1]),
        'tidal_heating_max_w': float(np.max(results['Q_tid'])),
        'tidal_heat_total_j': _cumulative(t_sec, results['Q_tid']),
        'radiogenic_heat_total_j': _cumulative(t_sec, results['Q_rad']),
    }
