"""Tests for the lid, volcanism, escape, and redox physics."""
import copy

import numpy as np
import pytest

from utils.get_comp import get_comp
from utils.get_loss import get_loss
from utils.redox import solve_redox

SECONDS_PER_YEAR = 3.15576e7


def _solid_state(model, temp_mantle=1800.0, lid_depth=5.0e4):
    """A post-magma-ocean state: solid-like mantle under a lid, near-synchronous spin."""
    state = model.initial_state()
    state[4] = temp_mantle
    state[9] = lid_depth
    state[3] = model.evaluate(3.15e16, state)[1]['orbital_freq']
    return state


# ======================================================================================================================
# Energy and lid
# ======================================================================================================================
@pytest.mark.parametrize('temp_mantle, lid_depth', [(3000.0, 0.0), (1800.0, 0.0), (1800.0, 5.0e4), (1650.0, 1.2e5)])
def test_mantle_energy_budget(trappist_model, temp_mantle, lid_depth):
    """C dT/dt = Q_rad + Q_tid - A q_mantle - Q_volcanic, in every regime."""
    state = _solid_state(trappist_model, temp_mantle, lid_depth)
    dstate_dt, diag = trappist_model.evaluate(3.15e16, state)
    area = 4.0 * np.pi * trappist_model.planet.radius**2
    sources = diag['Q_rad'] + diag['Q_tid'] - area * diag['mantle_heat_flux'] - diag['Q_volcanic']
    assert np.isclose(diag['heat_capacity'] * dstate_dt[4], sources, rtol=1e-9, atol=1e-12 * abs(diag['Q_rad']))


def test_lid_grows_when_surface_loses_more_than_base_receives(trappist_model):
    """A thin lid on a cool mantle thickens, and the mantle then loses less than the surface radiates."""
    state = _solid_state(trappist_model, 1550.0, 1.0e3)
    dstate_dt, diag = trappist_model.evaluate(3.15e16, state)
    assert diag['liquid_weight'] < 0.1
    assert dstate_dt[9] > 0.0
    assert diag['mantle_heat_flux'] < diag['heat_flux']


@pytest.mark.parametrize('temp_mantle', [1550.0, 1700.0, 1900.0])
def test_rhs_continuous_in_lid_thickness(trappist_model, temp_mantle):
    """No switches in the lid: the RHS varies smoothly from no lid to a thick one, through the 1 m thinning taper."""
    state = _solid_state(trappist_model, temp_mantle, 0.0)
    depths = np.concatenate(([0.0], np.geomspace(1e-4, 2.0e4, 1500)))
    rates = []
    for depth in depths:
        state[9] = depth
        rates.append(trappist_model.rhs(3.15e16, state)[4])
    rates = np.array(rates)
    assert np.all(np.isfinite(rates))
    assert np.max(np.abs(np.diff(rates))) < 0.05 * np.ptp(rates) + 1e-6 * np.max(np.abs(rates))


def test_magma_ocean_is_connected_and_does_not_erupt(trappist_model):
    """While the top of the mantle is liquid the melt exchanges directly with the atmosphere; volcanism is off."""
    state = trappist_model.initial_state()
    diag = trappist_model.evaluate(3.15e7, state)[1]
    assert diag['connection_weight'] > 0.999
    assert diag['degassing_rate'] <= 1e-3 * abs(diag['water_to_solid_rate'])


@pytest.mark.parametrize('temp_mantle, lid_depth', [(3000.0, 0.0), (1681.0, 100.0), (1800.0, 5.0e4)])
def test_exchange_conserves_water_and_oxygen(trappist_model, temp_mantle, lid_depth):
    """The connected, sealed, and deep reservoirs only lose water and oxygen to escape."""
    state = _solid_state(trappist_model, temp_mantle, lid_depth)
    # Give the sealed melt a contrast with the deep mantle, as after a long thermostat stage.
    state[10] *= 3.0
    state[11] *= 0.01
    dstate_dt, diag = trappist_model.evaluate(3.15e16, state)
    c = trappist_model.params['constants']
    water_rate = dstate_dt[5] + dstate_dt[6] + dstate_dt[10]
    oxygen_rate = dstate_dt[7] + dstate_dt[8] + dstate_dt[11]
    oxygen_from_water = diag['water_loss_rate'] * c['molar_mass_O'] / c['molar_mass_H2O']
    scale = max(abs(dstate_dt[5]), abs(dstate_dt[6]), abs(dstate_dt[10]), diag['water_loss_rate'], 1.0)
    assert np.isclose(water_rate, -diag['water_loss_rate'], rtol=0.0, atol=1e-9 * scale)
    scale = max(abs(dstate_dt[7]), abs(dstate_dt[8]), abs(dstate_dt[11]), diag['oxygen_loss_rate'], 1.0)
    assert np.isclose(oxygen_rate, oxygen_from_water - diag['oxygen_loss_rate'], rtol=0.0, atol=1e-9 * scale)


def test_sealed_melt_exchange_is_smooth_in_lid_thickness(trappist_model):
    """Near a lid in balance, the sealed-melt oxygen rate varies smoothly over lid offsets of a few tolerances."""
    state = _solid_state(trappist_model, 1681.0, 100.0)
    offsets = np.linspace(-1e-2, 1e-2, 41)
    rates = []
    for offset in offsets:
        shifted = state.copy()
        shifted[9] += offset
        rates.append(trappist_model.rhs(3.15e16, shifted)[11])
    curvature = np.abs(np.diff(rates, 2))
    assert np.max(curvature) < 0.05 * np.ptp(rates) + 1e-9 * np.max(np.abs(rates))


@pytest.mark.parametrize('temp_mantle, lid_depth', [(1681.0, 100.0), (1800.0, 5.0e4)])
def test_fluid_water_deficit_is_repaid_like_a_surplus(trappist_model, temp_mantle, lid_depth):
    """The fluid-water RHS is odd about its zero-inventory value: an overshoot below zero does not sit in a dead zone."""
    state = _solid_state(trappist_model, temp_mantle, lid_depth)
    rate = {}
    for water in (-1.0e13, 0.0, 1.0e13):
        shifted = state.copy()
        shifted[6] = water
        rate[water] = trappist_model.rhs(3.15e16, shifted)[6]
    drain = rate[0.0] - rate[1.0e13]
    repay = rate[-1.0e13] - rate[0.0]
    assert drain > 0.0
    assert np.isclose(repay, drain, rtol=0.05)


# ======================================================================================================================
# Water cycle
# ======================================================================================================================
def test_regassing_needs_mobile_lid_and_ocean(trappist_params):
    from ODEs.combined_ode import MagmaOceanModel
    params = copy.deepcopy(trappist_params)
    stagnant = MagmaOceanModel(params)
    params = copy.deepcopy(params)
    params['planet']['convection']['tectonic_mode'] = 'mobile_lid'
    mobile = MagmaOceanModel(params)

    state = _solid_state(mobile, 1650.0, 8.0e4)
    diag_mobile = mobile.evaluate(3.15e16, state)[1]
    diag_stagnant = stagnant.evaluate(3.15e16, state)[1]
    assert diag_stagnant['regassing_rate'] == 0.0
    if diag_mobile['pressure_ocean'] > 0.0:
        assert diag_mobile['regassing_rate'] > 0.0

    dry = state.copy()
    dry[6] = 0.0
    assert mobile.evaluate(3.15e16, dry)[1]['regassing_rate'] == 0.0


# ======================================================================================================================
# Escape
# ======================================================================================================================
def _escape(params, pressure_H2O, pressure_O2=0.0, temp_surface=300.0):
    planet = params['planet']
    star_lum = 3.828e26 * 1e-3
    return get_loss(1e7 * SECONDS_PER_YEAR, star_lum, pressure_O2, pressure_H2O, 0.03 * 1.496e11,
                    planet['mass_planet_relative'] * 5.972e24, planet['radius_planet_relative'] * 6.371e6,
                    temp_surface, params)


def test_escape_is_softmin_of_limits(trappist_params):
    escape = _escape(trappist_params, 1.0e5, 1.0e4)
    assert escape.flux_H <= min(escape.flux_H_energy_limited, escape.flux_H_diffusion_limited) * (1 + 1e-12)
    assert escape.flux_H >= 2.0**-0.25 * min(escape.flux_H_energy_limited, escape.flux_H_diffusion_limited)


def test_cold_trap_throttles_escape_under_noncondensable_gas(trappist_params):
    """Adding O2 to a cold, wet atmosphere dilutes the trapped water and cuts the diffusion-limited flux."""
    wet = _escape(trappist_params, 1.0e5, 0.0)
    diluted = _escape(trappist_params, 1.0e5, 1.0e6)
    assert diluted.mixing_ratio_cold_trap < wet.mixing_ratio_cold_trap
    assert diluted.flux_H < wet.flux_H
    assert _escape(trappist_params, 0.0, 1.0e5).flux_H == 0.0


def test_oxygen_escapes_only_above_crossover(trappist_params):
    escape = _escape(trappist_params, 1.0e7, 0.0, temp_surface=2500.0)
    assert escape.flux_O >= 0.0
    assert escape.flux_O <= 8.0 * escape.flux_H * trappist_params['planet']['atmosphere']['escape']['source_frac_O']\
        / trappist_params['planet']['atmosphere']['escape']['source_frac_H'] * (1 + 1e-12)


# ======================================================================================================================
# Redox
# ======================================================================================================================
@pytest.fixture(scope='module')
def redox_setup(trappist_params):
    params = trappist_params
    composition = get_comp(params)
    gravity, area, mass = 9.8, 4.0 * np.pi * 6.371e6**2, 1.0e24
    frac_FeO = 0.08
    molar_mass_FeO = params['planet']['oxide_composition']['molar_mass_FeO']
    storage = 0.5 * params['constants']['molar_mass_O'] * frac_FeO * mass / molar_mass_FeO
    return params, composition, gravity, area, mass, frac_FeO, storage


@pytest.mark.parametrize('share', [1e-12, 1e-6, 1e-2, 0.5, 0.999, 2.0, 1e3])
def test_redox_closes_oxygen_budget(redox_setup, share):
    params, composition, gravity, area, mass, frac_FeO, storage = redox_setup
    oxygen = share * storage
    redox = solve_redox(2000.0, 1e7, mass, oxygen, composition, frac_FeO, gravity, area, params)
    molar_mass_FeO1_5 = params['planet']['oxide_composition']['molar_mass_FeO1_5']
    in_melt = 0.5 * params['constants']['molar_mass_O'] * redox.mass_frac_FeO1_5 * mass / molar_mass_FeO1_5
    in_atmosphere = redox.pressure_O2 * area / gravity
    assert np.isclose(in_melt + in_atmosphere, oxygen, rtol=1e-8)


def test_redox_pressure_is_smooth_and_increasing(redox_setup):
    params, composition, gravity, area, mass, frac_FeO, storage = redox_setup
    oxygen = np.geomspace(1e-10, 10.0, 400) * storage
    pressure = np.array([solve_redox(2000.0, 1e7, mass, o, composition, frac_FeO, gravity, area, params).pressure_O2
                         for o in oxygen])
    assert np.all(np.diff(pressure) > 0.0)
    slope = np.diff(np.log(pressure)) / np.diff(np.log(oxygen))
    # Reduced melt: PO2 ~ O^(1/a), from R ~ fO2^a. Oxygen-rich: the excess sits in the atmosphere, PO2 ~ O.
    scaling_a = params['planet']['oxygen_fugacity']['kress_carmichael_1991']['scaling_a']
    assert np.isclose(slope[0], 1.0 / scaling_a, rtol=1e-3)
    assert np.isclose(slope[-1], 1.0, atol=0.1)
    assert np.all(np.isfinite(slope)) and np.all(slope > 0.0)
