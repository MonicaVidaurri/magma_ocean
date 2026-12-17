"""
Volcanic outgassing of the solid mantle and regassing of a surface ocean (mobile lid only).

Volcanism (after Morschhauser et al. 2011 and Kite et al. 2009): convection carries mantle through its melt zone, the
part of the adiabat above the solidus that lies below the lid and above the depth where melt stops being buoyant. The
zone is renewed once per overturn, ``D_mantle / u``, so the mantle is processed at ``M_zone u / D_mantle`` and melt is
made at ``M_zone_melt u / D_mantle``. Water enters the melt by batch melting at the zone's mean melt fraction. The
extrusive part of the melt reaches the surface; the water it carries above the solubility at the eruption pressure
(atmosphere plus any ocean column) is released. The intrusive part stays in the mantle reservoir.

Regassing (after Cowan & Abbot 2014): new seafloor is made at ``u L_ridge`` (m^2/s). Its hydrated layer holds a water
mass fraction ``x_h`` down to a depth that grows with the ocean's pressure, and a fraction ``chi`` of that water is
carried into the mantle at subduction.
"""
from collections import namedtuple

import numpy as np

from utils.get_melt_fractions import melt_in_window

VolcanicFluxes = namedtuple('VolcanicFluxes', (
    'mass_zone',               # Mantle mass of the melt zone (kg)
    'melt_fraction_zone',      # Mean melt fraction of the melt zone
    'melt_production_rate',    # Melt made in the mantle (kg/s), extrusive and intrusive
    'water_extraction_rate',   # Water carried into the melt (kg/s)
    'degassed_fraction',       # Fraction of the extruded melt's water released at the eruption pressure
    'water_degassing_rate',    # Water released to the surface (kg/s)
    'heat_flow',               # Heat carried to the surface by extruded melt (W)
))

_NO_VOLCANISM = VolcanicFluxes(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def volcanic_fluxes(temp_mantle, temp_surface, melt, grid, lid_depth, velocity, water_frac_mantle, pressure_eruption,
                    disconnected, params):
    """
    Volcanic melt production, water release, and heat advection.

    Parameters
    ----------
    temp_mantle : float
        Mantle potential temperature (K).
    temp_surface : float
        Surface temperature (K).
    melt : MeltState
        Melt state of the adiabatic mantle at `temp_mantle`.
    grid : MantleGrid
    lid_depth : float
        Depth of the base of the lid (m); melt above it does not exist.
    velocity : float
        Convective velocity of the solid mantle (m/s).
    water_frac_mantle : float
        Water mass fraction of the mantle reservoir.
    pressure_eruption : float
        Pressure at the vents: atmosphere plus ocean column (Pa).
    disconnected : float
        1 - w: share of the melt region not connected to the atmosphere. Volcanism is off while a magma ocean reaches
        the surface (its melt already exchanges with the atmosphere).
    params : dict
        Main configuration dictionary.

    Returns
    -------
    VolcanicFluxes
    """
    volc   = params['planet']['volcanism']
    vols   = params['planet']['volatiles']
    thermo = params['planet']['thermodynamics']

    max_depth = volc['max_melt_extraction_pressure_gpa'] * 1e9 / (grid.density * grid.gravity)
    mass_zone, mass_melt_zone = melt_in_window(temp_mantle, grid, melt, lid_depth, min(melt.depth_solidus, max_depth))
    if mass_zone <= 0.0 or mass_melt_zone <= 0.0 or velocity <= 0.0:
        return _NO_VOLCANISM

    overturn_rate   = velocity / (grid.radius_planet - grid.radius_core)
    processing_rate = mass_zone * overturn_rate
    melt_rate       = mass_melt_zone * overturn_rate
    melt_fraction   = mass_melt_zone / mass_zone

    # Batch melting: C_melt = C_0 / (D + F (1 - D)); the melt takes F C_melt / C_0 of the processed water.
    partition = vols['partition_coeff_H2O']
    enrichment = 1.0 / (partition + melt_fraction * (1.0 - partition))
    water_extraction = processing_rate * water_frac_mantle * melt_fraction * enrichment
    water_frac_melt  = water_frac_mantle * enrichment

    if water_frac_melt > 0.0:
        solubility = vols['solubility_coeff_H2O'] * max(pressure_eruption, 0.0)**vols['solubility_exponent_H2O']
        degassed_fraction = max(1.0 - solubility / water_frac_melt, 0.0)
    else:
        degassed_fraction = 0.0

    extrusive = volc['extrusive_fraction']
    heat_per_mass = thermo['latent_heat_fusion'] + thermo['specific_heat_mantle'] * max(temp_mantle - temp_surface, 0.0)
    return VolcanicFluxes(
        mass_zone=mass_zone,
        melt_fraction_zone=melt_fraction,
        melt_production_rate=disconnected * melt_rate,
        water_extraction_rate=disconnected * water_extraction,
        degassed_fraction=degassed_fraction,
        water_degassing_rate=disconnected * extrusive * degassed_fraction * water_extraction,
        heat_flow=disconnected * extrusive * melt_rate * heat_per_mass,
    )


def regassing_rate(velocity, pressure_ocean, radius_planet, disconnected, params):
    """
    Water carried from the surface ocean into the mantle at subduction zones (kg/s); 0 for a stagnant lid.

    Parameters
    ----------
    velocity : float
        Plate (convective) velocity (m/s).
    pressure_ocean : float
        Pressure of the surface ocean's water column (Pa). The hydrated layer's depth grows with it, from zero without an
        ocean to `hydrated_layer_depth`.
    radius_planet : float
        (m)
    disconnected : float
        1 - w: share of the melt region not connected to the atmosphere (no plates on a magma ocean).
    params : dict
        Main configuration dictionary.
    """
    if params['planet']['convection']['tectonic_mode'] != 'mobile_lid' or pressure_ocean <= 0.0:
        return 0.0
    regas = params['planet']['regassing']
    ridge_length   = regas['ridge_length_factor'] * 2.0 * np.pi * radius_planet
    hydrated_depth = (regas['hydrated_layer_depth'] * pressure_ocean
                      / (pressure_ocean + regas['hydration_half_pressure']))
    return (disconnected * regas['crust_density'] * regas['hydrated_water_fraction'] * regas['regassing_efficiency']
            * hydrated_depth * velocity * ridge_length)
