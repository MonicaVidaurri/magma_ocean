"""
Convective heat flow out of the mantle, from a liquid magma ocean to a solid mantle under a mobile or stagnant lid.

Heat leaves the convecting mantle through its upper thermal boundary layer, crosses a conductive lid, and is radiated
from the surface. The lid is a state variable D: the stagnant lid, or for the mobile lid the lithosphere (the plates'
boundary layer). The surface temperature comes from the quasi-steady series balance
``T_m - T_s = dT_bl(q) + D q / k`` with q the outgoing flux (`temperature_drop`).

Boundary-layer laws, blended by the liquid-top weight ``b``:

- Liquid (magma ocean): ``q = a k dT (Ra / Ra')^(1/3) / D = c_liq dT^(4/3)``, with the viscosity at the melt fraction
  of the top of the convecting mantle. Ra^(1/3) / D does not depend on the layer depth, so neither does the flux.
- Solid, mobile lid: the same law with the interior viscosity across the whole drop T_m - T_s (plate-like convection,
  as in the original GOOEY model). The lithosphere relaxes to its boundary-layer thickness k (T_m - T_s) / q.
- Solid, stagnant lid: Solomatov & Moresi (2000), ``q_SL = c k (R T^2 / E)^(4/3) (rho g alpha / (kappa eta))^(1/3)``.
  The temperature drop across the mobile sublayer beneath the lid is ``dT_rh = 2.4 R T^2 / E``.

``b = 0.5 (1 + tanh((phi - phi_c) / w))``, where ``phi`` is the melt fraction of the adiabat at the top of the
convecting mantle (the surface, or the base of the lid), ``phi_c`` the rheological transition, and ``w`` the
transition width. The lid gives the model memory: once a lid has formed, a hotter interior thins it only by delivering
more heat than the lid conducts (Stefan condition, `lid_growth_rate`). Liquid mantle at the lid base (adiabat above the
rheological transition there) convects heat into it with the liquid law and melts it back; a crust on a magma ocean
therefore cannot grow until the top of the magma ocean reaches the rheological transition.
"""
from collections import namedtuple

import numpy as np

from .viscosity import viscosity

TECTONIC_MODES = ('stagnant_lid', 'mobile_lid')

# Lid thickness (m) over which a thinning lid's rate is tapered to zero, so the lid approaches zero thickness smoothly.
_LID_TAPER_THICKNESS = 1.0

ConvectionLaws = namedtuple('ConvectionLaws', (
    'temp_mantle',              # Mantle potential temperature (K)
    'liquid_weight',            # b: 1 for a liquid top of the convecting mantle (magma ocean), 0 for a solid one
    'dliquid_weight_dtemp',     # db/dT_m (1/K), at fixed lid thickness
    'dliquid_weight_ddepth',    # db/dD (1/m): change with the lid thickness at fixed T_m
    'coefficient_liquid',       # q_liq = coefficient_liquid * dT^(4/3) (W/m^2/K^(4/3))
    'coefficient_mobile',       # q_mobile = coefficient_mobile * dT^(4/3) with the interior viscosity
    'flux_stagnant',            # Stagnant-lid flux into the lid base (W/m^2)
    'flux_liquid_base',         # Liquid-law flux into the lid base from mantle above the rheological transition (W/m^2)
    'stagnant',                 # True for the stagnant-lid mode
    'viscosity_top',            # Dynamic viscosity at the top of the convecting mantle (Pa s)
    'viscosity_interior',       # Dynamic viscosity of the mantle interior (Pa s)
    'rheological_temp_scale',   # Temperature drop across the stagnant lid's mobile sublayer (K)
    'mantle_depth',             # Depth of the mantle, surface to core (m)
    'thermal_conductivity',     # (W/m/K)
    'thermal_diffusivity',      # (m^2/s)
    'volumetric_heat_capacity', # rho c_p (J/m^3/K)
    'spreading_time_factor',    # Mobile lid: u = factor * kappa * D / delta^2
    'velocity_stagnant',        # Stagnant-lid interior velocity (m/s)
))


def liquid_top_weight(melt_fraction_top, critical_melt_fraction, transition_width):
    """
    Weight of the liquid (magma ocean) law and its derivative with respect to the top melt fraction.

    Returns
    -------
    weight : float
    dweight_dmelt : float
    """
    tanh_arg = np.tanh((melt_fraction_top - critical_melt_fraction) / transition_width)
    return 0.5 * (1.0 + tanh_arg), 0.5 * (1.0 - tanh_arg**2) / transition_width


def convection_laws(temp_mantle, melt_fraction_top, dmelt_fraction_top_dtemp, dmelt_fraction_top_ddepth,
                    temp_excess_top, melt_fraction_interior, mantle_depth, gravity, density_mantle, params):
    """
    Boundary-layer laws of the mantle at the current mantle temperature.

    Parameters
    ----------
    temp_mantle : float
        Mantle potential temperature (K).
    melt_fraction_top : float
        Melt fraction of the adiabat at the top of the convecting mantle (the surface, or the base of a lid).
    dmelt_fraction_top_dtemp : float
        Derivative of `melt_fraction_top` with respect to the potential temperature (1/K).
    dmelt_fraction_top_ddepth : float
        Derivative of `melt_fraction_top` with respect to the depth of the top of the convecting mantle (1/m).
    temp_excess_top : float
        How far the adiabat at the top of the convecting mantle exceeds the rheological-transition temperature
        there (K); 0 if below it.
    melt_fraction_interior : float
        Melt fraction that weakens the interior (bulk melt fraction of the mantle).
    mantle_depth : float
        Depth of the mantle, surface to core (m).
    gravity : float
        Surface gravity (m/s^2).
    density_mantle : float
        Mantle density (kg/m^3).
    params : dict
        Main configuration dictionary.

    Returns
    -------
    ConvectionLaws
    """
    thermo    = params['planet']['thermodynamics']
    conv      = params['planet']['convection']
    rheo      = params['planet']['rheology']
    constants = params['constants']

    mode = conv['tectonic_mode']
    if mode not in TECTONIC_MODES:
        raise ValueError(f"planet.convection.tectonic_mode must be one of {TECTONIC_MODES}, not '{mode}'.")

    conductivity  = thermo['thermal_conductivity']
    heat_capacity = density_mantle * thermo['specific_heat_mantle']
    diffusivity   = conductivity / heat_capacity
    nusselt       = conv['nusselt_coefficient']
    buoyancy      = gravity * thermo['thermal_expansion'] / diffusivity   # Ra = buoyancy * dT * D^3 / nu

    critical_melt_fraction = 1.0 - rheo['critical_crystal_fraction']
    weight, dweight_dmelt  = liquid_top_weight(melt_fraction_top, critical_melt_fraction,
                                               rheo['melt_transition_width'])

    # viscosity() returns kinematic viscosity.
    nu_top      = viscosity(temp_mantle, 0.0, density_mantle, 0.0, melt_fraction_top, params)
    nu_interior = viscosity(temp_mantle, 0.0, density_mantle, 0.0, melt_fraction_interior, params)

    # Stagnant lid (Solomatov & Moresi 2000). R T^2 / E is the rheological temperature scale.
    activation_temp   = rheo['solid_visc_activation_energy'] / constants['gas_constant']
    rheological_scale = temp_mantle**2 / activation_temp
    flux_stagnant = (conv['stagnant_lid_coefficient'] * conductivity * rheological_scale**(4.0 / 3.0)
                     * (buoyancy / nu_interior)**(1.0 / 3.0))
    # Interior speed u = 0.38 (kappa / D) (Ra_i / theta)^(1/2); Ra_i / theta = g alpha D^3 R T^2 / (kappa nu E).
    rayleigh_over_theta = buoyancy * mantle_depth**3 * rheological_scale / nu_interior
    velocity_stagnant = conv['stagnant_velocity_coefficient'] * diffusivity / mantle_depth * np.sqrt(rayleigh_over_theta)

    coefficient_liquid = nusselt * conductivity * (buoyancy / nu_top)**(1.0 / 3.0)
    return ConvectionLaws(
        temp_mantle=temp_mantle,
        liquid_weight=weight,
        dliquid_weight_dtemp=dweight_dmelt * dmelt_fraction_top_dtemp,
        dliquid_weight_ddepth=dweight_dmelt * dmelt_fraction_top_ddepth,
        coefficient_liquid=coefficient_liquid,
        coefficient_mobile=nusselt * conductivity * (buoyancy / nu_interior)**(1.0 / 3.0),
        flux_stagnant=flux_stagnant,
        flux_liquid_base=coefficient_liquid * max(temp_excess_top, 0.0)**(4.0 / 3.0),
        stagnant=(mode == 'stagnant_lid'),
        viscosity_top=nu_top * density_mantle,
        viscosity_interior=nu_interior * density_mantle,
        rheological_temp_scale=conv['rheological_temp_factor'] * rheological_scale,
        mantle_depth=mantle_depth,
        thermal_conductivity=conductivity,
        thermal_diffusivity=diffusivity,
        volumetric_heat_capacity=heat_capacity,
        spreading_time_factor=conv['spreading_time_factor'],
        velocity_stagnant=velocity_stagnant,
    )


def temperature_drop(laws, heat_flux, lid_depth):
    """
    Temperature drop from the mantle to the surface (K) needed to carry `heat_flux` (W/m^2) out of the planet.

    The boundary-layer drop is blended linearly by the liquid-top weight; the lid adds ``q D / k``. In the solid
    regime the stagnant lid's mobile sublayer adds dT_rh; a mobile lid's boundary layer is the lithosphere itself.
    """
    heat_flux = max(heat_flux, 0.0)
    weight = laws.liquid_weight
    drop = weight * (heat_flux / laws.coefficient_liquid)**0.75
    if laws.stagnant:
        drop += (1.0 - weight) * laws.rheological_temp_scale
    return drop + max(lid_depth, 0.0) * heat_flux / laws.thermal_conductivity


def solid_flux(laws, temp_surface):
    """Flux (W/m^2) that solid-mantle convection delivers to the base of the lid."""
    if laws.stagnant:
        return laws.flux_stagnant
    return laws.coefficient_mobile * max(laws.temp_mantle - temp_surface, 0.0)**(4.0 / 3.0)


def lid_growth_rate(laws, temp_surface, surface_flux, lid_state):
    """
    Rate of change of the lid's thickness (m/s).

    Stefan condition ``rho c_p dT_rh dD/dt = q_surface - q_base``. The flux into the lid base blends the liquid law
    (mantle above the rheological transition at the lid base) and the solid law by the liquid-top weight. A thinning
    lid is tapered to zero over `_LID_TAPER_THICKNESS`, so the thickness never goes negative; with no lid the surface
    flux then passes straight through (see `mantle_flux`).

    Parameters
    ----------
    laws : ConvectionLaws
    temp_surface : float
        (K)
    surface_flux : float
        Flux conducted out of the top of the lid and radiated (W/m^2).
    lid_state : float
        Lid thickness from the state vector (m); may be slightly negative between solver steps.
    """
    weight = laws.liquid_weight
    flux_base = weight * laws.flux_liquid_base + (1.0 - weight) * solid_flux(laws, temp_surface)
    rate = (surface_flux - flux_base) / (laws.volumetric_heat_capacity * laws.rheological_temp_scale)
    if rate < 0.0:
        thickness = max(lid_state, 0.0)
        rate *= thickness / (thickness + _LID_TAPER_THICKNESS)
    return rate


def mantle_flux(laws, surface_flux, lid_rate):
    """
    Flux (W/m^2) leaving the convecting mantle: the surface flux minus what a growing lid takes up.

    ``q_mantle = q_surface - rho c_p dT_rh dD/dt``, which equals the solid-regime flux under a growing or thinning
    lid, the surface flux with no lid, and keeps the total energy (mantle plus lid) exact.
    """
    return surface_flux - laws.volumetric_heat_capacity * laws.rheological_temp_scale * lid_rate


def boundary_layer_thickness(laws, heat_flux):
    """
    Thickness (m) of the solid-regime thermal boundary layer that carries `heat_flux`, k dT / q: the stagnant lid's
    mobile sublayer, or the steady-state lithosphere of a mobile lid.
    """
    if heat_flux <= 0.0:
        return laws.mantle_depth
    if laws.stagnant:
        drop = laws.rheological_temp_scale
    else:
        drop = (heat_flux / laws.coefficient_mobile)**0.75
    return min(laws.thermal_conductivity * drop / heat_flux, laws.mantle_depth)


def convective_velocity(laws, heat_flux):
    """
    Convective velocity of the solid mantle (m/s), which carries material through its melt zone.

    Mobile lid: ``u = 5.38 kappa D / delta^2`` with the boundary-layer thickness delta. Stagnant lid: the interior
    velocity of Solomatov & Moresi (2000).
    """
    if laws.stagnant:
        return laws.velocity_stagnant
    thickness = boundary_layer_thickness(laws, heat_flux)
    return laws.spreading_time_factor * laws.thermal_diffusivity * laws.mantle_depth / thickness**2
