"""
XUV-driven escape of hydrogen and oxygen from a water-bearing atmosphere.

Energy limit: the XUV power absorbed (efficiency epsilon) lifts escaping gas out of the potential well,
``m_H phi_H + m_O phi_O = phi_EL = epsilon F_XUV / (4 G M / R)`` (mass flux). Hydrogen drags oxygen once its flux
exceeds the crossover flux ``phi_crit = b g X_H (m_O - m_H) / (k T)`` (Hunten et al. 1987). With ``r = X_O / X_H`` and
``phi_ref = phi_EL / m_H`` the exact partition is

- below the crossover: ``phi_H = phi_ref``, ``phi_O = 0``;
- above it: ``phi_H = (m_H phi_ref + m_O r phi_crit) / (m_H + m_O r)``, ``phi_O = r (phi_H - phi_crit)``.

Cold trap: hydrogen reaches the escape region only as fast as water crosses the cold trap. The water mixing ratio there
is ``f = p_w / (p_w + x_nc P_nc)`` with ``p_w = min(P_H2O, p_sat(T_skin))``, ``T_skin = 2^(-1/4) T_eq``, ``P_nc`` the
non-condensable pressure (O2 plus background gas), and ``x_nc = P_nc / (P_nc + P_H2O)`` its column mixing ratio: a
steam-dominated atmosphere has no effective cold trap (f near 1), a background-dominated one traps water at saturation
(as on Earth). The diffusion-limited hydrogen flux is ``phi_DL = b (2 f) / H`` with H the scale height of the gas at the
trap. The hydrogen flux is the soft minimum of the energy-limited flux and phi_DL, and the oxygen flux follows from the
actual hydrogen flux.
"""
from collections import namedtuple

import numpy as np

from utils.surface_temperature import saturation_vapor_pressure

# Exponent of the soft minimum of the energy-limited and diffusion-limited hydrogen fluxes.
_SOFTMIN_EXPONENT = 4.0

EscapeFluxes = namedtuple('EscapeFluxes', (
    'flux_H',                    # Hydrogen mass flux (kg/m^2/s)
    'flux_O',                    # Oxygen mass flux (kg/m^2/s)
    'flux_H_energy_limited',     # Hydrogen mass flux if escape were energy-limited (kg/m^2/s)
    'flux_H_diffusion_limited',  # Diffusion-limited hydrogen mass flux through the cold trap (kg/m^2/s)
    'mixing_ratio_cold_trap',    # Water mixing ratio at the cold trap
    'flux_xuv',                  # XUV flux at the planet (W/m^2)
))


def xuv_fraction(t_years, star_xuv, xuv_model):
    """L_XUV / L_bol at age `t_years`: saturated, then a power-law decay (model 1) or zero (model 2)."""
    t_sat = star_xuv['tsat_years']
    if t_years < t_sat:
        return star_xuv['f_sat']
    if xuv_model == 1:
        return star_xuv['f_sat'] * (t_years / t_sat)**star_xuv['decay_beta']
    if xuv_model == 2:
        return 0.0
    raise ValueError(f"Unknown planet.atmosphere.escape.xuv_model: {xuv_model}. Use 1 (decay) or 2 (step).")


def get_loss(t_sec, luminosity_bol, pressure_O2, pressure_H2O, semi_major_axis, mass_planet, radius_planet,
             temp_surface, params):
    """
    Escape fluxes of hydrogen and oxygen.

    Parameters
    ----------
    t_sec : float
        Stellar age (s).
    luminosity_bol : float
        Stellar bolometric luminosity (W).
    pressure_O2 : float
        Atmospheric O2 pressure (Pa).
    pressure_H2O : float
        Water vapor pressure at the surface after condensation (Pa).
    semi_major_axis : float
        (m)
    mass_planet, radius_planet : float
        (kg), (m)
    temp_surface : float
        (K). Only used when ``simulation.surface_temp_escape`` is true.
    params : dict
        Main configuration dictionary.

    Returns
    -------
    EscapeFluxes
    """
    c        = params['constants']
    planet   = params['planet']
    atm      = planet['atmosphere']
    esc      = atm['escape']
    star_xuv = params['star']['xuv']

    G          = c['G']
    boltzmann  = c['boltzmann']
    avogadro   = c['avogadro']
    mass_H     = c['molar_mass_H'] / avogadro     # kg per atom
    mass_O     = c['molar_mass_O'] / avogadro
    mass_H2O   = c['molar_mass_H2O'] / avogadro
    mass_bg    = atm['background_molar_mass'] / avogadro
    mass_O2    = 2.0 * mass_O

    gravity        = G * mass_planet / radius_planet**2
    grav_potential = G * mass_planet / radius_planet

    flux_bol  = luminosity_bol / (4.0 * np.pi * semi_major_axis**2)
    temp_eq   = ((1.0 - planet['albedo']) * flux_bol / (4.0 * c['stefan_boltzmann']))**0.25
    flux_xuv  = xuv_fraction(t_sec / c['seconds_per_year'], star_xuv, esc['xuv_model']) * flux_bol

    X_H = esc['source_frac_H']
    X_O = esc['source_frac_O']

    # --- Energy limit ---
    expansion   = 1.0
    temp_escape = temp_eq
    if params['simulation']['surface_temp_escape']:
        # A hot surface inflates the atmosphere: the XUV absorption level (~1 nbar) rises by a few scale heights.
        total_pressure = pressure_H2O + pressure_O2
        pressure_xuv   = 1e-4
        if total_pressure > pressure_xuv:
            mean_mass    = (X_H * mass_H + X_O * mass_O) / (X_H + X_O)
            scale_height = boltzmann * temp_surface / (mean_mass * gravity)
            radius_xuv   = radius_planet + scale_height * np.log(total_pressure / pressure_xuv)
            expansion    = (radius_xuv / radius_planet)**3
        temp_escape = max(temp_eq, 0.15 * temp_surface)
    flux_energy_limited = star_xuv['heating_efficiency'] * flux_xuv / 4.0 / grav_potential * expansion   # kg/m^2/s
    phi_ref = flux_energy_limited / mass_H                                                                 # atoms/m^2/s

    # --- Oxygen drag (Hunten et al. 1987), exact energy-limited partition ---
    binary_diffusion = esc['diffusion_scaling'] * temp_escape**0.75
    ratio_O_to_H     = X_O / X_H
    phi_crit = binary_diffusion * gravity * X_H * (mass_O - mass_H) / (boltzmann * temp_escape)
    if phi_ref <= phi_crit:
        phi_H_energy = phi_ref
    else:
        phi_H_energy = (mass_H * phi_ref + mass_O * ratio_O_to_H * phi_crit) / (mass_H + mass_O * ratio_O_to_H)

    # --- Cold trap and diffusion limit ---
    pressure_noncondensable = max(pressure_O2, 0.0) + atm['background_pressure']
    pressure_water = max(pressure_H2O, 0.0)
    pressure_trapped = min(pressure_water, saturation_vapor_pressure(2.0**-0.25 * temp_eq, atm))
    if pressure_trapped <= 0.0:
        mixing_ratio = 0.0
    else:
        column_fraction_nc = pressure_noncondensable / (pressure_noncondensable + pressure_water)
        mixing_ratio = pressure_trapped / (pressure_trapped + column_fraction_nc * pressure_noncondensable)
    if pressure_noncondensable > 0.0:
        mass_background = (pressure_O2 * mass_O2 + atm['background_pressure'] * mass_bg) / pressure_noncondensable
    else:
        mass_background = mass_H2O
    mass_trap = mixing_ratio * mass_H2O + (1.0 - mixing_ratio) * mass_background
    phi_diffusion = binary_diffusion * 2.0 * mixing_ratio * mass_trap * gravity / (boltzmann * temp_escape)

    if phi_H_energy <= 0.0 or phi_diffusion <= 0.0:
        phi_H = 0.0
    else:
        phi_H = (phi_H_energy**-_SOFTMIN_EXPONENT + phi_diffusion**-_SOFTMIN_EXPONENT)**(-1.0 / _SOFTMIN_EXPONENT)
    phi_O = ratio_O_to_H * max(phi_H - phi_crit, 0.0)

    return EscapeFluxes(
        flux_H=phi_H * mass_H,
        flux_O=phi_O * mass_O,
        flux_H_energy_limited=phi_H_energy * mass_H,
        flux_H_diffusion_limited=phi_diffusion * mass_H,
        mixing_ratio_cold_trap=mixing_ratio,
        flux_xuv=flux_xuv,
    )
