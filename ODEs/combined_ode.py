"""
Continuous coupled thermal, volatile, orbital, and rotational evolution of a magma ocean planet.

One right-hand side covers the whole evolution, from a fully molten mantle to a solid one and back, with no phase
switching. Every quantity that depended on the old "magma ocean / wet solid / dry solid" phases is now a continuous
function of the mantle potential temperature through the melt distribution of an adiabatic mantle (see
utils/get_melt_fractions.py and model.tex).
"""
from collections import namedtuple

import numpy as np

from physics.mantleheatflux import (boundary_layer_thickness, convection_laws, convective_velocity, lid_growth_rate,
                                    mantle_flux, temperature_drop)
from physics.radiogenics import get_radiogenic_heat
from physics.shear_modulus import calc_shear_modulus
from physics.tides import TidalModel, orbital_motion
from physics.viscosity import viscosity
from physics.volcanism import regassing_rate, volcanic_fluxes
from utils.config import resolve_path
from utils.get_comp import get_comp
from utils.get_loss import get_loss
from utils.get_melt_fractions import calc_melt_state, melt_fraction_at_depth
from utils.get_pressure2 import get_pressure2
from utils.logger import get_logger
from utils.redox import solve_redox
from utils.mantle_grid import build_mantle_grid
from utils.stellar import StellarTrack
from utils.surface_temperature import solve_surface_temperature

log = get_logger(__name__)

# ======================================================================================================================
# State Vector Layout
# ======================================================================================================================
# Width of the upwind blend of freezing-front concentrations, as a share of the secular rate (melt region mass / age).
_EXCHANGE_BLEND_FRACTION = 0.1
# Mass (share of the mantle) that regularizes the concentration of a box whose mass goes to zero: an empty box takes the
# mean concentration of the mantle reservoir instead of 0/0.
_EMPTY_BOX_FRACTION = 1.0e-9

STATE_NAMES = (
    'semi_major_axis',     # [0] m
    'eccentricity',        # [1]
    'spin_freq_host',      # [2] rad/s
    'spin_freq_planet',    # [3] rad/s
    'temp_mantle',         # [4] Mantle potential temperature, K
    'mass_water_deep',     # [5] Water in the deep mantle (below the melt region), kg
    'mass_water_fluid',    # [6] Water in the surface-connected melt (magma ocean) + atmosphere + surface ocean, kg
    'mass_oxygen_fluid',   # [7] Excess oxygen (FeO1.5 in the connected melt + atmospheric O2), kg
    'mass_oxygen_deep',    # [8] Excess oxygen in FeO1.5 of the deep mantle, kg
    'lid_thickness',       # [9] Lid thickness, m: the stagnant lid, or the lithosphere of a mobile lid
    'mass_water_sealed',   # [10] Water in the sealed part of the melt region (not connected to the surface), kg
    'mass_oxygen_sealed',  # [11] Excess oxygen in FeO1.5 of the sealed part of the melt region, kg
)
NUM_STATES = len(STATE_NAMES)

PlanetProperties = namedtuple('PlanetProperties', (
    'radius', 'mass', 'radius_core', 'mass_core', 'mass_mantle', 'density_mantle', 'gravity', 'surface_area',
    'mass_water_initial', 'mass_host', 'radius_host'))


class MagmaOceanModel:
    """
    Physical model of one planet: static setup plus the right-hand side of the evolution equations.

    Parameters
    ----------
    params : dict
        Merged configuration from `utils.config.load_config`.
    """

    def __init__(self, params):
        self.params = params
        constants = params['constants']
        star      = params['star']
        planet    = params['planet']

        radius       = planet['radius_planet_relative'] * constants['radius_earth']
        mass         = planet['mass_planet_relative'] * constants['mass_earth']
        radius_core  = planet['radius_core_relative'] * radius
        mass_core    = planet['core_mass_fraction'] * mass
        mass_mantle  = mass - mass_core
        density      = mass_mantle / ((4.0 / 3.0) * np.pi * (radius**3 - radius_core**3))
        gravity      = constants['G'] * mass / radius**2
        self.planet  = PlanetProperties(
            radius=radius, mass=mass, radius_core=radius_core, mass_core=mass_core, mass_mantle=mass_mantle,
            density_mantle=density, gravity=gravity, surface_area=4.0 * np.pi * radius**2,
            mass_water_initial=planet['ocean_mass_multiplier'] * constants['mass_ocean_earth'],
            mass_host=star['mass_star_relative'] * constants['mass_sun'], radius_host=star['host_radius'])

        self.grid = build_mantle_grid(radius, radius_core, gravity, mass_mantle, params)
        self.critical_melt_fraction = 1.0 - planet['rheology']['critical_crystal_fraction']
        self.fixed_eccentricity = bool(planet['orbit']['fixed_eccentricity'])
        self.fixed_spin = bool(planet['fixed_spin'])
        self.stellar_track = StellarTrack(resolve_path(star['stellar_track_file']), constants['lum_sun'])
        self.tidal_model = TidalModel(params, radius, mass, radius_core, mass_core, density,
                                      self.planet.radius_host, self.planet.mass_host)
        self.composition = get_comp(params)
        self.mass_frac_FeO_total = planet['oxide_composition']['mass_frac_FeO_total']

        if planet['initial_mantle_temp'] > self.grid.max_monotonic_temperature:
            log.warning(f"Initial mantle temperature {planet['initial_mantle_temp']:.0f} K exceeds "
                        f"{self.grid.max_monotonic_temperature:.0f} K, above which melt fraction is no longer "
                        f"monotonic with depth. Melt-region boundaries will be approximate.")

    # ==================================================================================================================
    # Shared Pieces
    # ==================================================================================================================
    def _convection(self, temp_mantle, melt, lid_depth):
        """
        Boundary-layer laws at the current mantle temperature (see physics/mantleheatflux.py).

        The liquid-top weight uses the melt fraction of the adiabat at the top of the convecting mantle: the surface,
        or the base of a stagnant lid.
        """
        props = self.planet
        melt_top, dmelt_top_dtemp, dmelt_top_ddepth, melt_top_unclipped = melt_fraction_at_depth(
            temp_mantle, self.grid, lid_depth)
        temp_excess = (melt_top_unclipped - self.critical_melt_fraction) * self.grid.liq_offset
        return convection_laws(temp_mantle, melt_top, dmelt_top_dtemp, dmelt_top_ddepth, temp_excess,
                               melt.melt_fraction_bulk, props.radius - props.radius_core, props.gravity,
                               props.density_mantle, self.params)

    def _connection_weight(self, laws, lid_depth):
        """
        Share of the melt region connected to the atmosphere, and its derivatives with respect to T_m and the lid.

        The melt region (above the solidus crossing) exchanges volatiles with the atmosphere only while the top of the
        convecting mantle is liquid and no lid covers it: ``w = b exp(-D / D_c)``. The magma ocean therefore
        disconnects smoothly as its top freezes and a crust grows; afterwards volcanism is the only path to the
        surface.

        Returns
        -------
        weight : float
        dweight_dtemp : float
            (1/K)
        dweight_ddepth : float
            (1/m)
        """
        scale = self.params['planet']['convection']['connection_lid_thickness']
        cover = np.exp(-lid_depth / scale)
        return (laws.liquid_weight * cover, laws.dliquid_weight_dtemp * cover,
                (laws.dliquid_weight_ddepth - laws.liquid_weight / scale) * cover)

    @staticmethod
    def _connected_region(melt, connection):
        """Masses of the surface-connected part of the melt region (kg): melt, crystals, and total."""
        crystals = max(melt.mass_melt_region - melt.mass_melt, 0.0)
        return connection * melt.mass_melt, connection * crystals, connection * melt.mass_melt_region

    # ==================================================================================================================
    # Initial Conditions
    # ==================================================================================================================
    def initial_state(self):
        """
        Initial state vector from the configuration.

        The initial water is in solubility equilibrium: the connected melt holds X = s P^n, its crystals and the mantle
        reservoir (sealed melt region and deep mantle) hold D X, and the rest is in the atmosphere. Initial excess
        oxygen follows the configured Fe3+/Fe ratio uniformly through the mantle.
        """
        params    = self.params
        constants = params['constants']
        planet    = params['planet']
        comp      = planet['oxide_composition']
        props     = self.planet

        semi_major_axis = planet['orbit']['initial_semi_major_axis'] * constants['au']
        mean_motion     = orbital_motion(semi_major_axis, props.mass_host, props.mass, constants['G'])
        temp_mantle     = planet['initial_mantle_temp']

        melt = calc_melt_state(temp_mantle, self.grid, self.critical_melt_fraction)
        laws = self._convection(temp_mantle, melt, 0.0)
        connection = self._connection_weight(laws, 0.0)[0]
        melt_connected, crystals_connected, mass_connected = self._connected_region(melt, connection)
        mass_reservoir = props.mass_mantle - mass_connected
        log.info(f"Initial melt region depth {(props.radius - melt.radius_solidus) / 1e3:0.1f} km, "
                 f"bulk melt fraction {melt.melt_fraction_bulk:0.3f}, liquid-top weight {laws.liquid_weight:0.3f}.")

        # The mantle reservoir takes up water like crystals (D X), so it enters the solve as extra crystal mass.
        _, water_frac_melt, partition = get_pressure2(melt_connected, crystals_connected + mass_reservoir,
                                                      props.mass_mantle, props.radius, props.gravity,
                                                      props.mass_water_initial, params)
        water_mantle = min(partition * water_frac_melt * mass_reservoir, props.mass_water_initial)
        sealed_share = (1.0 - connection) * melt.mass_melt_region / mass_reservoir

        oxygen_per_mantle_mass = (comp['mass_frac_FeO_total'] * comp['ratio_Fe3_to_total_Fe']
                                  * (constants['molar_mass_O'] / 2.0 / comp['molar_mass_FeO']))

        state = np.zeros(NUM_STATES, dtype=np.float64)
        state[0] = semi_major_axis
        state[1] = planet['orbit']['initial_eccentricity']
        state[2] = 2.0 * np.pi / (86400.0 * params['star']['spin_days'])
        state[3] = planet['initial_spin_multiplier'] * mean_motion
        state[4] = temp_mantle
        state[5] = (1.0 - sealed_share) * water_mantle
        state[6] = props.mass_water_initial - water_mantle
        state[7] = oxygen_per_mantle_mass * mass_connected
        state[8] = (1.0 - sealed_share) * oxygen_per_mantle_mass * mass_reservoir
        state[9] = 0.0
        state[10] = sealed_share * water_mantle
        state[11] = sealed_share * oxygen_per_mantle_mass * mass_reservoir
        return state

    # ==================================================================================================================
    # Right-Hand Side
    # ==================================================================================================================
    def rhs(self, t_sec, state):
        """Time derivative of the state vector (SI units)."""
        return self.evaluate(t_sec, state)[0]

    def evaluate(self, t_sec, state):
        """
        Time derivative of the state vector plus every diagnostic used to compute it.

        Parameters
        ----------
        t_sec : float
            Time since formation; also the stellar age used for the luminosity track (s).
        state : ndarray
            State vector (see STATE_NAMES).

        Returns
        -------
        dstate_dt : ndarray
        diagnostics : dict
        """
        params    = self.params
        constants = params['constants']
        planet    = params['planet']
        thermo    = planet['thermodynamics']
        comp      = planet['oxide_composition']
        props     = self.planet

        radius       = props.radius
        gravity      = props.gravity
        surface_area = props.surface_area
        density      = props.density_mantle
        mass_mantle  = props.mass_mantle

        semi_major_axis = state[0]
        # The integrator may probe slightly outside physical bounds between accepted steps. Mantle inventories only
        # enter sinks that are linear in them, so they stay signed: a small overshoot below zero then relaxes back
        # instead of freezing in place. The fluid water stays signed too; its equilibrium is continued through zero below. Fluid
        # oxygen feeds the redox solve, which needs non-negative input.
        eccentricity    = max(state[1], 0.0)
        spin_host       = state[2]
        spin_planet     = state[3]
        temp_mantle     = state[4]
        water_deep      = state[5]
        water_fluid     = state[6]
        oxygen_fluid    = max(state[7], 0.0)
        oxygen_deep     = state[8]
        lid_depth       = max(state[9], 0.0)
        water_sealed    = state[10]
        oxygen_sealed   = state[11]
        water_mantle    = water_deep + water_sealed
        oxygen_mantle   = oxygen_deep + oxygen_sealed

        # --- Melt distribution and convection regime ---
        melt = calc_melt_state(temp_mantle, self.grid, self.critical_melt_fraction)
        laws = self._convection(temp_mantle, melt, lid_depth)
        liquid_weight = laws.liquid_weight
        connection, dconnection_dtemp, dconnection_ddepth = self._connection_weight(laws, lid_depth)
        disconnected  = 1.0 - connection

        # --- Reservoirs ---
        melt_connected, crystals_connected, mass_connected = self._connected_region(melt, connection)
        # The mantle reservoir (everything not connected) is the sealed part of the melt region plus the deep mantle
        # below the melt region. Rheology and volcanism see its mean water content.
        mass_reservoir    = mass_mantle - mass_connected
        mass_sealed       = disconnected * melt.mass_melt_region
        mass_deep         = mass_mantle - melt.mass_melt_region
        water_frac_mantle = water_mantle / mass_reservoir

        # --- Star ---
        age_years       = t_sec / constants['seconds_per_year']
        luminosity_bol  = self.stellar_track.luminosity(age_years)
        instellation    = luminosity_bol / (4.0 * np.pi * semi_major_axis**2)
        temp_equilibrium = ((1.0 - planet['albedo']) * instellation / (4.0 * constants['stefan_boltzmann']))**0.25

        # --- Volatile equilibrium of the connected melt ---
        # A deficit of fluid water (W < 0, an integrator overshoot) is continued oddly through zero so the RHS has no
        # kink there: the melt holds X = W / (M_melt + D M_crystals) (near zero nearly all fluid water is dissolved),
        # the atmosphere holds no vapor, and escape (below) runs in reverse at the rate of the mirror inventory |W|.
        # The terms that hold W near its small positive equilibrium then repay the deficit at the rate they drain a
        # surplus. Clamping W at zero instead made the RHS flat below zero: after a fast drain the solver's step
        # history carried W far negative (-1e-4 oceans, TRAPPIST-1e with tides) and only slow volcanic degassing
        # could pay it back.
        pressure_H2O_eq, water_frac_melt, partition_coeff_H2O = get_pressure2(
            melt_connected, crystals_connected, mass_mantle, radius, gravity, abs(water_fluid), params)
        pressure_H2O_mirror = pressure_H2O_eq
        if water_fluid < 0.0:
            capacity = melt_connected + partition_coeff_H2O * crystals_connected
            water_frac_melt = water_fluid / capacity if capacity > 0.0 else 0.0
            pressure_H2O_eq = 0.0

        redox = solve_redox(temp_mantle, pressure_H2O_eq, mass_connected, oxygen_fluid, self.composition,
                            self.mass_frac_FeO_total, gravity, surface_area, params)
        pressure_O2 = redox.pressure_O2
        # Excess oxygen per unit mass of the connected region (in its FeO1.5).
        oxygen_frac_connected = (redox.mass_frac_FeO1_5 * 0.5
                                 * (constants['molar_mass_O'] / comp['molar_mass_FeO1_5']))
        pressure_background = planet['atmosphere']['background_pressure']

        # --- Surface temperature (quasi-static flux balance) ---
        surface = solve_surface_temperature(temp_mantle, lambda q: temperature_drop(laws, q, lid_depth),
                                            temp_equilibrium, pressure_H2O_eq, pressure_O2, radius, gravity, params)
        # (The OLR includes the background gas; see utils/get_flux.py.)
        temp_surface = surface.temp_surface
        pressure_H2O = surface.pressure_H2O
        heat_flux    = surface.heat_flux
        dlid_dt      = lid_growth_rate(laws, temp_surface, heat_flux, state[9])
        mantle_heat_flux = mantle_flux(laws, heat_flux, dlid_dt)
        velocity     = convective_velocity(laws, mantle_heat_flux)
        # Melt exists only below a stagnant lid; a mobile lid's plates are thin at the ridges where melt rises.
        melt_top_depth = lid_depth if laws.stagnant else 0.0

        # --- Water after condensation ---
        # Condensation splits the undissolved water between vapor and a surface ocean. The melt stays in equilibrium
        # with the total water load (vapor + ocean), so the dissolved fraction from get_pressure2 is unchanged.
        water_dissolved = water_frac_melt * (melt_connected + partition_coeff_H2O * crystals_connected)
        water_vapor     = pressure_H2O * surface_area / gravity
        water_ocean     = max(water_fluid - water_dissolved - water_vapor, 0.0)
        pressure_ocean  = water_ocean * gravity / surface_area

        # --- Solid-layer rheology and tides ---
        melt_frac_solid_layer = melt.melt_fraction_solid_layer
        shear_solid     = calc_shear_modulus(melt_frac_solid_layer, params)
        viscosity_solid = viscosity(temp_mantle, temp_surface, density, water_frac_mantle, melt_frac_solid_layer,
                                    params) * density
        tides = self.tidal_model.calc_rates(semi_major_axis, eccentricity, spin_host, spin_planet, viscosity_solid,
                                            shear_solid, melt.radius_rheological)

        # --- Volcanism and regassing (solid-top regime) ---
        pressure_eruption = pressure_H2O + pressure_O2 + pressure_background + pressure_ocean
        volcanism = volcanic_fluxes(temp_mantle, temp_surface, melt, self.grid, melt_top_depth, velocity,
                                    water_frac_mantle, pressure_eruption, disconnected, params)
        regassing = regassing_rate(velocity, pressure_ocean, radius, disconnected, params)

        # --- Mantle energy balance ---
        # The convecting mantle loses the flux into the lid base; the lid takes up the difference from the surface
        # flux as it grows or thins (Stefan condition).
        radiogenic_heating = get_radiogenic_heat(t_sec, mass_mantle, params)
        surface_heat_loss  = surface_area * heat_flux
        mantle_heat_loss   = surface_area * mantle_heat_flux
        heat_capacity = (thermo['specific_heat_mantle'] * self.grid.mass_adiabat
                         + thermo['latent_heat_fusion'] * melt.dmass_melt_dtemp)
        dtemp_mantle_dt = ((radiogenic_heating + tides.tidal_heating_planet - mantle_heat_loss - volcanism.heat_flow)
                           / heat_capacity)

        # --- Exchange between the connected region, the sealed melt region, and the deep mantle ---
        # The melt region M_mr (above the solidus crossing) is split into a connected part w M_mr, which belongs to the
        # fluid reservoir, and a sealed part (1 - w) M_mr. The deep mantle lies below the melt region.
        #
        # Freezing front: M_mr changes as the solidus crossing moves, and each part gains or loses its share
        # (w dM_mr, (1 - w) dM_mr) to the deep mantle. Mass frozen out of the connected part takes crystal-hosted water
        # (D X) and the FeO1.5 of the region; mass leaving the sealed part keeps the sealed concentrations; mass joining
        # either part brings the deep concentrations.
        #
        # Connection: when w changes (the top freezes or melts, or a lid grows or thins), mass M_mr dw/dt moves between
        # the connected and sealed parts. Sealed melt keeps its water and oxygen, and returns them when it reconnects.
        # Both parts also mix by convection, at a mass rate G_mix = w (1 - w) M_mr u / h (u the convective velocity, h
        # the depth of the melt region, so h / u is its overturn time). With m = M_mr dw/dt, the gross flows are
        # G + m/2 into and G - m/2 out of the connected part, with G = sqrt(G_mix^2 + m^2/4) >= |m|/2, so the transfer
        #     F = G (c_conn - c_seal) - m (c_conn + c_seal) / 2
        # is smooth in m, becomes exact upwinding when |m| >> G_mix, and needs no switch. Lumping sealed melt into the
        # whole mantle instead gave the reconnecting melt the mantle's mean oxygen (thousands of times lower), so every
        # flutter of a balanced lid pumped oxygen and water into the mantle, and the exchange swung sign within a
        # fraction of a millimeter of lid; the implicit solver could not converge (TRAPPIST-1e with tides).
        #
        # Sealed and deep: they mix by mantle convection at G_deep = M_seal M_deep u / (M_mantle L), with L the mantle
        # depth (L / u is the mantle overturn time).
        dmass_region_dtemp = -4.0 * np.pi * density * melt.radius_solidus**2 * melt.dradius_solidus_dtemp
        dmass_region_dt    = dmass_region_dtemp * dtemp_mantle_dt
        rate_connect = melt.mass_melt_region * (dconnection_dtemp * dtemp_mantle_dt
                                                + dconnection_ddepth * (dlid_dt if state[9] >= 0.0 else 0.0))
        water_frac_region = (water_frac_melt * (melt.mass_melt + partition_coeff_H2O
                                                * max(melt.mass_melt_region - melt.mass_melt, 0.0))
                             / melt.mass_melt_region) if melt.mass_melt_region > 0.0 else 0.0
        oxygen_frac_mantle = oxygen_mantle / mass_reservoir
        empty_box = _EMPTY_BOX_FRACTION * mass_mantle
        water_frac_sealed  = (water_sealed + empty_box * water_frac_mantle) / (mass_sealed + empty_box)
        water_frac_deep    = (water_deep + empty_box * water_frac_mantle) / (mass_deep + empty_box)
        oxygen_frac_sealed = (oxygen_sealed + empty_box * oxygen_frac_mantle) / (mass_sealed + empty_box)
        oxygen_frac_deep   = (oxygen_deep + empty_box * oxygen_frac_mantle) / (mass_deep + empty_box)

        # Freezing front, upwinded. The front moves with T_m (a slow variable); the switch is blended with tanh below a
        # tenth of the secular rate, M_mr / age.
        rate_scale = _EXCHANGE_BLEND_FRACTION * melt.mass_melt_region / max(t_sec, constants['seconds_per_year'])

        def to_deep(rate, frac_out, frac_deep):
            """Amount moved from a part of the melt region to the deep mantle when that part grows at `rate` (kg/s)."""
            outgoing = 0.5 * (1.0 - np.tanh(rate / rate_scale)) if rate_scale > 0.0 else 0.5
            return -rate * (outgoing * frac_out + (1.0 - outgoing) * frac_deep)

        rate_front_connected = connection * dmass_region_dt
        rate_front_sealed    = disconnected * dmass_region_dt
        water_front         = to_deep(rate_front_connected, partition_coeff_H2O * water_frac_melt, water_frac_deep)
        oxygen_front        = to_deep(rate_front_connected, oxygen_frac_connected, oxygen_frac_deep)
        water_front_sealed  = to_deep(rate_front_sealed, water_frac_sealed, water_frac_deep)
        oxygen_front_sealed = to_deep(rate_front_sealed, oxygen_frac_sealed, oxygen_frac_deep)

        # Connection and mixing, connected <-> sealed. M_mr / h is written as the mass per unit depth of the shell,
        # (4 pi / 3) rho (R^2 + R r_s + r_s^2), which stays finite as the melt region thins.
        mass_per_depth = (4.0 / 3.0) * np.pi * density * (radius**2 + radius * melt.radius_solidus
                                                          + melt.radius_solidus**2)
        mixing_connected = connection * disconnected * mass_per_depth * velocity
        gross = np.sqrt(mixing_connected**2 + 0.25 * rate_connect**2)
        water_connect  = gross * (water_frac_region - water_frac_sealed) - 0.5 * rate_connect * (water_frac_region
                                                                                                + water_frac_sealed)
        oxygen_connect = gross * (oxygen_frac_connected - oxygen_frac_sealed) - 0.5 * rate_connect * (
            oxygen_frac_connected + oxygen_frac_sealed)

        # Mixing, sealed <-> deep.
        mixing_deep = mass_sealed * mass_deep * velocity / (mass_mantle * (radius - props.radius_core))
        water_mix   = mixing_deep * (water_frac_sealed - water_frac_deep)
        oxygen_mix  = mixing_deep * (oxygen_frac_sealed - oxygen_frac_deep)

        # Volcanism processes mantle that convection carries through the melt zone, at the mean reservoir content; the
        # water it degasses comes from the sealed and deep parts in proportion to the water each holds.
        water_reservoir_positive = max(water_sealed, 0.0) + max(water_deep, 0.0)
        sealed_water_share = (max(water_sealed, 0.0) / water_reservoir_positive if water_reservoir_positive > 0.0
                              else mass_sealed / mass_reservoir)
        degassing_sealed = sealed_water_share * volcanism.water_degassing_rate
        degassing_deep   = volcanism.water_degassing_rate - degassing_sealed

        water_to_mantle  = water_front + water_connect
        oxygen_to_mantle = oxygen_front + oxygen_connect

        # --- Escape ---
        # Escape draws on the water at the surface (vapor and ocean); dissolved water must exsolve first. For a deficit
        # of fluid water the flux and the surface inventory are those of the mirror inventory |W| with the sign
        # reversed (near zero |W| has no ocean and its vapor is uncapped, so the vapor is the equilibrium value).
        pressure_H2O_escape = pressure_H2O if water_fluid >= 0.0 else pressure_H2O_mirror
        escape = get_loss(t_sec, luminosity_bol, pressure_O2, pressure_H2O_escape, semi_major_axis, props.mass, radius,
                          temp_surface, params)
        # Scale by S / (|S| + W_taper), where S is the surface water and W_taper the water column of
        # `taper_pressure`: ~1 for any real inventory, linear through zero, and odd, so a small integrator overshoot
        # of the fluid reservoir below zero is repaid at the rate a surplus would escape.
        water_surface = (water_vapor + water_ocean if water_fluid >= 0.0
                         else -pressure_H2O_mirror * surface_area / gravity)
        water_taper   = planet['atmosphere']['escape']['taper_pressure'] * surface_area / gravity
        supply_factor = water_surface / (abs(water_surface) + water_taper)
        hydrogen_loss = surface_area * escape.flux_H * supply_factor
        oxygen_loss   = surface_area * escape.flux_O * supply_factor
        water_loss        = hydrogen_loss * (constants['molar_mass_H2O'] / (2.0 * constants['molar_mass_H']))
        oxygen_from_water = hydrogen_loss * (constants['molar_mass_O'] / (2.0 * constants['molar_mass_H']))

        # --- Assemble ---
        dstate_dt = np.empty(NUM_STATES, dtype=np.float64)
        dstate_dt[0] = tides.da_dt
        # A fixed eccentricity stands in for forcing by other planets (e.g., a mean-motion resonance), which is not
        # modeled. The semi-major axis still evolves, so the tidal heat is still drawn from the orbit.
        dstate_dt[1] = 0.0 if self.fixed_eccentricity else tides.de_dt
        dstate_dt[2] = tides.dspin_dt_host
        # A fixed spin stands in for a torque that is not modeled (e.g., atmospheric thermal tides) holding the planet
        # out of tidal spin equilibrium; the energy that torque supplies is not tracked.
        dstate_dt[3] = 0.0 if self.fixed_spin else tides.dspin_dt_planet
        dstate_dt[4] = dtemp_mantle_dt
        # Regassed water enters the deep mantle with the subducting plate.
        dstate_dt[5] = water_front + water_front_sealed + water_mix - degassing_deep + regassing
        dstate_dt[6] = -water_to_mantle + volcanism.water_degassing_rate - regassing - water_loss
        dstate_dt[7] = oxygen_from_water - oxygen_loss - oxygen_to_mantle
        dstate_dt[8] = oxygen_front + oxygen_front_sealed + oxygen_mix
        dstate_dt[9] = dlid_dt
        dstate_dt[10] = water_connect - water_front_sealed - water_mix - degassing_sealed
        dstate_dt[11] = oxygen_connect - oxygen_front_sealed - oxygen_mix

        viscosity_convective = np.exp(liquid_weight * np.log(laws.viscosity_top)
                                      + (1.0 - liquid_weight) * np.log(laws.viscosity_interior))
        diagnostics = dict(
            temp_surface=temp_surface,
            temp_equilibrium=temp_equilibrium,
            luminosity_bol=luminosity_bol,
            radius_solid=melt.radius_solidus,
            radius_rheological=melt.radius_rheological,
            meltfrac=melt.melt_fraction_bulk,
            meltfrac_surface=melt.melt_fraction_surface,
            meltfrac_melt_region=melt.melt_fraction_melt_region,
            meltfrac_solid_layer=melt_frac_solid_layer,
            mass_melt=melt.mass_melt,
            mass_melt_region=melt.mass_melt_region,
            mass_connected=mass_connected,
            liquid_weight=liquid_weight,
            connection_weight=connection,
            Patm=pressure_H2O,
            PO2=pressure_O2,
            pressure_ocean=pressure_ocean,
            mass_water_dissolved=water_dissolved,
            mass_water_vapor=water_vapor,
            mass_water_ocean=water_ocean,
            water_frac_melt=water_frac_melt,
            water_frac_mantle=water_frac_mantle,
            water_frac_sealed=water_frac_sealed,
            water_frac_deep=water_frac_deep,
            mass_sealed=mass_sealed,
            exchange_mixing_rate=mixing_connected,
            mantle_mixing_rate=mixing_deep,
            tidal_shear=shear_solid,
            tidal_visc=viscosity_solid,
            tidal_scale=tides.tidal_scale_planet,
            convective_viscosity=viscosity_convective,
            viscosity_interior=laws.viscosity_interior,
            heat_flux=heat_flux,
            mantle_heat_flux=mantle_heat_flux,
            boundary_layer_thickness=boundary_layer_thickness(laws, mantle_heat_flux),
            convective_velocity=velocity,
            Q_tid=tides.tidal_heating_planet,
            Q_tid_host=tides.tidal_heating_host,
            Q_rad=radiogenic_heating,
            Q_surface=surface_heat_loss,
            Q_volcanic=volcanism.heat_flow,
            heat_capacity=heat_capacity,
            melt_zone_mass=volcanism.mass_zone,
            meltfrac_melt_zone=volcanism.melt_fraction_zone,
            volcanic_melt_rate=volcanism.melt_production_rate,
            volcanic_degassed_fraction=volcanism.degassed_fraction,
            degassing_rate=volcanism.water_degassing_rate,
            regassing_rate=regassing,
            water_to_solid_rate=water_to_mantle,
            water_loss_rate=water_loss,
            oxygen_loss_rate=oxygen_loss,
            escape_flux_H_energy_limited=escape.flux_H_energy_limited,
            escape_flux_H_diffusion_limited=escape.flux_H_diffusion_limited,
            mixing_ratio_cold_trap=escape.mixing_ratio_cold_trap,
            ln_ferric_ratio=redox.ln_ferric_ratio,
            pressure_eruption=pressure_eruption,
            orbital_freq=orbital_motion(semi_major_axis, props.mass_host, props.mass, constants['G']),
        )
        return dstate_dt, diagnostics
