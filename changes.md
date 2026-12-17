# Changes

## 2026-08 Rework

- Magma ocean froze ~100x too fast: the surface temperature ODE gave the surface a heat capacity equal to the whole magma ocean. Surface temperature is now quasi-static (interior flux = outgoing flux).
- Tidal energy was not conserved: in the magma ocean phase, tides changed the orbit but the heat went nowhere. All tidal heat now goes into the mantle budget (energy and angular momentum conserved to 1e-16).
- The three phases (magma ocean / wet solid / dry solid) were replaced by one continuous model. The old phases treated a mantle up to 43% molten as solid (no melt-atmosphere exchange, no O2 sink), and every RHS term jumped at phase switches.
- The planet's tidal model now has layers: a liquid core, a solid-like mantle with its own melt fraction, and a liquid magma layer. Previously the solid layer used a melt fraction that included the liquid ocean.
- Tides silently switched off when e < 1e-6 (forced e = 0 raised an error that a bare `except` swallowed).
- Ported tides to the TidalPy `_x` backend (classic support ends 2026-12-31).
- Stellar track was hard-coded to Proxima Cen for every planet. It is now `star.stellar_track_file`. Added a real BHAC15 solar track; the old `solardata.txt` held the Sun in a mislabeled column.
- Instellation now follows the stellar luminosity track and the current orbit.
- Config bugs: missing `proximab.toml`, the Sun's radius set to 1 m in `erf.toml`, and a `time_saturation_years` vs `tsat_years` key mismatch.
- `run_model.py` is importable (`run()`) and has a command line. Output names reflect the actual parameters.
- `auto_run.py` edited `run_model.py` by line number and rounded eccentricity to 2 decimals. Replaced by `auto_run_v3.py` / `auto_plot_v3.py` (tides on vs off).
- Remelting now returns solid-mantle water and oxygen to the melt. Escape tapers smoothly instead of driving water negative.
- Fixed float clamps in the iron redox solvers (`1 - 1e-20` rounds to 1.0).
- Added logging, tests (`tests/`), `model.tex`, and removed about 15 unused modules.
- After an independent review:
  - Solidus crossings are now solved exactly (smooth rates).
  - Hot (> 3000 K) and dry starts no longer crash.
  - Solid-state degassing no longer re-degasses the magma ocean.
  - The surface temperature takes the hottest root.
  - The fluid-water tolerance resolves the escape taper (it stalled runs after the water was gone).
  - Added a solid-mantle-water degassing-time metric.

## 2026-09 Radial Solver Tides

- The planet's tidal structure now comes from TidalPy's EOS solver: Birch-Murnaghan core and mantle, calibrated to the model's core and mantle masses (`[planet.tides.structure]`). The old constant-density structure was unstably stratified, so its radial-solver Love numbers were meaningless.
- `love_method = "radial_solver"` is now the default. The static magma layer (5% lighter than the solid) loads the solid below it, which cuts the solid's heating to about 1/4 to 1/14 of the homogeneous estimate. Runs take about a minute instead of a few seconds. `"homogeneous"` is still available.
- The eccentricity rate uses TidalPy's exact `dU/dM - dU/dw` sum (it was formed from two nearly cancelling sums at small e).
- Planet TOMLs use the BDF integrator. LSODA failed intermittently on the near-synchronous spin lock (relaxation time about a day), depending on its step history; BDF gives the same results and is faster.
- New option `planet.orbit.fixed_eccentricity` holds e at its initial value (a stand-in for forcing by other planets, e.g. a mean-motion resonance); a still evolves.
- Single-run figures replaced: orbit (a, e, spin), outgassing (rate, melt fraction, pressure), heating (tidal, radiogenic, viscosity, shear modulus). Example TOMLs in `examples/` (spin-orbit resonance cascade; eccentricity held at 0.05).
- Just-formed example TOMLs: Proxima b, TRAPPIST-1c and 1d (e held at the resonance-forced value), L 98-59 c; new BHAC15 0.3 Msun track `data/stellar_dataL98-59.txt`.
- Sweep scripts consolidated: `auto_run.py` (was `auto_run_v3.py`) and `auto_plot.py` (was `auto_plot_v3.py`, plus the PO2 maps over initial e and spin that `auto_plot.py` / `auto_plot_v2.py` drew from the retired sweep layout). The v2/v3 files are deleted.
- New option `planet.fixed_spin` holds the planet's spin rate (a stand-in for an unmodeled torque such as atmospheric thermal tides).
- The implicit solvers get a bounded finite-difference Jacobian. scipy's default estimator grew the step for weakly coupled columns (solid water and oxygen) without limit until it overflowed and passed an infinite state to the model (2 of 65 exploration runs failed this way).
- The structure calibration uses a secant step; the plain ratio update cycled for planets of a few Earth masses, where self-compression makes mass grow faster than reference density.
- `model.tex` parameter table listed baseline values (core 0.19 R, 2 oceans) instead of trappist1e's (0.55 R, 1 ocean).

## 2026-10 TidalPy 0.8.0

- Ported `physics/tides.py` from the pre-release `_x` modules to the TidalPy 0.8.0 API (`Structures`, `Material`, `Rheology`, `Dynamics`). Layers now take a `Material`: the core and magma are liquid-only Birch-Murnaghan materials, and the mantle is a solid one with a constant shear modulus and viscosity. The structure, rheology (Andrade, alpha 0.3, zeta 1), and tide settings are unchanged.
- TidalPy 0.8.0 warns once per world when a solved mass is more than 1% off the stated mass or the spin is within 0.1% of the mean motion. The planet is rebuilt for every rate evaluation, and both are expected here (calibration steps and the lighter magma layer; evolution through spin locks), so only TidalPy errors are printed during those solves.

## 2026-12 Rework

Aimed at 8 Gyr runs with and without tides. Found by the long-run outgassing investigation (spiky outgassing).
Version 0.9.0: every config's `simulation.version` is now "0.9.0" (was "0.8d"; baseline "0.1"), and the package
exposes `__version__` in `__init__.py`. Output file names carry the version, so new runs are labeled `_v0.9.0_`.

- **Lid.** New state: lid thickness (stagnant lid, or lithosphere for a mobile lid), grown by a Stefan balance between
  the surface flux and the flux reaching the lid base. Heat crosses the boundary layer and the lid in series. The
  liquid-top weight is evaluated at the lid base, so a magma ocean hands over smoothly to solid convection. The old
  model cooled a fully molten layer with the bulk-mantle viscosity, so the liquid layer never froze in 1 Gyr.
- **Tectonics switch** `planet.convection.tectonic_mode`: `stagnant_lid` (Solomatov & Moresi 2000) or `mobile_lid`.
  Earth uses mobile lid; the exoplanet configs use stagnant lid.
- **Volcanism replaces solid-state degassing (degas2).** Melt is made where the adiabat crosses the solidus below the
  lid, at the rate convection carries mantle through that zone. Water enters the melt by batch melting; the extrusive
  part degasses down to its solubility at the vent pressure (atmosphere plus any ocean column). The old scheme's
  300 km depth gate made the late outgassing burst. Erupted melt carries heat out of the mantle.
- **Regassing** at subduction zones (mobile lid only, Cowan & Abbot 2014 form).
- **Reservoirs.** Only melt connected to the surface exchanges water and oxygen with the atmosphere. Initial water is
  split between melt and solid by equilibrium partitioning (the old start put the below-solidus mantle at the bulk
  concentration).
- **Sealed melt reservoir** (new states 10 and 11, `mass_water_sealed`, `mass_oxygen_sealed`; states 5 and 8 are now
  the deep mantle). Melt cut off from the surface by a frozen top or a lid used to be averaged into the whole mantle,
  so it came back with the mantle's mean oxygen (thousands of times lower) when it reconnected. Every small change
  of a lid in balance pumped water and oxygen into the mantle, and the exchange reversed within a fraction of a
  millimeter of lid, which stalled the solver (TRAPPIST-1e with tides: 80 min, or hung). Sealed melt now keeps its
  water and oxygen; connected and sealed melt mix on the melt-region overturn time, sealed melt and the deep mantle
  on the mantle overturn time, with a smooth transfer and no switch. TRAPPIST-1e with tides runs in about 8 min. Its
  thermostat stage now degasses about half the mantle water through the melt region (water lost 93% -> 98%).
  Output columns `mass_water_solid` and `mass_O2_solid` stay the whole mantle; new columns `mass_water_sealed`,
  `mass_O2_sealed`, `mass_sealed`, `water_frac_sealed`, `water_frac_deep`, `exchange_mixing_rate`,
  `mantle_mixing_rate`.
- **Surface water could stick below zero.** The fluid water was clamped at zero inside the RHS, so the RHS was flat
  below zero and an integrator overshoot after a fast drain was never repaid (down to -1e-4 oceans). A deficit is now
  continued oddly through zero (dissolved in the connected melt, escape in reverse at the mirror inventory's rate).
- **Escape.** The H flux could exceed the energy limit (5 to 13 times for Earth); it now uses the exact energy-limited
  partition with O drag, limited by diffusion through a cold trap. Escape draws only on surface water (vapor and
  ocean), not on water dissolved in the melt.
- **Redox.** Rewritten (`utils/redox.py`): one solve in log PO2 for the whole range, replacing
  `get_massbalance2/4.py` and `get_fO2.py`. Fixed the fO2 bar/Pa mix-up and the FeO1.5/FeO vs Fe2O3/FeO ratio (net PO2
  was about 3000 times too low), and the bisection noise in PO2.
- **Background gas** `planet.atmosphere.background_pressure` (N2) enters the radiation, the cold trap, and the vent
  pressure. Earth uses 0.79 bar.
- **Outputs.** Log-spaced output times are added to the solver steps (`simulation.output_points_per_decade`). The
  outgassing rate is built from RHS terms, not by differencing the output. Summary times are interpolated in log time.
  New summary metrics: magma ocean end and returns, cumulative volcanic degassing, regassing, outgassing, escape, and
  tidal heat. New output columns follow the old ones. `degassing_rate` is now the volcanic rate.
- **Configs.** Default end time 8 Gyr; tighter default tolerances (rtol 1e-5, atol 1e-8, O2 to 1 Pa). Earth core
  fixed (0.546 R, 0.325 M; the old values implied a 129,000 kg/m^3 core). Baseline core default 0.55 R, 0.32 M. New
  `gj1132b.toml` and BHAC15 track `data/stellar_dataGJ1132.txt` for comparison with Schaefer et al. (2016).
- **Numerics.** The lid has its own absolute tolerance (`simulation.atol_lid_thickness`, 1 mm): tracking an eroding
  lid to micrometers needed steps below the float spacing of time at Gyr ages and the solver failed. The surface
  temperature root is solved to machine precision. The freezing-front exchange is upwinded with a tanh blend below a
  tenth of the secular rate (melt-region mass / age); the connection exchange has no switch (see Sealed melt
  reservoir).
- Retired keys (rejected if present): `numerical.degas_step_size`, `degas_max_depth`, `max_fixed_point_iters`,
  `fallback_iter_threshold`, `max_iterations`, `solver_tolerance`.
