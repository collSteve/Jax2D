"""Tests for the soft distance joint constraint (Box2D v3 soft constraint math).

This is a fork-specific feature we added to Jax2D for mass-spring soft bodies.
Each bond is modeled as a distance constraint resolved inside the SI solver,
giving us:
  - Momentum conservation by construction (impulse-based)
  - Unconditional stability (implicit spring treatment)
  - Mass-independent parameters (hertz, damping_ratio)

Reference: Erin Catto, "Soft Constraints", GDC 2011
           Box2D v3 b2SolveDistanceJoint + b2MakeSoft

Run with:
    cd /path/to/Jax2D
    /path/to/dev-morph/.venv/bin/pytest tests/
"""
import jax.numpy as jnp
import pytest

from tests.conftest import (
    make_scene,
    add_circle,
    set_distance_joint,
    disable_collision,
    run_sim,
    get_distance,
    get_total_momentum,
)


# ----------------------------------------------------------------------
# Basic convergence: spring pulls elements toward rest length
# ----------------------------------------------------------------------

class TestBasicConvergence:
    """The fundamental behavior: spring pulls elements toward rest length."""

    def test_stretched_spring_contracts(self):
        """A stretched spring (dist=0.2, rest=0.1) should contract."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=300)
        final_dist = float(get_distance(final, c0, c1))
        assert abs(final_dist - 0.1) < 0.01, (
            f"Stretched spring did not converge: final dist={final_dist}, expected ~0.1")

    def test_compressed_spring_expands(self):
        """A compressed spring (dist=0.05, rest=0.1) should push apart."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.05, 1.0]))
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=300)
        final_dist = float(get_distance(final, c0, c1))
        assert abs(final_dist - 0.1) < 0.01, (
            f"Compressed spring did not expand: final dist={final_dist}, expected ~0.1")

    def test_already_at_rest_stays(self):
        """A spring at rest length (no velocity) should stay put."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.1, 1.0]))
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=100)
        final_dist = float(get_distance(final, c0, c1))
        assert abs(final_dist - 0.1) < 1e-4, (
            f"Spring at rest drifted: final dist={final_dist}")


# ----------------------------------------------------------------------
# Momentum conservation — the critical property
# ----------------------------------------------------------------------

class TestMomentumConservation:
    """Impulse-based constraints must preserve total momentum (Newton's 3rd law)."""

    def test_free_floating_preserves_momentum(self):
        """Free-floating bonded pair (no gravity) → total momentum stays zero."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        _, traj = run_sim(state, params, n_steps=500)

        # Compute momentum at each timestep
        m = 1.0 / traj.circle.inverse_mass[:, [c0, c1]]  # [T, 2]
        v = traj.circle.velocity[:, [c0, c1]]             # [T, 2, 2]
        momenta = jnp.sum(v * m[:, :, None], axis=1)      # [T, 2]

        max_p = float(jnp.max(jnp.abs(momenta)))
        assert max_p < 1e-3, (
            f"Momentum not conserved: max |p|={max_p}. Impulse-based solver should "
            f"preserve mass-weighted zero-sum of velocities.")

    def test_initial_velocity_preserves_momentum(self):
        """Bonded pair with initial COM velocity → momentum preserved exactly."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        # Give both circles the same initial velocity (COM moving)
        v_init = jnp.array([0.5, 0.0])
        state = state.replace(
            circle=state.circle.replace(
                velocity=state.circle.velocity.at[c0].set(v_init).at[c1].set(v_init),
            ),
        )
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        p_initial = get_total_momentum(state, [c0, c1])
        _, traj = run_sim(state, params, n_steps=500)

        m = 1.0 / traj.circle.inverse_mass[:, [c0, c1]]
        v = traj.circle.velocity[:, [c0, c1]]
        momenta = jnp.sum(v * m[:, :, None], axis=1)

        # Momentum at every step should equal initial momentum
        error = jnp.max(jnp.abs(momenta - p_initial[None, :]))
        assert float(error) < 1e-3, (
            f"Momentum drifted from initial: max error={float(error)}")

    def test_asymmetric_masses_preserves_momentum(self):
        """Unequal mass elements still have momentum conserved."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]), mass=0.05)
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]), mass=0.15)  # 3x heavier
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        _, traj = run_sim(state, params, n_steps=500)

        m = 1.0 / traj.circle.inverse_mass[:, [c0, c1]]
        v = traj.circle.velocity[:, [c0, c1]]
        momenta = jnp.sum(v * m[:, :, None], axis=1)

        max_p = float(jnp.max(jnp.abs(momenta)))
        assert max_p < 1e-3, (
            f"Momentum not conserved with asymmetric masses: max |p|={max_p}")


# ----------------------------------------------------------------------
# Damping behavior — verifies the soft constraint parameterization
# ----------------------------------------------------------------------

class TestDampingBehavior:
    """Different damping_ratio values should produce different behaviors."""

    def test_underdamped_oscillates(self):
        """damping_ratio < 1 should produce oscillation around rest length."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        # Low damping → pronounced oscillation
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1,
                                   hertz=16.0, damping_ratio=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        _, traj = run_sim(state, params, n_steps=500)
        dists = jnp.linalg.norm(
            traj.circle.position[:, c1] - traj.circle.position[:, c0], axis=-1)

        # Count sign changes of (distance - rest_length)
        diffs = dists - 0.1
        crossings = int(jnp.sum(diffs[1:] * diffs[:-1] < 0))
        assert crossings >= 4, (
            f"Underdamped spring should oscillate multiple times: {crossings} crossings")

    def test_critically_damped_no_oscillation(self):
        """damping_ratio = 1 → monotonic approach, no oscillation past rest."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1,
                                   hertz=16.0, damping_ratio=1.0)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        _, traj = run_sim(state, params, n_steps=500)
        dists = jnp.linalg.norm(
            traj.circle.position[:, c1] - traj.circle.position[:, c0], axis=-1)

        # Distance should monotonically approach rest (no overshoot below 0.1)
        min_dist = float(dists.min())
        # Allow small numerical tolerance — critical damping shouldn't undershoot much
        assert min_dist > 0.095, (
            f"Critically damped spring overshot below rest: min={min_dist}")

    def test_overdamped_slower_than_critical(self):
        """damping_ratio > 1 → even slower approach than critical."""
        # Run critical and overdamped, compare approach speeds
        def final_dist(damping):
            state, params = make_scene()
            state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
            state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
            state = set_distance_joint(state, 0, c0, c1, rest_length=0.1,
                                       hertz=16.0, damping_ratio=damping)
            state = state.replace(gravity=jnp.array([0.0, 0.0]))
            state = disable_collision(state, params, c0, c1)
            final, _ = run_sim(state, params, n_steps=50)  # short run
            return float(get_distance(final, c0, c1))

        crit_final = final_dist(1.0)
        over_final = final_dist(3.0)
        # Overdamped is slower → further from rest at same time
        assert abs(over_final - 0.1) > abs(crit_final - 0.1), (
            f"Overdamped should be slower: crit={crit_final}, over={over_final}")


# ----------------------------------------------------------------------
# Multiple simultaneous constraints
# ----------------------------------------------------------------------

class TestMultipleConstraints:
    """Multiple distance joints should work correctly together."""

    def test_triangle_of_bonded_circles(self):
        """3 circles in a triangle, all bonded → equilateral at rest."""
        state, params = make_scene(n_circles=4, n_distance_joints=4)
        # Arrange 3 circles in a stretched triangle
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state, c2 = add_circle(state, params, jnp.array([0.1, 1.2]))

        # All 3 bonds with rest=0.1
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = set_distance_joint(state, 1, c1, c2, rest_length=0.1)
        state = set_distance_joint(state, 2, c0, c2, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)
        state = disable_collision(state, params, c1, c2)
        state = disable_collision(state, params, c0, c2)

        final, _ = run_sim(state, params, n_steps=500)
        d01 = float(get_distance(final, c0, c1))
        d12 = float(get_distance(final, c1, c2))
        d02 = float(get_distance(final, c0, c2))

        # All three distances should converge toward 0.1 (equilateral)
        assert abs(d01 - 0.1) < 0.01, f"d01={d01}"
        assert abs(d12 - 0.1) < 0.01, f"d12={d12}"
        assert abs(d02 - 0.1) < 0.01, f"d02={d02}"

    def test_multiple_constraints_preserve_momentum(self):
        """Multiple constraints together still preserve total momentum."""
        state, params = make_scene(n_circles=4, n_distance_joints=4)
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state, c2 = add_circle(state, params, jnp.array([0.1, 1.2]))

        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = set_distance_joint(state, 1, c1, c2, rest_length=0.1)
        state = set_distance_joint(state, 2, c0, c2, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)
        state = disable_collision(state, params, c1, c2)
        state = disable_collision(state, params, c0, c2)

        _, traj = run_sim(state, params, n_steps=500)
        m = 1.0 / traj.circle.inverse_mass[:, [c0, c1, c2]]
        v = traj.circle.velocity[:, [c0, c1, c2]]
        momenta = jnp.sum(v * m[:, :, None], axis=1)

        max_p = float(jnp.max(jnp.abs(momenta)))
        assert max_p < 1e-3, (
            f"Momentum not conserved with multiple constraints: max |p|={max_p}")


# ----------------------------------------------------------------------
# Active/inactive masking — critical for our use case (padded arrays)
# ----------------------------------------------------------------------

class TestActiveInactive:
    """Inactive joints must NOT affect the simulation (we use padded arrays)."""

    def test_inactive_joint_no_effect(self):
        """An inactive distance joint should produce no impulse."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))

        # Set up joint but mark as INACTIVE
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1, active=False)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=300)
        # Distance should stay ~0.2 (initial) since constraint is inactive
        final_dist = float(get_distance(final, c0, c1))
        assert abs(final_dist - 0.2) < 1e-4, (
            f"Inactive joint affected simulation: dist={final_dist}")

    def test_mixed_active_inactive(self):
        """Mix of active and inactive joints: only active ones exert force."""
        state, params = make_scene(n_circles=4, n_distance_joints=4)
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        state, c2 = add_circle(state, params, jnp.array([1.0, 1.0]))  # far away
        state, c3 = add_circle(state, params, jnp.array([1.2, 1.0]))  # far away

        # Active: c0-c1 bond
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1, active=True)
        # Inactive: c2-c3 "bond" should have no effect
        state = set_distance_joint(state, 1, c2, c3, rest_length=0.05, active=False)

        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=300)

        # c0-c1 should converge to rest
        d01 = float(get_distance(final, c0, c1))
        assert abs(d01 - 0.1) < 0.01, f"Active joint failed: d01={d01}"

        # c2-c3 should stay at 0.2 (inactive constraint didn't act)
        d23 = float(get_distance(final, c2, c3))
        assert abs(d23 - 0.2) < 1e-4, f"Inactive joint acted: d23={d23}"


# ----------------------------------------------------------------------
# Numerical stability
# ----------------------------------------------------------------------

class TestNumericalStability:
    """Constraint must not produce NaN/Inf under reasonable conditions."""

    def test_no_nan_under_extreme_stretch(self):
        """10x stretched spring shouldn't explode."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([1.0, 1.0]))  # 10x stretched
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=500)
        has_nan = bool(jnp.any(jnp.isnan(final.circle.position)))
        has_inf = bool(jnp.any(jnp.isinf(final.circle.position)))
        assert not has_nan, "NaN in positions after extreme stretch"
        assert not has_inf, "Inf in positions after extreme stretch"

    def test_stiff_spring_stable(self):
        """High-frequency spring (stiff) should not cause instability."""
        state, params = make_scene()
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state, c1 = add_circle(state, params, jnp.array([0.2, 1.0]))
        # Very stiff: hertz=60 Hz, critically damped
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1,
                                   hertz=60.0, damping_ratio=1.0)
        state = state.replace(gravity=jnp.array([0.0, 0.0]))
        state = disable_collision(state, params, c0, c1)

        final, _ = run_sim(state, params, n_steps=500)
        has_nan = bool(jnp.any(jnp.isnan(final.circle.position)))
        assert not has_nan, "Stiff spring produced NaN"

        # Stiff spring should converge quickly
        final_dist = float(get_distance(final, c0, c1))
        assert abs(final_dist - 0.1) < 0.01


# ----------------------------------------------------------------------
# With gravity: spring equilibrium
# ----------------------------------------------------------------------

class TestWithGravity:
    """Distance joint under gravity should find equilibrium."""

    def test_hanging_spring_equilibrium(self):
        """Upper circle static, lower circle hangs → spring stretches to support weight.

        Equilibrium: spring force = m*g
        For soft constraint with hertz H, effective k = m*(2π*H)², so:
        stretch = g / (2π*H)²
        """
        state, params = make_scene()
        # Upper circle: static (inverse_mass=0)
        state, c0 = add_circle(state, params, jnp.array([0.0, 1.0]))
        state = state.replace(
            circle=state.circle.replace(
                inverse_mass=state.circle.inverse_mass.at[c0].set(0.0),
            ),
        )
        # Lower circle: hangs below
        state, c1 = add_circle(state, params, jnp.array([0.0, 0.9]), mass=0.05)
        state = set_distance_joint(state, 0, c0, c1, rest_length=0.1,
                                   hertz=16.0, damping_ratio=1.0)  # critical damping for clean equilibrium
        state = disable_collision(state, params, c0, c1)
        # Keep gravity from create_empty_sim default

        final, _ = run_sim(state, params, n_steps=1000)  # long run to reach equilibrium
        final_dist = float(get_distance(final, c0, c1))

        # Expected stretch: g / (2π*H)² = 9.81 / (2π*16)² ≈ 0.00097
        # So equilibrium distance ≈ 0.1 + 0.00097 ≈ 0.101
        expected_stretch = 9.81 / (2 * jnp.pi * 16.0) ** 2
        expected_dist = 0.1 + float(expected_stretch)
        assert abs(final_dist - expected_dist) < 0.002, (
            f"Hanging spring equilibrium: expected ~{expected_dist:.4f}, got {final_dist:.4f}")
