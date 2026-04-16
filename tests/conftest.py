"""Shared fixtures and helpers for Jax2D tests."""
import jax
import jax.numpy as jnp

from jax2d.engine import PhysicsEngine, create_empty_sim
from jax2d.scene import add_circle_to_scene
from jax2d.sim_state import SimParams, StaticSimParams


def make_scene(n_circles=4, n_distance_joints=4):
    """Create a minimal empty scene with a floor.

    Uses num_polygons=2 with num_static_fixated_polys=1 to avoid a Jax2D bug
    where zero polygon-polygon pairs crashes index construction. Only the
    floor polygon is actually used; the second is an unused placeholder far
    below the scene.
    """
    static_params = StaticSimParams(
        num_polygons=2,
        num_circles=n_circles,
        num_joints=2,              # dummy inactive joints (Jax2D requires >=1)
        num_distance_joints=n_distance_joints,
        num_thrusters=2,           # dummy inactive thrusters
        max_polygon_vertices=4,
        num_solver_iterations=10,
        solver_batch_size=2,
        do_warm_starting=True,
        num_static_fixated_polys=1,
    )
    state = create_empty_sim(static_params, add_floor=True, add_walls_and_ceiling=False)
    return state, static_params


def add_circle(state, static_params, position, mass=0.05, radius=0.03):
    """Add a circle with given mass and radius. Returns (state, circle_index)."""
    density = mass / (jnp.pi * radius ** 2)
    state, (idx, _) = add_circle_to_scene(
        state, static_params, position=position, radius=radius, density=density)
    return state, int(idx)


def set_distance_joint(state, j_idx, a_idx, b_idx, rest_length,
                       hertz=16.0, damping_ratio=0.5, active=True):
    """Configure a distance joint at index j_idx."""
    dj = state.distance_joint
    return state.replace(
        distance_joint=dj.replace(
            a_index=dj.a_index.at[j_idx].set(a_idx),
            b_index=dj.b_index.at[j_idx].set(b_idx),
            rest_length=dj.rest_length.at[j_idx].set(rest_length),
            hertz=dj.hertz.at[j_idx].set(hertz),
            damping_ratio=dj.damping_ratio.at[j_idx].set(damping_ratio),
            active=dj.active.at[j_idx].set(active),
        ),
    )


def disable_collision(state, static_params, circle_a, circle_b):
    """Prevent two circles from colliding (for bonded pairs)."""
    n_poly = static_params.num_polygons
    return state.replace(
        collision_matrix=state.collision_matrix
            .at[n_poly + circle_a, n_poly + circle_b].set(False)
            .at[n_poly + circle_b, n_poly + circle_a].set(False),
    )


def run_sim(state, static_params, n_steps, dt=0.001, clip_velocity=10000.0):
    """Run simulation for n_steps, returning (final_state, trajectory).

    trajectory is a SimState pytree with leading dim n_steps containing
    the state at each step (for analyzing time series).
    """
    engine = PhysicsEngine(static_params)
    params = SimParams(dt=dt, clip_velocity=clip_velocity)
    actions = jnp.zeros(static_params.num_joints + static_params.num_thrusters)

    def step_fn(s, _):
        new_s, _ = engine.step(s, params, actions)
        return new_s, new_s

    final_state, trajectory = jax.jit(
        lambda s: jax.lax.scan(step_fn, s, None, length=n_steps)
    )(state)
    return final_state, trajectory


def get_distance(state, c0, c1):
    """Compute distance between two circles."""
    return jnp.linalg.norm(state.circle.position[c1] - state.circle.position[c0])


def get_total_momentum(state, circle_indices):
    """Compute total momentum of given circles."""
    positions = jnp.asarray(circle_indices)
    masses = 1.0 / state.circle.inverse_mass[positions]
    velocities = state.circle.velocity[positions]
    return jnp.sum(velocities * masses[:, None], axis=0)
