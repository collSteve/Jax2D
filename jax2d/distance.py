"""Soft distance constraint solver (Box2D v3 style).

Implements Erin Catto's soft constraint formulation for distance joints
between circles. Uses frequency (Hz) and damping ratio instead of raw
spring stiffness, providing unconditional stability and mass-independent
behavior.

Reference: Erin Catto, "Soft Constraints", GDC 2011
           Box2D v3 source: b2SolveDistanceJoint, b2MakeSoft
"""

import jax
import jax.numpy as jnp
from jax2d.sim_state import RigidBody, DistanceJoint, SimParams
from jax2d.maths import zero_to_one


def resolve_distance_joint_warm_start(
    a: RigidBody,
    b: RigidBody,
    joint: DistanceJoint,
):
    """Re-apply accumulated impulse from previous frame for warm-starting.

    Warm-starting dramatically reduces solver oscillation by starting
    from the previous frame's converged solution.
    """
    should_resolve = joint.active & a.active & b.active & jnp.logical_not(
        (a.inverse_mass == 0) & (b.inverse_mass == 0)
    )

    # Compute axis direction (a → b)
    separation = b.position - a.position
    dist = jnp.sqrt(jnp.sum(separation ** 2) + 1e-12)
    axis = separation / dist

    # Re-apply accumulated impulse along axis
    impulse_vec = joint.acc_impulse * axis
    a_dv = -a.inverse_mass * impulse_vec
    b_dv = b.inverse_mass * impulse_vec

    rvals = (a_dv, b_dv)
    return jax.tree.map(
        lambda x: jax.lax.select(should_resolve, x, jnp.zeros_like(x)), rvals
    )


def resolve_distance_joint(
    a: RigidBody,
    b: RigidBody,
    joint: DistanceJoint,
    sim_params: SimParams,
):
    """One solver iteration for a soft distance constraint.

    Uses Box2D v3's soft constraint formulation (b2MakeSoft):
        impulse = -massScale * axialMass * (Cdot + biasRate * C)
                  - impulseScale * accumulatedImpulse

    Where:
        C = |separation| - rest_length  (constraint error)
        Cdot = relative velocity along axis  (velocity error)
        biasRate, massScale, impulseScale = f(hertz, damping_ratio, dt)

    This is unconditionally stable (implicit spring treatment) and
    mass-independent (hertz and damping_ratio don't depend on body masses).
    """
    should_resolve = joint.active & a.active & b.active & jnp.logical_not(
        (a.inverse_mass == 0) & (b.inverse_mass == 0)
    )

    # Compute axis direction (a → b)
    separation = b.position - a.position
    dist = jnp.sqrt(jnp.sum(separation ** 2) + 1e-12)
    axis = separation / dist

    # Constraint error: positive = stretched, negative = compressed
    c_error = dist - joint.rest_length

    # Velocity error along axis
    relative_vel = b.velocity - a.velocity
    cdot = jnp.dot(relative_vel, axis)

    # Effective mass along axis (no inertia terms for center-to-center)
    sum_inv_mass = a.inverse_mass + b.inverse_mass
    axial_mass = 1.0 / zero_to_one(sum_inv_mass)

    # Box2D v3 soft constraint parameters (b2MakeSoft)
    dt = sim_params.dt
    omega = 2.0 * jnp.pi * joint.hertz
    a1 = 2.0 * joint.damping_ratio + dt * omega
    a2 = dt * omega * a1
    a3 = 1.0 / (1.0 + a2)

    bias_rate = omega / zero_to_one(a1)
    mass_scale = a2 * a3
    impulse_scale = a3

    # Soft constraint impulse (scalar, along axis)
    impulse = (
        -mass_scale * axial_mass * (cdot + bias_rate * c_error)
        - impulse_scale * joint.acc_impulse
    )

    # Apply impulse along axis (equal and opposite → momentum conserved)
    impulse_vec = impulse * axis
    a_dv = -a.inverse_mass * impulse_vec
    b_dv = b.inverse_mass * impulse_vec

    new_acc_impulse = joint.acc_impulse + impulse

    rvals = (a_dv, b_dv, new_acc_impulse)
    return jax.tree.map(
        lambda x: jax.lax.select(should_resolve, x, jnp.zeros_like(x)), rvals
    )
