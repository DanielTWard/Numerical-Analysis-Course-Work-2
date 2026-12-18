###############################################################################
# Description: Finite-difference schemes for the linearised shallow-water equations
###############################################################################

import numpy as np


def ForwardBackward(stateLevels, dt, dx, g, H):
    '''
    Advances the co-located linearised shallow-water equations by one
    forward-backward step.

    Height is updated first using the old velocity, then velocity is updated
    using the new height, as in equations 2.27 and 2.28. Both variables are
    stored at x_j and periodic boundary conditions are applied.

    Parameters:
        stateLevels (list): A list containing the latest (u, h) pair of 1darrays.
                            The list is updated in place and retains one time level.
        dt (float): Time step.
        dx (float): Grid spacing.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
    Returns:
        None
    '''
    uOld, hOld = stateLevels[-1]
    hNew = hOld - (H * dt / (2 * dx)) * (
        np.roll(uOld, -1) - np.roll(uOld, 1)
    )
    uNew = uOld - (g * dt / (2 * dx)) * (
        np.roll(hNew, -1) - np.roll(hNew, 1)
    )

    stateLevels.append((uNew, hNew))
    stateLevels.pop(0)
    return None


def ForwardBackwardStaggered(stateLevels, dt, dx, g, H):
    '''
    Advances the linearised shallow-water equations by one forward-backward
    step on a C-grid.

    Height is updated first using the old velocity, then velocity is updated
    using the new height, as in equations 2.24 and 2.25. Height h[j] is at x_j
    and velocity u[j] is at x_(j+1/2), with periodic boundary conditions.

    Parameters:
        stateLevels (list): A list containing the latest (u, h) pair of 1darrays.
                            The list is updated in place and retains one time level.
        dt (float): Time step.
        dx (float): Grid spacing.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
    Returns:
        None
    '''
    uOld, hOld = stateLevels[-1]
    hNew = hOld - (H * dt / dx) * (uOld - np.roll(uOld, 1))
    uNew = uOld - (g * dt / dx) * (np.roll(hNew, -1) - hNew)

    stateLevels.append((uNew, hNew))
    stateLevels.pop(0)
    return None


def BTCSStaggered(stateLevels, dt, dx, g, H):
    '''
    Advances the linearised shallow-water equations by one implicit BTCS step
    on a periodic C-grid.

    Height h[j] is at x_j and velocity u[j] is at x_(j+1/2). The coupled
    implicit equations are assembled into a matrix system and solved directly.

    Parameters:
        stateLevels (list): A list containing the latest (u, h) pair of 1darrays.
                            The list is updated in place and retains one time level.
        dt (float): Time step.
        dx (float): Grid spacing.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
    Returns:
        None
    '''
    uOld, hOld = stateLevels[-1]
    nx = len(hOld)

    identity = np.eye(nx)
    indices = np.arange(nx)

    forwardDifference = np.zeros((nx, nx))
    forwardDifference[indices, indices] = -1
    forwardDifference[indices, (indices + 1) % nx] += 1

    backwardDifference = np.zeros((nx, nx))
    backwardDifference[indices, indices] = 1
    backwardDifference[indices, (indices - 1) % nx] -= 1

    # Solve the coupled BTCS equations for [u^(n+1), h^(n+1)].
    system = np.block([
        [identity, (g * dt / dx) * forwardDifference],
        [(H * dt / dx) * backwardDifference, identity],
    ])
    rhs = np.concatenate((uOld, hOld))
    solution = np.linalg.solve(system, rhs)
    uNew, hNew = solution[:nx], solution[nx:]

    stateLevels.append((uNew, hNew))
    stateLevels.pop(0)
    return None


def SemiImplicitLinearStaggered(stateLevels, dt, dx, g, H):
    '''Advance the linearised shallow-water equations semi-implicitly on a C-grid.'''
    uOld, hOld = stateLevels[-1]
    nx = len(hOld)
    indices = np.arange(nx)
    courantSquared = g * H * dt ** 2 / dx ** 2

    system = np.eye(nx)
    system[indices, indices] += 2 * courantSquared
    system[indices, (indices - 1) % nx] -= courantSquared
    system[indices, (indices + 1) % nx] -= courantSquared
    divergence = (uOld - np.roll(uOld, 1)) / dx
    rhs = hOld - dt * H * divergence
    hNew = np.linalg.solve(system, rhs)
    uNew = uOld - (g * dt / dx) * (np.roll(hNew, -1) - hNew)

    stateLevels.append((uNew, hNew))
    stateLevels.pop(0)
    return None


def SemiImplicitNonlinearStaggered(stateLevels, dt, dx, g):
    '''
    Advance the nonlinear shallow-water equations semi-implicitly on a C-grid.

    Advective derivatives use first-order upwind differences selected from the
    local velocity sign. Gravity-wave terms are implicit in the height solve.
    '''
    uOld, hOld = stateLevels[-1]
    if uOld.shape != hOld.shape:
        raise ValueError("Staggered velocity and height arrays must have equal shape.")
    if np.any(hOld <= 0):
        raise ValueError("Water depth must remain positive.")

    nx = len(hOld)
    indices = np.arange(nx)
    duDx = np.where(
        uOld >= 0,
        uOld - np.roll(uOld, 1),
        np.roll(uOld, -1) - uOld
    ) / dx
    uStar = uOld - dt * uOld * duDx

    uBar = 0.5 * (uOld + np.roll(uOld, 1))
    dhDx = np.where(
        uBar >= 0,
        hOld - np.roll(hOld, 1),
        np.roll(hOld, -1) - hOld
    ) / dx
    duStarDx = (uStar - np.roll(uStar, 1)) / dx
    a = hOld - dt * uBar * dhDx - dt * hOld * duStarDx

    courantSquared = g * dt ** 2 * hOld / dx ** 2
    B = np.eye(nx)
    B[indices, indices] += 2 * courantSquared
    B[indices, (indices - 1) % nx] -= courantSquared
    B[indices, (indices + 1) % nx] -= courantSquared
    hNew = np.linalg.solve(B, a)
    uNew = uStar - (g * dt / dx) * (np.roll(hNew, -1) - hNew)

    stateLevels.append((uNew, hNew))
    stateLevels.pop(0)
    return None
