###############################################################################
# Description: Test helpers for the linearised shallow-water schemes
###############################################################################

import os

import matplotlib.pyplot as plt
import numpy as np

from helpers import shallowWaterExact


_PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
_COLOURS = ['blue', 'red', 'green', 'cyan', 'magenta', 'brown', 'purple',
            'pink', 'orange', 'gray', 'olive']


def _schemeConfig(config, defaultStaggered):
    if isinstance(config, tuple):
        return config
    return config, defaultStaggered


def initialise(initU, initH, nx, nt, g, H, endTime, xLim, staggered=False):
    '''
    Set up grids, initial fields, time step, wave Courant number, and times.

    For a staggered grid, height is at cell centres x[j] and velocity is at
    x[j] + dx/2. For a co-located grid, both variables use x[j].

    Returns dx, velocity locations, height locations, dt, Courant number,
    initial (u, h), plot colours, and time values.
    '''
    dx = (xLim[1] - xLim[0]) / nx
    xH = xLim[0] + np.arange(nx) * dx
    xU = xH + 0.5 * dx if staggered else xH.copy()
    dt = endTime / nt
    courant = np.sqrt(g * H) * dt / dx
    initialState = (initU(xU), initH(xH))
    times = np.linspace(0, endTime, nt + 1)

    return dx, xU, xH, dt, courant, initialState, _COLOURS.copy(), times


def finalise(xLabel, yLabel, outFile, xLim=None, yLim=None):
    '''
    Label and save the current plot in Coursework 2's plots directory.

    Parameters are axis labels, output filename, and optional axis limits.
    '''
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    plt.xlim(xLim)
    plt.ylim(yLim)
    plt.legend()
    os.makedirs(_PLOTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(_PLOTS_DIR, outFile))
    plt.clf()


def l2error(state, initU, initH, xU, xH, t, g, H, domain):
    '''
    Return an RMS error for the velocity and height together.

    Height error is scaled by sqrt(g/H), expressing both errors in velocity
    units, and the two mean-square errors are given equal weight.
    '''
    u, h = state
    uExact, _ = shallowWaterExact(xU, t, initU, initH, g, H, domain)
    _, hExact = shallowWaterExact(xH, t, initU, initH, g, H, domain)
    uError = u - uExact
    hError = h - hExact
    return np.sqrt(
        (np.mean(uError ** 2) + (g / H) * np.mean(hError ** 2)) / 2
    )


def error(initU, initH, schemes, outFile, version, yLabel,
          nx=40, nt=20, g=10.0, H=10, endTime=0.2, xLim=(0, 1),
          staggered=False, yLim=None):
    '''
    Plot an error measure over time for each scheme.

    version is called with the current (u, h) pair, both initial-condition
    functions, both grids, time, g, H, and domain length.
    '''
    dx = (xLim[1] - xLim[0]) / nx
    dt = endTime / nt
    times = np.linspace(0, endTime, nt + 1)
    colours = _COLOURS.copy()

    for i, config in enumerate(schemes):
        scheme, schemeStaggered = _schemeConfig(config, staggered)
        _, xU, xH, _, _, initialState, _, _ = initialise(
            initU, initH, nx, nt, g, H, endTime, xLim, schemeStaggered
        )
        errors = np.zeros(nt + 1)
        stateLevels = [(initialState[0].copy(), initialState[1].copy())]
        for n in range(nt):
            scheme(stateLevels, dt, dx, g, H)
            errors[n + 1] = version(
                stateLevels[-1], initU, initH, xU, xH, times[n + 1],
                g, H, xLim[1] - xLim[0]
            )

        plot = plt.plot if version == l2error else plt.semilogy
        plot(times, errors, colours[i % len(colours)], label=scheme.__name__)

    finalise("Time", yLabel, outFile, [0, endTime], yLim)


def courantError(initU, initH, schemes, outFile, dxs=(0.1,), dts=(0.1,),
                 g=10.0, H=10, endTime=1, xLim=(0, 1), staggered=False):
    '''Plot final-time shallow-water error against Courant number.'''
    domainLength = xLim[1] - xLim[0]

    for i, scheme in enumerate(schemes):
        courants = []
        errors = []
        for dx in dxs:
            nx = int(round(domainLength / dx))
            actualDx = domainLength / nx
            for dt in dts:
                nt = int(endTime / dt)
                if nt < 1:
                    raise ValueError("endTime must be at least one time step.")
                actualTime = nt * dt
                courant = np.sqrt(g * H) * dt / actualDx
                _, xU, xH, _, _, initialState, _, _ = initialise(
                    initU, initH, nx, nt, g, H, endTime, xLim, staggered
                )
                stateLevels = [(initialState[0].copy(), initialState[1].copy())]
                for _ in range(nt):
                    scheme(stateLevels, dt, actualDx, g, H)

                courants.append(courant)
                errors.append(l2error(
                    stateLevels[-1], initU, initH, xU, xH, actualTime,
                    g, H, domainLength
                ))

        plt.semilogy(
            courants, errors, color=_COLOURS[i % len(_COLOURS)],
            marker='o', label=scheme.__name__
        )

    finalise(
        "Courant Number", r"$l_2$ Error at $t = " + str(endTime) + "$",
        outFile
    )


def growingErrors(initU, initH, schemes, outFile, nx=40, nt=10, g=10.0,
                  H=10, endTime=0.4, xLim=(0, 1), yLim=None,
                  staggered=False):
    '''Plot the growth of the combined velocity-height error over time.'''
    dx, xU, xH, dt, courant, initialState, colours, times = initialise(
        initU, initH, nx, nt, g, H, endTime, xLim, staggered
    )
    domainLength = xLim[1] - xLim[0]

    for i, scheme in enumerate(schemes):
        errors = np.zeros(nt + 1)
        stateLevels = [(initialState[0].copy(), initialState[1].copy())]
        for n in range(nt):
            scheme(stateLevels, dt, dx, g, H)
            errors[n + 1] = l2error(
                stateLevels[-1], initU, initH, xU, xH, times[n + 1],
                g, H, domainLength
            )

        plt.semilogy(
            times, errors, color=colours[i % len(colours)],
            label=scheme.__name__
        )

    finalise("Time", r"$\ell_2$ error", outFile, [0, endTime], yLim)


def l2ErrorByCourant(initU, initH, schemes, outFile, nx=24,
                     courantValues=(0.2, 0.4, 0.6, 0.8, 1, 1.2),
                     g=10.0, H=10, endTime=None, xLim=(0, 1), yLim=None):
    '''Plot final-time l2 error for each scheme over target Courant values.'''
    domainLength = xLim[1] - xLim[0]
    dx = domainLength / nx
    waveSpeed = np.sqrt(g * H)
    if endTime is None:
        endTime = domainLength / waveSpeed

    for i, config in enumerate(schemes):
        scheme, staggered = _schemeConfig(config, False)
        courants = []
        errors = []
        for targetCourant in courantValues:
            nt = max(1, int(round(endTime * waveSpeed /
                                  (targetCourant * dx))))
            dt = endTime / nt
            actualCourant = waveSpeed * dt / dx
            _, xU, xH, _, _, initialState, _, _ = initialise(
                initU, initH, nx, nt, g, H, endTime, xLim, staggered
            )
            stateLevels = [(initialState[0].copy(), initialState[1].copy())]
            for _ in range(nt):
                scheme(stateLevels, dt, dx, g, H)

            courants.append(actualCourant)
            errors.append(l2error(
                stateLevels[-1], initU, initH, xU, xH, endTime,
                g, H, domainLength
            ))

        plt.semilogy(
            courants, errors, color=_COLOURS[i % len(_COLOURS)],
            marker='o', label=scheme.__name__
        )

    finalise(
        "Courant Number", r"$\ell_2$ error at fixed time",
        outFile, yLim=yLim
    )


def l2ErrorByDx(initU, initH, schemes, outFile, nxValues=(6, 12, 24, 48),
                courant=0.2, g=10.0, H=10, endTime=None, xLim=(0, 1)):
    '''Plot fixed-time l2 error against grid spacing at fixed Courant number.'''
    domainLength = xLim[1] - xLim[0]
    waveSpeed = np.sqrt(g * H)
    if endTime is None:
        endTime = domainLength / waveSpeed

    for i, config in enumerate(schemes):
        scheme, staggered = _schemeConfig(config, False)
        gridSpacings = []
        errors = []
        for nx in nxValues:
            dx = domainLength / nx
            nt = max(1, int(round(endTime * waveSpeed /
                                  (courant * dx))))
            dt = endTime / nt
            _, xU, xH, _, _, initialState, _, _ = initialise(
                initU, initH, nx, nt, g, H, endTime, xLim, staggered
            )
            stateLevels = [(initialState[0].copy(), initialState[1].copy())]
            for _ in range(nt):
                scheme(stateLevels, dt, dx, g, H)

            gridSpacings.append(dx)
            errors.append(l2error(
                stateLevels[-1], initU, initH, xU, xH, endTime,
                g, H, domainLength
            ))

        plt.loglog(
            gridSpacings, errors, color=_COLOURS[i % len(_COLOURS)],
            marker='o', label=scheme.__name__
        )

    referenceSpacings = np.array([
        domainLength / max(nxValues), domainLength / min(nxValues)
    ])
    plt.loglog(referenceSpacings, referenceSpacings, 'k--', label=r'$y=x$')
    plt.loglog(referenceSpacings, 100 * referenceSpacings ** 2, 'k:',
               label=r'$y=100x^2$')

    finalise(
        r"Spatial increment $\Delta x$",
        r"$\ell_2$ error at fixed time",
        outFile
    )


