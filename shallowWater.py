###############################################################################
# Description: Generate plots for the shallow-water report
###############################################################################

import os

import matplotlib.pyplot as plt
import numpy as np

from helpers import (
    cosBell, cosBell_0_05, gridScaleOscillation, shallowWaterExact, zero,
)
from schemes import (
    BTCSStaggered, ForwardBackward, ForwardBackwardStaggered,
    SemiImplicitNonlinearStaggered,
)
from shallowTests import (
    error, l2ErrorByCourant, l2ErrorByDx, l2error,
)


_PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")


def plotExactEvolution(nx=20, g=10.0, H=0.1, xLim=(0, 1),
                       times=tuple(np.linspace(0.0, 1.0, 101))):
    '''Plot exact height and velocity as space-time colour maps.'''
    domainLength = xLim[1] - xLim[0]
    x = xLim[0] + np.arange(nx) * domainLength / nx
    times = np.asarray(times)
    height = np.empty((len(times), nx))
    velocity = np.empty((len(times), nx))

    for i, t in enumerate(times):
        velocity[i], height[i] = shallowWaterExact(
            x, t, zero, cosBell_0_05, g, H, domainLength
        )

    figHeight, axHeight = plt.subplots()
    heightMap = axHeight.pcolormesh(x, times, height, shading="auto",
                                    cmap="viridis")
    axHeight.set_xlabel("x")
    axHeight.set_ylabel("Time t")
    axHeight.set_title("Exact shallow-water wave height")
    axHeight.set_xlim(xLim)
    axHeight.set_ylim(times[0], times[-1])
    figHeight.colorbar(heightMap, ax=axHeight, label="Wave height h")

    figVelocity, axVelocity = plt.subplots()
    velocityMap = axVelocity.pcolormesh(x, times, velocity, shading="auto",
                                        cmap="viridis")
    axVelocity.set_xlabel("x")
    axVelocity.set_ylabel("Time t")
    axVelocity.set_title("Exact shallow-water velocity")
    axVelocity.set_xlim(xLim)
    axVelocity.set_ylim(times[0], times[-1])
    figVelocity.colorbar(velocityMap, ax=axVelocity, label="Velocity u")

    os.makedirs(_PLOTS_DIR, exist_ok=True)
    figHeight.savefig(os.path.join(_PLOTS_DIR, "exactWaveHeight.pdf"))
    figVelocity.savefig(os.path.join(_PLOTS_DIR, "exactWaveVelocity.pdf"))
    plt.close(figHeight)
    plt.close(figVelocity)


def plotNumericalHeightByCourant(nx=20, g=10.0, H=0.1, xLim=(0, 1),
                                 endTime=None,
                                 courantValues=(0.2, 0.4, 0.6, 0.8, 1, 1.2)):
    '''
    Plot exact and numerical height for each scheme over a range of Courant
    numbers, with a subplot for each Courant number.
    '''
    domainLength = xLim[1] - xLim[0]
    dx = domainLength / nx
    waveSpeed = np.sqrt(g * H)
    if endTime is None:
        endTime = domainLength / waveSpeed
    schemes = (
        (ForwardBackward, False),
        (ForwardBackwardStaggered, True),
        (BTCSStaggered, True),
    )
    columns = 3
    rows = int(np.ceil(len(courantValues) / columns))
    exactX = xLim[0] + np.arange(nx) * dx

    os.makedirs(_PLOTS_DIR, exist_ok=True)
    for scheme, staggered in schemes:
        fig, axes = plt.subplots(
            rows, columns, figsize=(5 * columns, 3.5 * rows), squeeze=False
        )
        axesFlat = axes.ravel()

        for i, targetCourant in enumerate(courantValues):
            ax = axesFlat[i]
            dt = targetCourant * dx / waveSpeed
            nt = max(1, int(round(endTime / dt)))
            achievedEndTime = nt * dt
            actualCourant = waveSpeed * dt / dx
            xH = exactX
            xU = xH + 0.5 * dx if staggered else xH.copy()
            initialState = (zero(xU), cosBell_0_05(xH))
            stateLevels = [(initialState[0].copy(), initialState[1].copy())]

            for _ in range(nt):
                scheme(stateLevels, dt, dx, g, H)

            _, exactAtAchievedTime = shallowWaterExact(
                exactX, achievedEndTime, zero, cosBell_0_05, g, H,
                domainLength
            )
            ax.plot(exactX, exactAtAchievedTime, "k--", label="Exact")
            ax.plot(xH, stateLevels[-1][1], color="C0", label="Numerical")
            ax.set_title(f"C = {actualCourant:.12g}")
            ax.set_xlim(xLim)
            ax.set_xlabel("x")
            ax.set_ylabel("Wave height h")

        for ax in axesFlat[len(courantValues):]:
            ax.set_visible(False)

        axesFlat[0].legend()
        fig.suptitle(f"{scheme.__name__}: height")
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                _PLOTS_DIR,
                f"heightByCourant{scheme.__name__}.pdf"
            )
        )
        plt.close(fig)


def plotNumericalHeightByTime(nx=20, g=10.0, H=0.1, xLim=(0, 1),
                              endTime=None, courant=0.2,
                              timeValues=None, schemes=None,
                              initH=cosBell_0_05, suffix="",
                              includePeriodicEndpoint=False):
    '''
    Plot exact and numerical height snapshots over one wave period for the
    requested schemes, using a fixed target Courant number. Optionally show
    the periodic endpoint as a copy of the first grid point.
    '''
    domainLength = xLim[1] - xLim[0]
    dx = domainLength / nx
    waveSpeed = np.sqrt(g * H)
    if endTime is None:
        endTime = domainLength / waveSpeed
    if timeValues is None:
        timeValues = np.linspace(0.0, endTime, 6)
    if schemes is None:
        schemes = (
            (ForwardBackward, False),
            (ForwardBackwardStaggered, True),
        )
    conditionLabel = f" ({suffix})" if suffix else ""
    columns = 3
    rows = int(np.ceil(len(timeValues) / columns))
    xH = xLim[0] + np.arange(nx) * dx

    os.makedirs(_PLOTS_DIR, exist_ok=True)
    for schemeConfig in schemes:
        scheme, staggered = schemeConfig
        fig, axes = plt.subplots(
            rows, columns, figsize=(5 * columns, 3.5 * rows), squeeze=False
        )
        axesFlat = axes.ravel()
        xU = xH + 0.5 * dx if staggered else xH.copy()

        for i, t in enumerate(timeValues):
            ax = axesFlat[i]
            initialState = (zero(xU), initH(xH))
            stateLevels = [(initialState[0].copy(), initialState[1].copy())]
            if t > 0:
                nt = max(1, int(round(t * waveSpeed / (courant * dx))))
                dt = t / nt
                for _ in range(nt):
                    scheme(stateLevels, dt, dx, g, H)

            _, exactHeight = shallowWaterExact(
                xH, t, zero, initH, g, H, domainLength
            )
            numericalHeight = stateLevels[-1][1]
            if includePeriodicEndpoint:
                plotX = np.append(xH, xLim[1])
                exactHeight = np.append(exactHeight, exactHeight[0])
                numericalHeight = np.append(numericalHeight, numericalHeight[0])
            else:
                plotX = xH
            ax.plot(plotX, exactHeight, "k--", label="Exact")
            ax.plot(plotX, numericalHeight, color="C0", label="Numerical")
            ax.set_title(f"t = {t:.4f}")
            ax.set_xlim(xLim)
            ax.set_xlabel("x")
            ax.set_ylabel("Wave height h")

        for ax in axesFlat[len(timeValues):]:
            ax.set_visible(False)

        axesFlat[0].legend()
        fig.suptitle(
            f"{scheme.__name__}: height snapshots "
            f"(C = {courant:g}){conditionLabel}"
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                _PLOTS_DIR,
                f"heightByTime{scheme.__name__}{suffix}.pdf"
            )
        )
        plt.close(fig)


def plotNumericalHeightHeatMaps(courant=0.8, nx=20, g=10.0, H=0.1,
                                xLim=(0, 1), startTime=0.0, endTime=1.0,
                                numericalOutFile="numericalHeightHeatMapsCourant08.pdf",
                                differenceOutFile="heightDifferenceHeatMapsCourant08.pdf"):
    '''Plot numerical and exact height fields and their errors for three schemes.'''
    domainLength = xLim[1] - xLim[0]
    dx = domainLength / nx
    waveSpeed = np.sqrt(g * H)
    dt = courant * dx / waveSpeed
    startSteps = int(round(startTime / dt))
    nt = max(1, int(round((endTime - startTime) / dt)))
    times = (startSteps + np.arange(nt + 1)) * dt
    xH = xLim[0] + np.arange(nx) * dx

    schemeConfigs = (
        ("Co-located forward--backward", ForwardBackward, False),
        ("Staggered forward--backward", ForwardBackwardStaggered, True),
        ("Staggered BTCS", BTCSStaggered, True),
    )
    heightEvolution = []

    for _, scheme, staggered in schemeConfigs:
        xU = xH + 0.5 * dx if staggered else xH.copy()
        stateLevels = [(zero(xU), cosBell_0_05(xH))]
        for _ in range(startSteps):
            scheme(stateLevels, dt, dx, g, H)
        heights = np.empty((nt + 1, nx))
        heights[0] = stateLevels[-1][1]
        for n in range(nt):
            scheme(stateLevels, dt, dx, g, H)
            heights[n + 1] = stateLevels[-1][1]
        heightEvolution.append(heights)

    exactHeight = np.empty((nt + 1, nx))
    for n, t in enumerate(times):
        _, exactHeight[n] = shallowWaterExact(
            xH, t, zero, cosBell_0_05, g, H, domainLength
        )

    differences = [heights - exactHeight for heights in heightEvolution]
    differenceLimit = max(
        np.max(np.abs(difference)) for difference in differences
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), sharex=True, sharey=True
    )
    heatMaps = []
    panels = [
        (title, difference)
        for (title, _, _), difference in zip(schemeConfigs, differences)
    ]
    for ax, (title, heights) in zip(axes.ravel(), panels):
        heatMap = ax.pcolormesh(
            xH, times, heights, shading="auto", cmap="RdBu_r",
            vmin=-differenceLimit, vmax=differenceLimit
        )
        heatMaps.append(heatMap)
        ax.set_title(title)
        ax.set_xlim(xLim)
        ax.set_ylim(times[0], times[-1])
        ax.set_xlabel("x")
        ax.set_ylabel("Time t")

    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    axes[0, 1].tick_params(labelbottom=True)

    fig.suptitle(
        f"Numerical error from exact solution: target C = {courant:g}, "
        f"actual C = {waveSpeed * dt / dx:.6g}"
    )
    fig.subplots_adjust(right=0.86)
    colourAxis = fig.add_axes([0.88, 0.15, 0.02, 0.70])
    fig.colorbar(
        heatMaps[0], cax=colourAxis, label="Numerical error from exact solution"
    )
    fig.savefig(
        os.path.join(_PLOTS_DIR, differenceOutFile)
    )
    plt.close(fig)

    numericalPanels = [
        (title, heights)
        for (title, _, _), heights in zip(schemeConfigs, heightEvolution)
    ] + [("Exact", exactHeight)]
    numericalLimit = max(
        np.max(np.abs(heights)) for _, heights in numericalPanels
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), sharex=True, sharey=True, squeeze=False
    )
    numericalHeatMaps = []
    for ax, (title, heights) in zip(axes.ravel(), numericalPanels):
        heatMap = ax.pcolormesh(
            xH, times, heights, shading="auto", cmap="viridis",
            vmin=-numericalLimit, vmax=numericalLimit
        )
        numericalHeatMaps.append(heatMap)
        ax.set_title(title)
        ax.set_xlim(xLim)
        ax.set_ylim(times[0], times[-1])
        ax.set_xlabel("x")
        ax.set_ylabel("Time t")
    for ax in axes.ravel()[len(numericalPanels):]:
        ax.set_visible(False)
    fig.suptitle(
        f"Numerical height: target C = {courant:g}, "
        f"actual C = {waveSpeed * dt / dx:.6g}"
    )
    fig.subplots_adjust(right=0.86)
    colourAxis = fig.add_axes([0.88, 0.15, 0.02, 0.70])
    fig.colorbar(
        numericalHeatMaps[0], cax=colourAxis, label="Height perturbation"
    )
    fig.savefig(
        os.path.join(_PLOTS_DIR, numericalOutFile)
    )
    plt.close(fig)


def plotNonlinearCosBellHeightOverTime():
    '''Plot nonlinear staggered semi-implicit height as a space-time heat map.'''
    dx = 0.01
    domainLength = 1.0
    nx = int(round(domainLength / dx))
    g = 10.0
    dt = 0.01
    endTime = 1.0
    nt = int(round(endTime / dt))
    x = np.arange(nx) * dx
    perturbation = cosBell(x, domainLength / 4, 3 * domainLength / 4)
    state = [(zero(x), 0.1 + 0.1 * perturbation)]
    heights = np.empty((nt + 1, nx))
    heights[0] = state[-1][1]
    for step in range(1, nt + 1):
        SemiImplicitNonlinearStaggered(state, dt, dx, g)
        heights[step] = state[-1][1]

    times = np.arange(nt + 1) * dt
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.pcolormesh(x, times, heights, shading="nearest", cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")
    ax.set_title("Nonlinear semi-implicit height: cosine-bell initial height")
    fig.colorbar(image, ax=ax, label="Height h")
    fig.tight_layout()
    fig.savefig(os.path.join(_PLOTS_DIR, "nonlinearCosBellHeightOverTime.pdf"))
    plt.close(fig)


def nonlinearExactLinearError(gravityCourant, advectiveCourant):
    '''Height ell_2 error divided by H against the exact linear solution.'''
    dx = 0.01
    domainLength = 1.0
    nx = int(round(domainLength / dx))
    g = 10.0
    dt = 0.01
    endTime = 1.0
    nt = int(round(endTime / dt))
    meanDepth = gravityCourant ** 2 * dx ** 2 / (g * dt ** 2)
    meanVelocity = advectiveCourant * dx / dt
    xH = np.arange(nx) * dx
    xU = (np.arange(nx) + 0.5) * dx

    def initialVelocity(x):
        return meanVelocity * cosBell(x, domainLength / 4, 3 * domainLength / 4)

    def initialHeight(_):
        return np.zeros(nx)

    nonlinearState = [(initialVelocity(xU), np.full(nx, meanDepth))]
    for _ in range(nt):
        SemiImplicitNonlinearStaggered(
            nonlinearState, dt, dx, g
        )

    _, nonlinearHeight = nonlinearState[-1]
    _, exactHeightPerturbation = shallowWaterExact(
        xH, endTime, initialVelocity, initialHeight, g, meanDepth, domainLength
    )
    exactHeight = meanDepth + exactHeightPerturbation
    difference = nonlinearHeight - exactHeight
    return np.sqrt(np.sum(difference ** 2)) / meanDepth


def plotNonlinearCourantErrorHeatMap():
    '''Compare nonlinear staggered solutions against exact linear solutions.'''
    gravityCourants = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
    advectiveCourants = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
    errors = np.empty((len(advectiveCourants), len(gravityCourants)))
    for i, advectiveCourant in enumerate(advectiveCourants):
        for j, gravityCourant in enumerate(gravityCourants):
            errors[i, j] = nonlinearExactLinearError(
                gravityCourant, advectiveCourant
            )

    fig, ax = plt.subplots(figsize=(8, 5))
    positiveErrors = errors[errors > 0]
    colourNorm = plt.matplotlib.colors.LogNorm(
        vmin=positiveErrors.min(), vmax=positiveErrors.max()
    )
    image = ax.pcolormesh(
        gravityCourants, advectiveCourants, errors,
        shading="nearest", cmap="magma", norm=colourNorm
    )
    ax.set_xlabel(r"Gravity-wave Courant number $C_g$")
    ax.set_ylabel(r"Advective Courant number $C_a$")
    ax.set_title(r"Normalised height $\ell_2$ error: nonlinear scheme versus exact linear solution")
    ax.set_yscale("log")
    fig.colorbar(image, ax=ax, label=r"Height $\ell_2$ error / $H$")
    fig.tight_layout()
    fig.savefig(os.path.join(_PLOTS_DIR, "nonlinearCourantErrorHeatMap.pdf"))
    plt.close(fig)


def plotUniformVelocityHeightOverTime():
    '''For g=0 and u=1, plot the height space-time heat map.'''
    domainLength = 1.0
    dx = 0.01
    nx = int(round(domainLength / dx))
    dt = 0.01
    nt = int(round(1.0 / dt))
    x = np.arange(nx) * dx
    initialHeight = 1.0 + 0.5 * cosBell(
        x, domainLength / 4, 3 * domainLength / 4
    )
    state = [(np.ones(nx), initialHeight.copy())]
    heights = np.empty((nt + 1, nx))
    heights[0] = initialHeight
    for step in range(1, nt + 1):
        SemiImplicitNonlinearStaggered(state, dt, dx, 0.0)
        heights[step] = state[-1][1]

    times = np.arange(nt + 1) * dt
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.pcolormesh(x, times, heights, shading="nearest", cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")
    ax.set_title(r"$g=0$, $u=1$: height evolution")
    fig.colorbar(image, ax=ax, label="Height h")
    fig.tight_layout()
    fig.savefig(os.path.join(_PLOTS_DIR, "nonlinearUniformVelocityHeightOverTime.pdf"))
    plt.close(fig)


def plotUniformHeightVelocityOverTime():
    '''For g=0 and initial h=1, plot the Burgers velocity space-time heat map.'''
    dx = 0.01
    domainLength = 1.0
    nx = int(round(domainLength / dx))
    dt = 0.002
    endTime = 1.0
    nt = int(round(endTime / dt))
    x = np.arange(nx) * dx
    faceLocations = x + 0.5 * dx
    initialVelocity = np.sin(2 * np.pi * faceLocations)
    state = [(initialVelocity.copy(), np.ones(nx))]
    velocities = np.empty((nt + 1, nx))
    velocities[0] = initialVelocity
    for step in range(1, nt + 1):
        SemiImplicitNonlinearStaggered(state, dt, dx, 0.0)
        velocities[step] = state[-1][0]

    times = np.arange(nt + 1) * dt
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.pcolormesh(
        faceLocations, times, velocities, shading="nearest", cmap="RdBu_r"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("Time t")
    ax.set_ylim(0, endTime)
    ax.set_title(r"$g=0$, $h(x,0)=1$: velocity evolution")
    fig.colorbar(image, ax=ax, label="Velocity u")
    fig.tight_layout()
    fig.savefig(os.path.join(_PLOTS_DIR, "nonlinearUniformHeightVelocityOverTime.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    g = 10.0
    H = 0.1
    xLim = (0, 1)
    nx = 20
    dx = 0.05
    schemes = (
        (ForwardBackward, False),
        (ForwardBackwardStaggered, True),
        (BTCSStaggered, True),
    )
    plotExactEvolution(nx=100, g=g, H=H, times=np.linspace(0.0, 1.0, 101))
    plotNumericalHeightByCourant(nx=nx, g=g, H=H)
    plotNumericalHeightByTime(nx=nx, g=g, H=H, courant=0.5)
    plotNumericalHeightByTime(nx=nx, g=g, H=H, courant=0.5,
                              schemes=((BTCSStaggered, True),))
    plotNumericalHeightHeatMaps(
        courant=0.8, nx=nx, g=g, H=H, startTime=0.0, endTime=1.0,
        numericalOutFile="numericalHeightHeatMapsCourant08.pdf",
        differenceOutFile="heightDifferenceHeatMapsCourant08.pdf"
    )
    plotNumericalHeightHeatMaps(
        courant=0.8, nx=nx, g=g, H=H, startTime=100.0, endTime=101.0,
        numericalOutFile="numericalHeightHeatMapsCourant08To101.pdf",
        differenceOutFile="heightDifferenceHeatMapsCourant08To101.pdf"
    )
    gridScaleDx = 0.25
    gridScaleNx = int(round((xLim[1] - xLim[0]) / gridScaleDx))
    gridScaleHeight = lambda x: gridScaleOscillation(x, gridScaleDx, xLim[0])
    gridScaleCourant = 0.5
    gridScaleEndTime = 5 * gridScaleCourant * gridScaleDx / np.sqrt(g * H)
    plotNumericalHeightByTime(
        nx=gridScaleNx, g=g, H=H, endTime=gridScaleEndTime,
        courant=gridScaleCourant,
        timeValues=np.linspace(0.0, gridScaleEndTime, 6),
        initH=gridScaleHeight, suffix="GridScale", includePeriodicEndpoint=True
    )
    gridScaleErrorEndTime = 2.0
    error(
        zero, gridScaleHeight,
        (
            (ForwardBackward, False),
            (ForwardBackwardStaggered, True),
        ),
        "l2ErrorOverTimeGridScaleForwardBackward.pdf", l2error,
        r"$\ell_2$ error", nx=gridScaleNx,
        nt=int(round(gridScaleErrorEndTime * np.sqrt(g * H) /
                     (gridScaleCourant * gridScaleDx))),
        g=g, H=H,
        endTime=gridScaleErrorEndTime,
        xLim=xLim
    )
    errorCourant = 0.5
    for errorEndTime in (1.0, 100.0):
        error(
            zero, cosBell_0_05, schemes,
            f"l2ErrorOverTimeTo{errorEndTime:g}.pdf", l2error,
            r"$\ell_2$ error", nx=nx,
            nt=int(round(errorEndTime * np.sqrt(g * H) /
                         (errorCourant * dx))), g=g, H=H,
            endTime=errorEndTime, xLim=xLim
        )
    l2ErrorByCourant(
        zero, cosBell_0_05, schemes, "l2ErrorByCourant.pdf",
        nx=nx, courantValues=tuple(0.2 * i for i in range(1, 16)),
        g=g, H=H, endTime=10.0,
        xLim=xLim, yLim=(0.1, 100)
    )
    l2ErrorByDx(
        zero, cosBell_0_05, schemes, "l2ErrorByDx.pdf",
        nxValues=(3, 4, 6, 12, 24, 48, 72, 96, 120), courant=0.5, g=g, H=H,
        endTime=(xLim[1] - xLim[0]) / np.sqrt(g * H), xLim=xLim
    )
    plotNonlinearCosBellHeightOverTime()
    plotNonlinearCourantErrorHeatMap()
    plotUniformVelocityHeightOverTime()
    plotUniformHeightVelocityOverTime()
