###############################################################################
# Authors: Hilary Weller <h.weller@reading.ac.uk>
# Maintained by: Daniel Ward <dtw26@ic.ac.uk>
# Description: Initial conditions and exact solutions for shallow-water tests
###############################################################################

import numpy as np

def cosBell(x, a, b):
    '''
    Returns a cosine bell shape between parameters a and b
    Author: Hilary Weller <h.weller@reading.ac.uk>
    Parameters:
        x (1darray): The x-locations for calculating the cosine bell.
        a (float): The start of the non-zero bell
        b (float): The end of the non-zero bell
    Returns:
        phi : 1darray. A cosine bell shape between x=a and x=b
    '''
    # Apply the smooth bell only inside the open interval (a, b).
    return np.where((x > a) & (x < b), 
                    0.5*(1 - np.cos(2*np.pi*(x - a)/(b-a))), 0.)

def square(x, a, b):
    '''
    Returns a square pulse between parameters a and b.
    Author: Hilary Weller <h.weller@reading.ac.uk>
    Parameters:
        x (1darray): The x-locations for calculating the pulse.
        a (float): The start of the non-zero pulse.
        b (float): The end of the non-zero pulse.
    Returns:
        phi (1darray): One inside (a, b) and zero elsewhere.
    '''
    return np.where((x > a) & (x < b), 
                    1., 0.)

def cosBell_0_05(x):
    "Cosine-bell initial conditions on [0.25, 0.75]."
    return cosBell(x, 0.25, 0.75)

def square_0_05(x):
    "Square-pulse initial conditions with a=0 and b=0.5."
    return square(x, 0, 0.5)

def zero(x):
    "Zero initial conditions."
    return np.zeros_like(x)

def gridScaleOscillation(x, dx, xOrigin=0.0):
    '''Evaluate the grid-scale cosine mode, with h[j] = (-1)**j.'''
    return np.cos(np.pi * (np.asarray(x) - xOrigin) / dx)

def shallowWaterExact(x, t, uInitial, hInitial, g, H, domainLength):
    '''
    Return the exact periodic solution of the linearised shallow-water equations.

    The initial conditions are supplied as vectorized functions of position.
    The returned velocity and height are evaluated at x. For staggered grids,
    call this function separately at the velocity and height grid locations.

    Parameters:
        x (1darray): Locations where the exact solution is evaluated.
        t (float): Time since the initial conditions.
        uInitial (callable): Initial velocity as a function of position.
        hInitial (callable): Initial height perturbation as a function of position.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        domainLength (float): Length of the periodic domain.
    Returns:
        (u, h): Exact velocity and height arrays at x.
    '''
    waveSpeed = np.sqrt(g * H)
    heightScale = np.sqrt(g / H)
    xRight = np.mod(x - waveSpeed * t, domainLength)
    xLeft = np.mod(x + waveSpeed * t, domainLength)

    uRight = uInitial(xRight)
    uLeft = uInitial(xLeft)
    hRight = hInitial(xRight)
    hLeft = hInitial(xLeft)

    u = 0.5 * (uRight + uLeft + heightScale * (hRight - hLeft))
    h = 0.5 * (hRight + hLeft + (uRight - uLeft) / heightScale)
    return u, h
