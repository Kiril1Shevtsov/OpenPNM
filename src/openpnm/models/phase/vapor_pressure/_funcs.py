import numpy as np
from openpnm.models.phase import _phasedocs


__all__ = [
    "water_correlation",
    "water_iapws",
    "liquid_pure_antoine",
    "liquid_pure_lk",
]


@_phasedocs
def water_correlation(phase, T='pore.temperature', salinity='pore.salinity'):
    r"""
    Calculates vapor pressure of pure water or seawater given by [1] based on
    Raoult's law. The pure water vapor pressure is given by [2]

    Parameters
    ----------
    %(phase)s
    %(T)s
    %(salinity)s

    Returns
    -------


    Notes
    -----
     T must be in K, and S in g of salt per kg of phase, or ppt (parts per
        thousand)
    VALIDITY: 273 < T < 473 K; 0 < S < 240 g/kg;
    ACCURACY: 0.5 percent

    References
    ----------
    [1] Sharqawy M. H., Lienhard J. H., and Zubair, S. M., Desalination and
    Water Treatment, 2010.
    [2] ASHRAE handbook: Fundamentals, ASHRAE; 2005.

    """
    T = phase[T]
    if salinity in phase.keys():
        S = phase[salinity]
    else:
        S = 0
    a1 = -5.8002206E+03
    a2 = 1.3914993E+00
    a3 = -4.8640239E-02
    a4 = 4.1764768E-05
    a5 = -1.4452093E-08
    a6 = 6.5459673E+00
    Pv_w = np.exp((a1/T) + a2 + a3*T + a4*T**2 + a5*T**3 + a6*np.log(T))
    Pv_sw = Pv_w/(1+0.57357*(S/(1000-S)))
    value = Pv_sw
    return value


@_phasedocs
def water_iapws(phase, T='pore.temperature'):
    r"""
    Calculate the vapor-liquid saturation pressure of pure water using
    IAPWS-IF97 Region 4 [1].

    Parameters
    ----------
    %(phase)s
    %(T)s

    Returns
    -------
    pressure : ndarray
        Saturation pressure in Pa at each pore. Temperatures outside
        273.15 to 647.096 K (inclusive) return NaN.

    Notes
    -----
    The lower limit follows the permitted extrapolation from the 273.16 K
    triple point. For saline water use :func:`water_correlation` instead.

    References
    ----------
    [1] IAPWS R7-97(2012), Section 8.1, Eq. (30) and Table 34.

    """
    temperature = np.asarray(phase[T] if isinstance(T, str) else T, dtype=float)
    valid = (temperature >= 273.15) & (temperature <= 647.096)
    Tv = temperature[valid]
    # Reduced saturation temperature and coefficients of the quadratic in
    # beta = (p / 1 MPa)**(1/4), as given in Eq. (29).
    theta = Tv - 0.23855557567849 / (Tv - 650.17534844798)
    A = (theta + 1167.0521452767) * theta - 724213.16703206
    B = (-17.073846940092 * theta + 12020.824702470) * theta - 3232555.0322333
    C = (14.915108613530 * theta - 4823.2657361591) * theta + 405113.40542057
    beta = 2 * C / (np.sqrt(B * B - 4 * A * C) - B)
    pressure = np.full(temperature.shape, np.nan)
    pressure[valid] = 1e6 * beta**4
    return pressure


@_phasedocs
def liquid_pure_lk(
    phase,
    T='pore.temperature',
    Tc='param.critical_temperature',
    Pc='param.critical_pressure',
    omega='param.acentric_factor',
):
    r"""
    Calculate the vapor pressure of a pure liquid using the correlation in [1]

    Parameters
    ----------
    %(phase)s
    %(T)s
    %(Tc)s
    %(Pc)s
    %(omega)s

    Returns
    -------

    References
    ----------
    [1] Lee and Kesler
    """
    T = phase[T]
    Tc = phase[Tc]
    Tr = T/Tc
    Pc = phase[Pc]
    omega = phase[omega]
    f0 = 5.92714 - 6.09648/Tr - 1.28862*np.log(Tr) + 0.169347*(Tr**6)
    f1 = 15.2518 - 15.6875/Tr - 13.4721*np.log(Tr) + 0.43577*(Tr**6)
    Pr = np.exp(f0 + omega*f1)
    Pvap = Pr*Pc
    return Pvap


@_phasedocs
def liquid_pure_antoine(
    phase,
    T='pore.temperature',
):
    r"""
    Calculates the vapor pressure of a pure liquid using Antoine's equation

    Parameters
    ----------
    %(phase)s
    %(T)s
    %(Tc)s

    Returns
    -------

    References
    ----------
    [1] RPP

    Notes
    -----
    Coefficients are looked up from the ``chemicals`` package. If values for
    "extended" version are not found then the normal 3-coefficient values are
    sought.

    """
    # either antoine or extended antoine using constants from RPP
    CAS = phase.params['CAS']
    T = phase[T]
    from chemicals.vapor_pressure import Psat_data_AntoinePoling
    coeffs = Psat_data_AntoinePoling.loc[CAS]
    _, A, B, C, Tmin, Tmax = coeffs
    Pvap = 10**(A - B/(T + C))
    return Pvap
