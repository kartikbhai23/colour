"""
ITU-R BT.2390
=============

Define the *ITU-R BT.2390* electrical-electrical transfer function (EETF):

-   :func:`colour.models.eetf_BT2390`

References
----------
-   :cite:`InternationalTelecommunicationUnion2018` : International
    Telecommunication Union. (2018). Report ITU-R BT.2390-4 - High dynamic
    range television for production and international programme exchange.
    https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2390-4-2018-PDF-E.pdf
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ArrayLike, NDArrayFloat

from colour.models.rgb.transfer_functions.st_2084 import eotf_inverse_ST2084
from colour.utilities import array_namespace, as_float, as_float_array

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "eetf_BT2390",
]


def eetf_BT2390(
    E_p: ArrayLike,
    L_B: float = 0.0,
    L_W: float = 1000.0,
    L_min: float = 0.0,
    L_max: float = 100.0,
) -> NDArrayFloat:
    """
    Apply the *ITU-R BT.2390* Hermite spline electrical-electrical transfer
    function (EETF) for perceptual quantizer (PQ) signals.

    Parameters
    ----------
    E_p
        PQ-encoded input signal :math:`E'` in domain [0, 1].
    L_B
        Mastering display minimum luminance :math:`L_B` in :math:`cd/m^2`.
    L_W
        Mastering display maximum luminance :math:`L_W` in :math:`cd/m^2`.
    L_min
        Target display minimum luminance :math:`L_{min}` in :math:`cd/m^2`.
    L_max
        Target display maximum luminance :math:`L_{max}` in :math:`cd/m^2`.

    Returns
    -------
    :class:`numpy.ndarray`
        Tone-mapped PQ-encoded output signal :math:`E_4` in domain [0, 1].

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2018`

    Examples
    --------
    >>> eetf_BT2390(0.2)  # doctest: +ELLIPSIS
    np.float64(0.2...)
    >>> eetf_BT2390(0.5)  # doctest: +ELLIPSIS
    np.float64(0.4682567...)
    """

    E_p = as_float_array(E_p)
    xp = array_namespace(E_p)

    E_p_B = eotf_inverse_ST2084(L_B)
    E_p_W = eotf_inverse_ST2084(L_W)
    E_p_min = eotf_inverse_ST2084(L_min)
    E_p_max = eotf_inverse_ST2084(L_max)

    denom = E_p_W - E_p_B
    E_1 = (E_p - E_p_B) / denom
    min_lum = (E_p_min - E_p_B) / denom
    max_lum = (E_p_max - E_p_B) / denom

    KS = 1.5 * max_lum - 0.5
    b = min_lum

    t = (E_1 - KS) / (1.0 - KS)
    t_2 = t * t
    t_3 = t_2 * t

    h_00 = 2.0 * t_3 - 3.0 * t_2 + 1.0
    h_10 = t_3 - 2.0 * t_2 + t
    h_01 = -2.0 * t_3 + 3.0 * t_2

    P_t = h_00 * KS + h_10 * (1.0 - KS) + h_01 * max_lum

    E_2 = xp.where(E_1 < KS, E_1, P_t)
    E_3 = E_2 + b * (1.0 - E_2) ** 4
    E_4 = E_3 * denom + E_p_B

    return as_float(E_4)
