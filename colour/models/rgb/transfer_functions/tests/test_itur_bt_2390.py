"""
Define the unit tests for the
:mod:`colour.models.rgb.transfer_functions.itur_bt_2390` module.
"""

from __future__ import annotations

import typing

import numpy as np

if typing.TYPE_CHECKING:
    from types import ModuleType

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb.transfer_functions import eetf_BT2390
from colour.utilities import xp_as_array, xp_assert_close

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestEetf_BT2390",
]


class TestEetf_BT2390:
    """
    Define :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition unit tests methods.
    """

    def test_eetf_BT2390(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition.
        """

        xp_assert_close(
            eetf_BT2390(xp_as_array(0.0, xp=xp)),
            0.0,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2390(xp_as_array(0.2, xp=xp)),
            0.2,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2390(xp_as_array(0.5, xp=xp)),
            0.4682567877165614,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2390(xp_as_array(0.75, xp=xp)),
            0.5080784063085629,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2390(xp_as_array(1.0, xp=xp)),
            0.5461915665564259,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2390(
                xp_as_array(0.0, xp=xp),
                L_B=0.0,
                L_W=1000.0,
                L_min=0.01,
                L_max=100.0,
            ),
            0.021485566399115037,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_eetf_BT2390(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition n-dimensional arrays support.
        """

        E_p = xp_as_array(0.5, xp=xp)
        E_4 = eetf_BT2390(E_p)

        E_p = xp.tile(E_p, 6)
        E_4 = xp.tile(E_4, 6)
        xp_assert_close(eetf_BT2390(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp.reshape(E_p, (2, 3))
        E_4 = xp.reshape(E_4, (2, 3))
        xp_assert_close(eetf_BT2390(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp.reshape(E_p, (2, 3, 1))
        E_4 = xp.reshape(E_4, (2, 3, 1))
        xp_assert_close(eetf_BT2390(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)
