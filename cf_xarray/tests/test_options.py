"""
Tests OPTIONS logic brought in from xarray.
"""

import pytest

import cf_xarray as cfxr


def test_options():
    # test for inputting a nonexistent option
    with pytest.raises(ValueError):
        cfxr.set_options(DISPLAY_WIDTH=80)


def test_options_applied_on_enter():
    # #300: entering a set_options block must apply that block's options,
    # even if another set_options was created after it
    from cf_xarray.options import OPTIONS

    original = OPTIONS["warn_on_missing_variables"]
    try:
        opt1 = cfxr.set_options(warn_on_missing_variables=False)
        opt2 = cfxr.set_options(warn_on_missing_variables=True)
        with opt1:
            assert OPTIONS["warn_on_missing_variables"] is False
        with opt2:
            assert OPTIONS["warn_on_missing_variables"] is True
    finally:
        OPTIONS["warn_on_missing_variables"] = original
