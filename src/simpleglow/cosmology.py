from __future__ import annotations
from astropy.cosmology import FlatLambdaCDM

"""
Cosmology configuration utilities.

This module defines a default cosmological model to be used throughout
the package for distance, time, and redshift conversions. The default
choice is a flat ΛCDM cosmology consistent with commonly adopted values
in the literature.
"""
DEFAULT_COSMOLOGY = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725)
