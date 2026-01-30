Microphysics
============

The ``microphysics`` module defines the local physical prescriptions used to
compute synchrotron emission from shocked plasma.

It includes functions for:
- external density profiles,
- post-shock magnetic field amplification,
- non-thermal electron injection and cooling,
- and the characteristic synchrotron break frequencies.

These functions operate on local quantities (e.g. density, magnetic field,
Lorentz factor) and are designed to be composed by higher-level model routines.
They do not encode global geometry or time evolution, which are handled by the
``model`` module.

.. automodule:: simpleglow.microphysics

Functions
---------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.microphysics.rho_func
   simpleglow.microphysics.bfield_func
   simpleglow.microphysics.number_electron_func
   simpleglow.microphysics.gamma_min_func
   simpleglow.microphysics.gamma_c_func
   simpleglow.microphysics.nu_c_func
   simpleglow.microphysics.freq_gamma_e_func
   simpleglow.microphysics.f2ge_func