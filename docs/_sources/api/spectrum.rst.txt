Spectrum
========

The ``spectrum`` module implements the synchrotron spectral prescriptions used
to compute flux densities from a given physical state.

It provides analytic broken power-law and smoothed representations of the
synchrotron spectrum, handling different spectral regimes and self-absorption
orderings based on the characteristic break frequencies supplied by the model.


.. automodule:: simpleglow.spectrum

Functions
---------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.spectrum.bpl
   simpleglow.spectrum.nu_a_calculation
   simpleglow.spectrum.synchrotron_spectrum_func