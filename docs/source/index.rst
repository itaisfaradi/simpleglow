.. simpleglow documentation master file, created by
   sphinx-quickstart on Wed Jan 28 14:48:41 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

SimpleGlow
==========

Overview
--------

SimpleGlow is a Python package for computing synchrotron emission from
relativistic jets and non-relativistic outflows interacting with an
external medium (general r^-k).

The core workflow is:

1. Define physical parameters and priors.
2. Compute the dynamical and spectral state at a given observer time.
3. Evaluate the synchrotron spectrum at observed frequencies.
4. Fit model parameters using MCMC.

To accelerate the process the package assume that your observed time and 
frequency vectors are at the same length (for each time you have an 
observed frequency) and calculate the physical state for each unique time.
Then, it calculates the broadband synchrotron SED based on Granot and Sari 
(2002) formalism.

Things to add:
- Inverse Compton cooling
- Free-free absorption
- Spreading jet dynamics
- Implement correct spectral breaks outside the peak (currently the smoothening
is just around the peak and we introduce sharp breaks otherwise)

If you find this helpful please consider citing Sfaradi et al. (2025b)
and this GitHub repo.

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/model
   api/microphysics
   api/spectrum
   api/inference