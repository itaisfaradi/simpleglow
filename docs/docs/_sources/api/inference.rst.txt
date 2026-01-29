Inference
=========

The ``inference`` module provides utilities for statistical inference of model
parameters using observational data.

It defines likelihood and prior evaluation, interfaces the physical model with
ensemble MCMC samplers, and includes helper routines for initializing walkers
and extracting posterior samples. The implementation is designed to remain
agnostic to the underlying physical model, requiring only a callable model
function and a prior definition.


.. automodule:: simpleglow.inference

Classes
-------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.inference.PriorRule
   simpleglow.inference.Dataset
   simpleglow.inference.ParamSpec
   simpleglow.inference.Prior
   simpleglow.inference.ModelFn

Functions
---------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.inference.gaussian_loglike
   simpleglow.inference.log_probability
   simpleglow.inference.initialize_walkers
   simpleglow.inference.logprob_emcee
   simpleglow.inference.run_mcmc