Model
=====

The ``model`` module implements the core physical machinery used to compute
synchrotron emission from astrophysical outflows at a given observer time.

It provides:
- a unified representation of the dynamical and radiative state of the system,
- support for both relativistic (jet) and non-relativistic outflow regimes,
- geometry-aware handling of off-axis emission,
- and a clean interface between physical modeling and statistical inference.
- Currently the only jet model is off-axis, non-spreading, top-hat jet

The central object in this module is :class:`~simpleglow.model.TimeState`,
which encapsulates all derived quantities at a single observer time, including
the shock dynamics, magnetic field strength, electron population, synchrotron
break frequencies, and flux normalization.

Model evaluation proceeds in two stages:

1. :func:`~simpleglow.model.compute_time_state` computes the physical state of
   the outflow at a specified observer time, given a set of physical parameters.
2. :func:`~simpleglow.model.flux_from_state` evaluates the synchrotron spectrum
   at one or more observing frequencies using the precomputed state.

This separation allows the dynamical evolution and microphysical prescriptions
to remain modular, while enabling efficient reuse of the same state across
multiple frequencies and likelihood evaluations.


.. automodule:: simpleglow.model

Classes
-------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.model.TimeState
   simpleglow.model.ModelFn

Functions
---------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   simpleglow.model.compute_time_state
   simpleglow.model.flux_from_state