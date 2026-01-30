# simpleglow

SimpleGlow is a Python package for computing synchrotron emission from relativistic jets and non-relativistic outflows interacting with an external medium (general r^-k).

See model API in https://itaisfaradi.github.io/simpleglow/

The core workflow is:
- Define physical parameters and priors.
- Compute the dynamical and spectral state at a given observer time.
- Evaluate the synchrotron spectrum at observed frequencies.
- Fit model parameters using MCMC.

To accelerate the process the package assume that your observed time and frequency vectors are at the same length (for each time you have an observed frequency) and calculate the physical state for each unique time. Then, it calculates the broadband synchrotron SED based on Granot and Sari (2002) formalism.

Things to add: 
- Inverse Compton cooling 
- Free-free absorption 
- Spreading jet dynamics 
- Implement correct spectral breaks outside the peak (currently the smoothening is just around the peak and we introduce sharp breaks otherwise)

Examples of how to use it for fitting (1) spherical non-relativistic outflow, and (2) top-hat, non-spreading jet, are given in the added notebooks

If you find this helpful please consider citing Sfaradi et al. (2025b) and this GitHub repo.

## Dev setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,mcmc]"
pytest
