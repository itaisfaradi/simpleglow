# simpleglow

Synchrotron emission from a general power-law evolution and a top-hat jet model library (CGS units, MCMC inference)

## Dev setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,mcmc]"
pytest
