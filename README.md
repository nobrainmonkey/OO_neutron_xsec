# O-16 neutron emission in O-O UPC at sqrt(sNN) = 200 GeV

The executed notebook `oo_upc_neutron.ipynb` calculates point-charge
electromagnetic dissociation of one specified O-16 nucleus in O-16 + O-16 UPC.
It folds IAEA/PD-2019.2 photonuclear channels with the impact-parameter EPA
flux, applies a hard UPC cutoff, and integrates Poisson probabilities over
impact parameter.

Headline, data-range-limited results (7-150 MeV evaluated input, BCV cutoff
`b_min = 5.956 fm`) are approximately:

- one-side `Xn` (at least one neutron): 0.01225 b = 12.252 mb;
- one-side exactly `1nX`: 0.01216 b = 12.160 mb;
- one-side exact `(gamma,np)` tag: 0.005001 b = 5.001 mb;
- mutual `XnXn`: 3.62e-7 b = 0.362 microbarn.

The notebook distinguishes the requested tag prescription
`1-exp(-mu_channel)` from the stricter exact-one-photon channel probability
`mu_channel*exp(-mu_abs)`. It also distinguishes a one-side result, excitation
on either side, and mutual excitation.

## Run

```bash
source .venv/bin/activate
jupyter lab oo_upc_neutron.ipynb
```

To rebuild the environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

To regenerate and execute the notebook from the paired percent-format source:

```bash
.venv/bin/jupytext --to ipynb oo_upc_neutron.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=180 oo_upc_neutron.ipynb
```

Numerical tables and figures are written to `results/`.

## Scope

This is the deliberately simple point-source calculation requested. It does
not include a smooth Glauber hadronic-survival factor, nuclear dissociation, a
finite oxygen charge form factor, or a photonuclear model above 150 MeV. The
notebook quantifies the cutoff sensitivity and explains why the 150 MeV result
is not a complete all-energy RHIC prediction.
