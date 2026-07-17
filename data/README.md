# Nuclear-data inputs

## IAEA/PD-2019.2 evaluation

`iaea_pd2019/g_8-O-16_0825.endf` is the official raw O-16 photonuclear
evaluation (MAT 825) from the IAEA Photonuclear Data Library 2019.2:

- landing page: https://www-nds.iaea.org/photonuclear/
- direct file: https://www-nds.iaea.org/photonuclear/data/iaea-pd2019/g_8-O-16_0825.endf
- downloaded: 2026-07-17
- SHA-256: `b1443a3f8cbfc26966bfeda1085319c7ca829936019de0913551dc8f4f9c91cd`
- evaluator: CNDC, X. Tao et al.
- maximum incident photon energy: 150 MeV
- ENDF units: eV and barn

The notebook reads the MF=3 linear-linear cross sections and explicitly builds:

- bare `(gamma,n)`: MT 50-56;
- exactly one neutron plus any non-neutronic ejectiles, `1nX`:
  MT 22, 23, 28, 29, 32, 34, and 50-56;
- exactly two neutrons plus any non-neutronic ejectiles, `2nX`: MT 16 and 41;
- at least one neutron event cross section, `Sn`: `1nX + 2nX`;
- multiplicity-weighted neutron yield, `xn`: `1nX + 2*2nX`;
- exact `(gamma,np)`: MT 28.

The event cross section `Sn`, rather than the multiplicity-weighted yield `xn`,
is folded into the opacity for `P(Xn)=1-exp(-mu)`. The raw O-16 file has no
MF=3/MT=201. A derived IAEA table labeled MT201 omits MT 50-56 for this isotope,
so it is intentionally not used.

Definitions are from T. Kawano et al., *IAEA Photonuclear Data Library 2019*,
Nuclear Data Sheets 163 (2020) 109-162, especially Eqs. (1)-(3):
https://doi.org/10.1016/j.nds.2019.12.002

## EXFOR measurements

The `.c5` files are unmodified IAEA EXFOR API exports downloaded on 2026-07-17.
Each file is CC BY 4.0 as stated in its header.

- `L0039002`: Veyssiere et al. (1974), `(gamma,n)+(gamma,np)`.
- `L0039004`: Veyssiere et al. (1974), `(gamma,np)`.
- `L0039005`: Veyssiere et al. (1974), multiplicity-weighted neutron yield.
- `M0368002`: Carlos et al. (1982), unweighted at-least-one-neutron events.

API guide: https://nds.iaea.org/exfor/x4guide/API/

Dataset endpoint pattern:
`https://nds.iaea.org/exfor/x4get?DatasetID=DATASET&op=c5`

These measurements are plotted as validation. The continuous evaluated curves,
not the sparse measurements, are used for the UPC integration.
