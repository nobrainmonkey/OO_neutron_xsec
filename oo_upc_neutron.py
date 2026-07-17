# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Neutron emission in O-O ultraperipheral collisions at $\sqrt{s_{NN}}=200$ GeV
#
# This notebook performs the simplest transparent calculation requested:
#
# 1. read evaluated $^{16}$O photonuclear cross sections from IAEA/PD-2019.2;
# 2. validate the relevant curves against selected IAEA EXFOR measurements;
# 3. fold each photonuclear event cross section with the point-charge,
#    impact-parameter-dependent equivalent-photon density;
# 4. form $\mu(b)$, $P(b)=1-e^{-\mu(b)}$, and
#    $\sigma=\int d^2b\,P(b)$ outside a hard UPC cutoff.
#
# The main number is **one-side electromagnetic dissociation**: one specified
# oxygen nucleus emits neutrons while the other supplies the photon. Results for
# excitation on either side and mutual excitation are also shown, because these
# are distinct observables in a symmetric collider.
#
# Scope: point source, hard hadronic cutoff, and evaluated photon energies from
# 7 to 150 MeV. Nuclear dissociation and an extrapolation above 150 MeV are not
# included.

# %%
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy.integrate import cumulative_trapezoid, trapezoid

import oo_upc as upc


ROOT = Path.cwd()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 180,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
    }
)

# %% [markdown]
# ## 1. Nuclear-data definitions
#
# The continuous input is the official
# [IAEA/PD-2019.2 O-16 ENDF file](https://www-nds.iaea.org/photonuclear/data/iaea-pd2019/g_8-O-16_0825.endf)
# (MAT 825, CNDC evaluation, maximum energy 150 MeV). ENDF MF=3 stores incident
# energy in eV and cross section in barns. The raw file is kept under `data/`.
#
# Following Eqs. (1)-(3) of
# [Kawano et al., Nuclear Data Sheets 163 (2020)](https://doi.org/10.1016/j.nds.2019.12.002),
# there are two different objects that are often both called "inclusive
# neutron" cross sections:
#
# $$
# \begin{aligned}
# \sigma_{1nX} &= \sum_{i=50}^{56}\sigma_i
# +\sigma_{22}+\sigma_{23}+\sigma_{28}
# +\sigma_{29}+\sigma_{32}+\sigma_{34},\\
# \sigma_{2nX} &= \sigma_{16}+\sigma_{41},\\
# \sigma_{Sn} &= \sigma_{1nX}+\sigma_{2nX},\\
# \sigma_{xn} &= \sigma_{1nX}+2\sigma_{2nX}.
# \end{aligned}
# $$
#
# Here $X$ denotes any non-neutronic ejectiles. Thus:
#
# - $\sigma_{Sn}$ counts an event once if it has at least one neutron;
# - $\sigma_{xn}$ is a multiplicity-weighted neutron yield and counts a 2n
#   event twice;
# - bare $(\gamma,n)$ is MT 50-56;
# - exact $(\gamma,np)$ is MT 28.
#
# Because $\mu$ must count photonuclear **events**, the input to
# $P_{Xn}=1-e^{-\mu}$ is $\sigma_{Sn}$, not $\sigma_{xn}$. The O-16 raw file
# has no MF=3/MT=201. A separately derived IAEA MT201 table omits MT 50-56 for
# this isotope, so this notebook reconstructs all sums explicitly.

# %%
endf_path = DATA / "iaea_pd2019" / "g_8-O-16_0825.endf"
expected_sha256 = "b1443a3f8cbfc26966bfeda1085319c7ca829936019de0913551dc8f4f9c91cd"
actual_sha256 = hashlib.sha256(endf_path.read_bytes()).hexdigest()
assert actual_sha256 == expected_sha256, "The bundled ENDF file hash changed"

mf3 = upc.read_mf3(endf_path)
required_mts = {3, *upc.MT_SN}
assert required_mts.issubset(mf3)
assert all(np.isclose(mf3[mt][0][-1], 150.0e6) for mt in required_mts)
assert np.isclose(mf3[50][0][0], 15.671e6)  # catches TAB1 record misalignment

# Include the first particle threshold for the total-absorption veto, but never
# extrapolate past the 150 MeV limit of the evaluation.
energy_mev = upc.common_energy_grid(
    mf3,
    required_mts,
    minimum_mev=7.0,
    maximum_mev=150.0,
    dense_points=4000,
)
channels = upc.build_oxygen_channels(mf3, energy_mev)

assert all(np.all(values >= 0.0) for values in channels.values())
assert np.all(channels["Sn_at_least_one_n"] <= channels["absorption"] + 1e-14)


def first_nonzero(mt: int) -> float:
    energy_ev, cross_section_b = mf3[mt]
    positive = np.flatnonzero(cross_section_b > 0.0)
    return energy_ev[positive[0]] / 1e6


channel_inventory = pd.DataFrame(
    [
        ("MT 50-56", "bare (gamma,n_i)", min(first_nonzero(mt) for mt in range(50, 57)), 7),
        ("MT 28", "(gamma,np)", first_nonzero(28), 1),
        (
            "MT 22,23,29,32,34",
            "other exactly-1n channels",
            min(first_nonzero(mt) for mt in (22, 23, 29, 32, 34)),
            5,
        ),
        (
            "MT 16,41",
            "exactly-2n channels",
            min(first_nonzero(mt) for mt in (16, 41)),
            2,
        ),
    ],
    columns=["ENDF sections", "meaning", "first positive grid point [MeV]", "section count"],
)

display(Markdown(f"Verified source SHA-256: `{actual_sha256}`"))
display(channel_inventory.style.format({"first positive grid point [MeV]": "{:.3f}"}))

# %% [markdown]
# ### Evaluated curves
#
# `Sn` is the event curve used for the requested Xn probability. The yield
# curve `xn` is plotted only to make the distinction visible. Oxygen is light,
# so charged-particle channels are not suppressed as strongly as in Au or Pb;
# the exact $(\gamma,np)$ contribution is consequently substantial.

# %%
fig, ax = plt.subplots(figsize=(8.2, 5.2))
curve_specs = [
    ("absorption", "total absorption, MT 3", "black", "-"),
    ("Sn_at_least_one_n", r"$S_n$: at least one n event", "tab:blue", "-"),
    ("xn_neutron_yield", r"$xn$: multiplicity-weighted yield", "tab:blue", "--"),
    ("1nX_exactly_one_n", r"exactly 1n + $X$", "tab:green", "-"),
    ("1n_bare_gamma_n", r"bare $(\gamma,n)$", "tab:orange", "-"),
    ("1n1p_gamma_np", r"exact $(\gamma,np)$", "tab:red", "-"),
]
for key, label, color, linestyle in curve_specs:
    values = np.where(channels[key] > 0.0, channels[key] * 1e3, np.nan)
    ax.plot(energy_mev, values, label=label, color=color, linestyle=linestyle, linewidth=1.6)
ax.set(xlim=(7, 150), yscale="log", ylim=(1e-4, 60), xlabel=r"$\omega$ [MeV]", ylabel=r"$\sigma_{\gamma A}$ [mb]")
ax.set_title(r"IAEA/PD-2019.2 $^{16}$O photonuclear cross sections")
ax.legend(ncol=2)
fig.tight_layout()
fig.savefig(RESULTS / "oxygen16_photonuclear_channels.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Cross-check against EXFOR measurements
#
# These points are unmodified C5 exports from the
# [IAEA EXFOR API](https://nds.iaea.org/exfor/x4guide/API/):
#
# - Veyssiere et al. (1974), `L0039002`: $(\gamma,n)+(\gamma,np)$;
# - Veyssiere et al. (1974), `L0039004`: $(\gamma,np)$;
# - Veyssiere et al. (1974), `L0039005`: neutron yield;
# - Carlos et al. (1982), `M0368002`: unweighted, at-least-one-neutron events.
#
# The evaluated curves, rather than an interpolation of these sparse points,
# are used in the UPC fold.

# %%
exfor = {
    dataset: upc.read_exfor_c5(DATA / "exfor" / f"{dataset}.c5")
    for dataset in ("L0039002", "L0039004", "L0039005", "M0368002")
}


def add_exfor(ax, dataset: str, label: str) -> None:
    data = exfor[dataset]
    xerr = data["denergy_mev"] if np.any(np.isfinite(data["denergy_mev"])) else None
    yerr = data["dsigma_b"] * 1e3 if np.any(np.isfinite(data["dsigma_b"])) else None
    ax.errorbar(
        data["energy_mev"],
        data["sigma_b"] * 1e3,
        xerr=xerr,
        yerr=yerr,
        fmt="o",
        markersize=3.1,
        capsize=1.5,
        color="black",
        alpha=0.72,
        label=label,
    )


comparison_panels = [
    ("M0368002", channels["Sn_at_least_one_n"], r"at least one n: $S_n$", "Carlos et al. (1982)"),
    ("L0039005", channels["xn_neutron_yield"], r"multiplicity-weighted yield: $xn$", "Veyssiere et al. (1974)"),
    (
        "L0039002",
        channels["1n_bare_gamma_n"] + channels["1n1p_gamma_np"],
        r"$(\gamma,n)+(\gamma,np)$",
        "Veyssiere et al. (1974)",
    ),
    ("L0039004", channels["1n1p_gamma_np"], r"exact $(\gamma,np)$", "Veyssiere et al. (1974)"),
]

fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5), sharey=False)
for ax, (dataset, evaluated, title, experiment) in zip(axes.flat, comparison_panels, strict=True):
    ax.plot(energy_mev, evaluated * 1e3, color="tab:blue", linewidth=1.8, label="IAEA/PD-2019.2")
    add_exfor(ax, dataset, experiment)
    ax.set(xlim=(14, 140), xlabel=r"$\omega$ [MeV]", ylabel="cross section [mb]", title=title)
    ax.legend()
fig.suptitle(r"$^{16}$O evaluation compared with selected EXFOR measurements", y=1.01)
fig.tight_layout()
fig.savefig(RESULTS / "oxygen16_exfor_validation.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Equivalent-photon folding
#
# In the rest frame of the oxygen nucleus being dissociated, the point-charge
# equivalent-photon number density is Eq. (1) of
# [Pshenichnov et al., Phys. Rev. C 64, 024903 (2001)](https://doi.org/10.1103/PhysRevC.64.024903):
#
# $$
# n(\omega,b)\equiv\frac{d^3N}{d\omega\,d^2b}
# =\frac{\alpha Z^2}{\pi^2}
# \frac{x^2}{\beta^2\omega b^2}
# \left[K_1^2(x)+\frac{1}{\gamma^2}K_0^2(x)\right],
# \qquad
# x=\frac{\omega b}{\gamma\beta\hbar c}.
# $$
#
# With $\omega$ in MeV and $b$ in fm, $n$ has units
# MeV$^{-1}$ fm$^{-2}$. Cross sections are converted using
# $1\ \mathrm{b}=100\ \mathrm{fm}^2$.
#
# A frequent source of a large error is the Lorentz factor. For a symmetric
# collider,
#
# $$
# \gamma_{\rm beam}=\frac{\sqrt{s_{NN}}}{2m_N},\qquad
# \gamma=2\gamma_{\rm beam}^2-1,
# $$
#
# because the evaluated photon energy is in the *target-nucleus rest frame*.
# At RHIC this is about $2.27\times10^4$, not 107.
#
# The mean number of absorptions in channel $c$ is
#
# $$
# \mu_c(b)=\int d\omega\,n(\omega,b)\,\sigma_{\gamma A,c}(\omega).
# $$
#
# The requested channel-tag probability and one-side cross section are
#
# $$
# P_c^{\rm tag}(b)=1-e^{-\mu_c(b)},\qquad
# \sigma_c^{\rm one\ side}=2\pi\int_{b_{\min}}^\infty b\,db\,P_c^{\rm tag}(b).
# $$
#
# We use the sharp Benesh-Cook-Vary cutoff quoted in Pshenichnov et al.,
# Eq. (31):
#
# $$
# b_{\min}=1.34\,\mathrm{fm}\left[A_1^{1/3}+A_2^{1/3}
# -0.75(A_1^{-1/3}+A_2^{-1/3})\right].
# $$
#
# For identical ions, the same one-side probability gives
#
# $$
# P_{\rm either}=2P-P^2,\qquad P_{\rm mutual}=P^2.
# $$
#
# **Exact-channel caveat.** $1-e^{-\mu_{1n}}$ means at least one absorption
# classified as a 1n reaction; it is not a guarantee of exactly one neutron
# after multiple photon absorption. In the one-photon Poisson treatment of the
# attached papers, the stricter probability is
#
# $$
# P_c^{\rm exact\ 1\gamma}(b)=\mu_c(b)e^{-\mu_{\rm abs}(b)},
# $$
#
# where $\mu_{\rm abs}$ uses total photoabsorption MT 3. Both definitions are
# reported below.

# %%
SQRT_S_NN_GEV = 200.0
NUCLEON_MASS_GEV = 0.9382720813
A = 16
Z = 8

gamma_beam, gamma_relative, beta_relative = upc.collider_kinematics(
    SQRT_S_NN_GEV, NUCLEON_MASS_GEV
)
b_min_fm = upc.bcv_cutoff_fm(A, A)
hard_sphere_cutoff_fm = 2.0 * 1.2 * A ** (1.0 / 3.0)
nominal_radius_fm = 1.2 * A ** (1.0 / 3.0)
nominal_coherence_scale_mev = (
    gamma_relative * beta_relative * upc.HBARC_MEV_FM / nominal_radius_fm
)

positive_sn = np.flatnonzero(channels["Sn_at_least_one_n"] > 0.0)
omega_threshold_mev = energy_mev[positive_sn[0]]

# At the largest b, x=30 for the lowest nonzero neutron energy. The Bessel
# functions are then exponentially negligible. A logarithmic grid resolves
# both the nuclear edge and the long-range tail.
b_max_fm = 30.0 * gamma_relative * beta_relative * upc.HBARC_MEV_FM / omega_threshold_mev
b_fm = np.geomspace(b_min_fm, b_max_fm, 5200)

parameter_table = pd.Series(
    {
        "sqrt(sNN) [GeV]": SQRT_S_NN_GEV,
        "gamma_beam": gamma_beam,
        "gamma_relative": gamma_relative,
        "beta_relative": beta_relative,
        "BCV b_min [fm]": b_min_fm,
        "2*1.2*A^(1/3) [fm]": hard_sphere_cutoff_fm,
        "integration b_max [fm]": b_max_fm,
        "IAEA omega_max [MeV]": energy_mev[-1],
        "nominal gamma*hbar*c/R [MeV]": nominal_coherence_scale_mev,
    },
    name="value",
)
display(parameter_table.to_frame().style.format("{:.8g}"))

# %%
fold_keys = [
    "absorption",
    "Sn_at_least_one_n",
    "1nX_exactly_one_n",
    "1n_bare_gamma_n",
    "1n1p_gamma_np",
    "xn_neutron_yield",
]
sigma_stack = np.vstack([channels[key] for key in fold_keys])
mu_stack = upc.mean_absorptions_many(
    b_fm,
    energy_mev,
    sigma_stack,
    charge=Z,
    gamma_relative=gamma_relative,
    beta_relative=beta_relative,
)
mu = dict(zip(fold_keys, mu_stack, strict=True))
mu_abs = mu["absorption"]

tag_probabilities = {
    key: -np.expm1(-mu[key])
    for key in (
        "Sn_at_least_one_n",
        "1nX_exactly_one_n",
        "1n_bare_gamma_n",
        "1n1p_gamma_np",
    )
}
exact_one_photon_probabilities = {
    key: mu[key] * np.exp(-mu_abs) for key in tag_probabilities
}

# %% [markdown]
# ### Probability versus impact parameter
#
# The opacities at the oxygen nuclear edge are already below $10^{-3}$ for the
# neutron channels. Therefore the requested unitarization changes the one-side
# result very little at this $Z$, although it remains conceptually necessary.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for key, label, color in [
    ("absorption", "all absorption", "black"),
    ("Sn_at_least_one_n", "at least one n", "tab:blue"),
    ("1nX_exactly_one_n", "exactly 1n + X", "tab:green"),
    ("1n1p_gamma_np", r"exact $(\gamma,np)$", "tab:red"),
]:
    axes[0].loglog(b_fm, mu[key], label=label, color=color)
for key, label, color in [
    ("Sn_at_least_one_n", "at least one n", "tab:blue"),
    ("1nX_exactly_one_n", "exactly 1n + X", "tab:green"),
    ("1n1p_gamma_np", r"exact $(\gamma,np)$", "tab:red"),
]:
    axes[1].loglog(b_fm, tag_probabilities[key], label=label, color=color)
for ax in axes:
    ax.axvline(b_min_fm, color="0.4", linestyle=":", label=r"$b_{\min}$")
    ax.set(
        xlabel=r"$b$ [fm]",
        xlim=(0.85 * b_min_fm, b_max_fm),
        ylim=(1e-20, 1e-2),
    )
    ax.legend()
axes[0].set(ylabel=r"$\mu_c(b)$", title="Mean photonuclear absorptions")
axes[1].set(ylabel=r"$1-e^{-\mu_c(b)}$", title="Requested tag probabilities")
fig.tight_layout()
fig.savefig(RESULTS / "impact_parameter_probabilities.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Integrated cross sections
#
# `one_side_tag_b` is the quantity specified in the question. `one_side_exact_1gamma_b`
# is the more restrictive expression appropriate when "exactly 1n" or
# "exactly 1n+1p" is meant literally. `either_side_tag_b` counts an event if at
# least one of the two oxygen nuclei has the tag. `mutual_tag_b` requires it on
# both sides.

# %%
result_labels = {
    "Sn_at_least_one_n": ">=1n event (Sn)",
    "1nX_exactly_one_n": "exactly 1n + X",
    "1n_bare_gamma_n": "bare (gamma,n)",
    "1n1p_gamma_np": "exact (gamma,np)",
}

rows = []
for key, label in result_labels.items():
    probability = tag_probabilities[key]
    rows.append(
        {
            "channel": label,
            "mu(b_min)": mu[key][0],
            "first_order_b": upc.integrate_probability_barn(b_fm, mu[key]),
            "one_side_tag_b": upc.integrate_probability_barn(b_fm, probability),
            "one_side_exact_1gamma_b": upc.integrate_probability_barn(
                b_fm, exact_one_photon_probabilities[key]
            ),
            "either_side_tag_b": upc.integrate_probability_barn(
                b_fm, 2.0 * probability - probability**2
            ),
            "mutual_tag_b": upc.integrate_probability_barn(b_fm, probability**2),
        }
    )

results = pd.DataFrame(rows).set_index("channel")
results["one_side_tag_mb"] = results["one_side_tag_b"] * 1e3
results["one_side_exact_1gamma_mb"] = results["one_side_exact_1gamma_b"] * 1e3
results["mutual_tag_microbarn"] = results["mutual_tag_b"] * 1e6
results.to_csv(RESULTS / "upc_cross_sections.csv")

display(
    results[
        [
            "mu(b_min)",
            "one_side_tag_mb",
            "one_side_exact_1gamma_mb",
            "either_side_tag_b",
            "mutual_tag_microbarn",
        ]
    ].style.format(
        {
            "mu(b_min)": "{:.6e}",
            "one_side_tag_mb": "{:.6f}",
            "one_side_exact_1gamma_mb": "{:.6f}",
            "either_side_tag_b": "{:.8f}",
            "mutual_tag_microbarn": "{:.6f}",
        }
    )
)

sn_mb = results.loc[">=1n event (Sn)", "one_side_tag_mb"]
one_n_mb = results.loc["exactly 1n + X", "one_side_tag_mb"]
one_n_exact_mb = results.loc["exactly 1n + X", "one_side_exact_1gamma_mb"]
np_mb = results.loc["exact (gamma,np)", "one_side_tag_mb"]
np_exact_mb = results.loc["exact (gamma,np)", "one_side_exact_1gamma_mb"]
mutual_sn_ub = results.loc[">=1n event (Sn)", "mutual_tag_microbarn"]
absorption_fold_mb = upc.integrate_probability_barn(b_fm, mu_abs) * 1e3
neutron_yield_fold_mb = (
    upc.integrate_probability_barn(b_fm, mu["xn_neutron_yield"]) * 1e3
)

display(
    Markdown(
        f"""
**Baseline numerical result (IAEA range only):**

- one specified oxygen nucleus, $Xn$: **{sn_mb:.4f} mb**;
- one specified nucleus, exactly one neutron plus any non-neutronic ejectiles:
  **{one_n_mb:.4f} mb** with the requested tag prescription, or
  **{one_n_exact_mb:.4f} mb** with the exact-one-photon veto;
- exact $(\\gamma,np)$: **{np_mb:.4f} mb** (tag) or
  **{np_exact_mb:.4f} mb** (exact-one-photon);
- mutual $XnXn$: **{mutual_sn_ub:.4f} microbarn**.

For bookkeeping, the first-order all-absorption fold is
**{absorption_fold_mb:.4f} mb** and the multiplicity-weighted neutron-yield
fold is **{neutron_yield_fold_mb:.4f} mb**. The latter is a yield diagnostic,
not an event rate to exponentiate.
"""
    )
)

# %% [markdown]
# ### First-order analytic cross-check and photon-energy support
#
# Integrating the point-source density analytically over $b\ge b_{\min}$ gives
#
# $$
# \frac{dN}{d\omega}=\frac{2Z^2\alpha}{\pi\beta^2\omega}
# \left[\xi K_0(\xi)K_1(\xi)
# -\frac{\beta^2\xi^2}{2}\left(K_1^2(\xi)-K_0^2(\xi)\right)\right],
# \quad \xi=\frac{\omega b_{\min}}{\gamma\beta\hbar c}.
# $$
#
# Thus the first-order folded spectrum is
# $d\sigma_c^{(1)}/d\omega=(dN/d\omega)\sigma_{\gamma A,c}(\omega)$.
# Its integral must equal $2\pi\int b\,db\,\mu_c(b)$; this provides a strong
# normalization and unit check.

# %%
integrated_flux = upc.impact_parameter_integrated_flux(
    energy_mev,
    b_min_fm,
    charge=Z,
    gamma_relative=gamma_relative,
    beta_relative=beta_relative,
)
differential_fold = {
    key: integrated_flux * channels[key] for key in result_labels
}  # barn / MeV

for key in result_labels:
    from_energy = trapezoid(differential_fold[key], energy_mev)
    from_impact = upc.integrate_probability_barn(b_fm, mu[key])
    np.testing.assert_allclose(from_impact, from_energy, rtol=2e-6, atol=1e-12)

fig, ax = plt.subplots(figsize=(8.2, 5.0))
for key, label, color in [
    ("Sn_at_least_one_n", r"$S_n$: at least one n", "tab:blue"),
    ("1nX_exactly_one_n", r"exactly 1n + $X$", "tab:green"),
    ("1n_bare_gamma_n", r"bare $(\gamma,n)$", "tab:orange"),
    ("1n1p_gamma_np", r"exact $(\gamma,np)$", "tab:red"),
]:
    ax.plot(energy_mev, differential_fold[key] * 1e3, label=label, color=color, linewidth=1.7)
ax.set(
    xlim=(7, 150),
    xlabel=r"target-frame photon energy $\omega$ [MeV]",
    ylabel=r"first-order $d\sigma/d\omega$ [mb/MeV]",
    title="Point-charge UPC fold",
)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "folded_upc_spectrum.png", bbox_inches="tight")
plt.show()

# %%
band_edges = (7.0, 30.0, 60.0, 100.0, 150.0)
band_rows = []
for low, high in zip(band_edges[:-1], band_edges[1:], strict=True):
    mask = (energy_mev >= low) & (energy_mev <= high)
    for key, label in result_labels.items():
        contribution_b = trapezoid(differential_fold[key][mask], energy_mev[mask])
        total_b = trapezoid(differential_fold[key], energy_mev)
        band_rows.append(
            {
                "energy band [MeV]": f"{low:g}-{high:g}",
                "channel": label,
                "first-order contribution [mb]": contribution_b * 1e3,
                "fraction of 7-150 MeV fold": contribution_b / total_b,
            }
        )
energy_bands = pd.DataFrame(band_rows)
energy_bands.to_csv(RESULTS / "energy_band_contributions.csv", index=False)
display(
    energy_bands.pivot(
        index="energy band [MeV]",
        columns="channel",
        values="fraction of 7-150 MeV fold",
    ).style.format("{:.2%}")
)

# %% [markdown]
# The 100-150 MeV bin still contributes several percent. Since the coherent
# photon spectrum at these collider kinematics extends far beyond 150 MeV, the
# missing high-energy photonuclear tail is a genuine model uncertainty, not a
# numerical integration error. No extrapolation is silently added here.

# %% [markdown]
# ## 5. Cutoff sensitivity
#
# A sharp cutoff is the simplest UPC veto, but it is not unique. We vary the
# BCV value by $\pm5\%$ and compare it with $2(1.2A^{1/3})$. This tests only the
# geometric cutoff choice; a precision treatment would replace the step
# function with a smooth Glauber no-hadronic-interaction probability.

# %%
cutoff_choices = {
    "0.95 x BCV": 0.95 * b_min_fm,
    "BCV baseline": b_min_fm,
    "1.05 x BCV": 1.05 * b_min_fm,
    "2 x 1.2 A^(1/3)": hard_sphere_cutoff_fm,
}
cutoff_rows = []
for name, cutoff in cutoff_choices.items():
    b_local = np.geomspace(cutoff, b_max_fm, 4200)
    mu_local = upc.mean_absorptions(
        b_local,
        energy_mev,
        channels["Sn_at_least_one_n"],
        charge=Z,
        gamma_relative=gamma_relative,
        beta_relative=beta_relative,
    )
    sigma_local_mb = (
        upc.integrate_probability_barn(b_local, -np.expm1(-mu_local)) * 1e3
    )
    cutoff_rows.append((name, cutoff, sigma_local_mb))

cutoff_sensitivity = pd.DataFrame(
    cutoff_rows, columns=["cutoff", "b_min [fm]", "one-side Xn [mb]"]
).set_index("cutoff")
cutoff_sensitivity["change from baseline"] = (
    cutoff_sensitivity["one-side Xn [mb]"] / sn_mb - 1.0
)
cutoff_sensitivity.to_csv(RESULTS / "cutoff_sensitivity.csv")
display(
    cutoff_sensitivity.style.format(
        {"b_min [fm]": "{:.5f}", "one-side Xn [mb]": "{:.5f}", "change from baseline": "{:+.3%}"}
    )
)

# %% [markdown]
# ## 6. Critique and interpretation
#
# The requested method is a good first calculation, provided its probability
# and observable are named carefully:
#
# 1. **Use an event cross section in $\mu$.** The unweighted $\sigma_{Sn}$ is
#    correct for an at-least-one-neutron event. The multiplicity-weighted
#    $\sigma_{xn}$ is a neutron yield and would double-count 2n events in a
#    Poisson rate.
# 2. **A channel tag is not an exact final state.** $1-e^{-\mu_{1n}}$ is the
#    probability of at least one 1n-class absorption. For exactly one
#    photonuclear excitation leading to that final state, use
#    $\mu_{1n}e^{-\mu_{\rm abs}}$. The numerical difference is tiny here only
#    because oxygen has a small opacity at $b_{\min}$.
# 3. **One-side, either-side, and mutual are different cross sections.** The
#    question's unsquared $P(b)$ is one-side. Mutual XnXn uses $P^2$.
# 4. **A UPC veto is mandatory.** Integrating a point source to $b=0$ mixes in
#    nuclear-overlap collisions and makes the flux singular. The hard BCV
#    cutoff is transparent but approximate.
# 5. **The evaluated energy range ends at 150 MeV.** The RHIC photon spectrum
#    extends much higher. The quoted numbers are therefore controlled,
#    reproducible 7-150 MeV contributions, not a complete all-energy result.
# 6. **Nuclear-data uncertainties are incomplete.** This O-16 evaluation has no
#    MF=33 covariance section. The IAEA discussion also notes unresolved
#    tension in the evaluated versus measured 2n channel above about 40 MeV.
#    The EXFOR overlay above also shows that the evaluated $(\gamma,np)$ curve
#    is higher than the selected 1974 points in much of the GDR region, so the
#    1n1p result is visibly evaluation dependent.
# 7. **Point charge and sharp geometry are leading approximations.** A next
#    iteration should include the oxygen charge form factor and a Glauber
#    survival factor, then add a separately documented high-energy
#    photonuclear model.
#
# As an order-of-magnitude historical check, the attached Baltz-Chasman-White
# paper gives rough O-O RHIC estimates by scaling Au results: 0.05 b for
# one-neutron single dissociation, 0.1 b for all single dissociation, and
# 0.5 microbarn for mutual one-neutron dissociation. Those are explicitly
# scaling estimates rather than an O-16 data fold. The present mutual Xn result
# is of the same microbarn order, while the more selective IAEA neutron branch
# gives a smaller one-side cross section.

# %% [markdown]
# ## Reuse
#
# Adjust the collider energy, cutoff, or channel definitions in the parameter
# cells above, then run all cells. The reusable environment is in `.venv`:
#
# ```bash
# source .venv/bin/activate
# jupyter lab oo_upc_neutron.ipynb
# ```
#
# Generated tables and figures are under `results/`.
