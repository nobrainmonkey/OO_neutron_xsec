"""Utilities for the O-16 photonuclear / O-O UPC notebook.

The implementation is deliberately small and explicit: it reads linearized
MF=3 sections from an ENDF-6 file, constructs neutron-event channels, and
folds them with the point-charge equivalent-photon spectrum.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import ceil
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import k0, k1


ALPHA_EM = 1.0 / 137.035999177
HBARC_MEV_FM = 197.3269804
BARN_TO_FM2 = 100.0

# IAEA/PD-2019 O-16 channel grouping. The file header explicitly identifies
# these reactions. MT=50..56 are level-resolved (gamma,n_i) sections.
MT_1NX = (22, 23, 28, 29, 32, 34, 50, 51, 52, 53, 54, 55, 56)
MT_2NX = (16, 41)
MT_SN = MT_1NX + MT_2NX  # event XS for >=1 neutron; each reaction counted once
MT_BARE_1N = (50, 51, 52, 53, 54, 55, 56)
MT_1N1P = (28,)


def endf_float(field: str) -> float:
    """Parse one 11-character ENDF numeric field."""

    value = field.strip()
    if not value:
        return 0.0
    try:
        return float(value)
    except ValueError:
        # ENDF omits the exponent marker, e.g. ``1.234567+6``.
        for index in range(len(value) - 1, 0, -1):
            if value[index] in "+-":
                return float(value[:index] + "e" + value[index:])
        raise


def _six_fields(line: str) -> list[float]:
    return [endf_float(line[start : start + 11]) for start in range(0, 66, 11)]


def read_mf3(path: str | Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Read all MF=3 TAB1 cross sections from a linearized ENDF-6 file.

    Returns ``{MT: (energy_eV, cross_section_barn)}``. Every MF=3 section used
    from the bundled IAEA file has one linear-linear interpolation region, so
    the tabulated points can be interpolated directly with ``numpy.interp``.
    """

    sections: dict[int, list[str]] = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if len(line) < 75:
            continue
        try:
            mf = int(line[70:72])
            mt = int(line[72:75])
        except ValueError:
            continue
        if mf == 3 and mt > 0:
            sections.setdefault(mt, []).append(line)

    parsed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for mt, lines in sections.items():
        if len(lines) < 2:
            raise ValueError(f"MF=3/MT={mt} section is incomplete")
        tab1 = _six_fields(lines[1])
        nr, np_points = int(tab1[4]), int(tab1[5])
        payload: list[float] = []
        for line in lines[2:]:
            payload.extend(_six_fields(line))
        interpolation_laws = np.asarray(payload[1 : 2 * nr : 2], dtype=int)
        if np.any(interpolation_laws != 2):
            raise NotImplementedError(
                f"MF=3/MT={mt} uses non-linear ENDF interpolation {interpolation_laws.tolist()}"
            )
        # ENDF starts the x/y table on a new physical record. NBT/INT pairs
        # therefore consume ceil(2*NR/6) complete six-field records; unused
        # fields are padding and must not be mistaken for x/y=(0,0) pairs.
        offset = 6 * ceil((2 * nr) / 6)
        values = np.asarray(payload[offset : offset + 2 * np_points], dtype=float)
        if values.size != 2 * np_points:
            raise ValueError(f"MF=3/MT={mt} expected {np_points} points")
        energies = values[0::2]
        cross_sections = values[1::2]
        if np.any(np.diff(energies) < 0):
            raise ValueError(f"MF=3/MT={mt} energy grid is not ordered")
        parsed[mt] = energies, cross_sections
    return parsed


def read_exfor_c5(path: str | Path) -> dict[str, np.ndarray]:
    """Read the four primary numeric columns from an EXFOR C5 export.

    The returned arrays are ``energy_mev``, ``denergy_mev``, ``sigma_b``, and
    ``dsigma_b``. Blank uncertainty fields become NaN.
    """

    rows: list[tuple[float, float, float, float]] = []
    in_data = False
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line.startswith("#C5DATA"):
            in_data = True
            continue
        if line.startswith("#/C5DATA"):
            break
        if not in_data or line.startswith("#") or not line.strip():
            continue

        def c5_number(start: int, stop: int) -> float:
            value = line[start:stop].strip()
            return float(value) if value else np.nan

        rows.append(
            (
                c5_number(22, 31) / 1.0e6,
                c5_number(31, 40) / 1.0e6,
                c5_number(40, 49),
                c5_number(49, 58),
            )
        )
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"No C5 data rows found in {path}")
    return dict(
        zip(("energy_mev", "denergy_mev", "sigma_b", "dsigma_b"), values.T, strict=True)
    )


def common_energy_grid(
    mf3: dict[int, tuple[np.ndarray, np.ndarray]],
    mts: Iterable[int],
    *,
    minimum_mev: float | None = None,
    maximum_mev: float | None = None,
    dense_points: int = 2400,
) -> np.ndarray:
    """Union the ENDF knots with a dense logarithmic integration grid."""

    mts = tuple(mts)
    missing = [mt for mt in mts if mt not in mf3]
    if missing:
        raise KeyError(f"Missing MF=3 sections: {missing}")
    source = np.unique(np.concatenate([mf3[mt][0] for mt in mts])) / 1.0e6
    positive = source[source > 0.0]
    low = float(positive.min() if minimum_mev is None else minimum_mev)
    high = float(source.max() if maximum_mev is None else maximum_mev)
    if not 0.0 < low < high:
        raise ValueError("Need 0 < minimum_mev < maximum_mev")
    dense = np.geomspace(low, high, dense_points)
    return np.unique(np.concatenate(([low, high], dense, source[(source >= low) & (source <= high)])))


def mt_on_grid(
    mf3: dict[int, tuple[np.ndarray, np.ndarray]], mt: int, energy_mev: np.ndarray
) -> np.ndarray:
    """Linearly interpolate one processed MF=3 section in barns."""

    energy_ev, cross_section_b = mf3[mt]
    return np.interp(energy_mev * 1.0e6, energy_ev, cross_section_b, left=0.0, right=0.0)


def sum_mts(
    mf3: dict[int, tuple[np.ndarray, np.ndarray]], mts: Iterable[int], energy_mev: np.ndarray
) -> np.ndarray:
    """Sum disjoint MF=3 reaction cross sections on a common grid."""

    return np.sum([mt_on_grid(mf3, mt, energy_mev) for mt in mts], axis=0)


def build_oxygen_channels(
    mf3: dict[int, tuple[np.ndarray, np.ndarray]], energy_mev: np.ndarray
) -> dict[str, np.ndarray]:
    """Construct event and yield cross sections requested in the notebook."""

    one_n_x = sum_mts(mf3, MT_1NX, energy_mev)
    two_n_x = sum_mts(mf3, MT_2NX, energy_mev)
    at_least_one_n = one_n_x + two_n_x
    return {
        "absorption": mt_on_grid(mf3, 3, energy_mev),
        "Sn_at_least_one_n": at_least_one_n,
        "xn_neutron_yield": one_n_x + 2.0 * two_n_x,
        "1nX_exactly_one_n": one_n_x,
        "2nX_exactly_two_n": two_n_x,
        "1n_bare_gamma_n": sum_mts(mf3, MT_BARE_1N, energy_mev),
        "1n1p_gamma_np": sum_mts(mf3, MT_1N1P, energy_mev),
    }


def collider_kinematics(
    sqrt_s_nn_gev: float, nucleon_mass_gev: float = 0.9382720813
) -> tuple[float, float, float]:
    """Return beam gamma, relative gamma, and relative beta."""

    gamma_beam = sqrt_s_nn_gev / (2.0 * nucleon_mass_gev)
    gamma_relative = 2.0 * gamma_beam**2 - 1.0
    beta_relative = np.sqrt(1.0 - gamma_relative**-2)
    return gamma_beam, gamma_relative, beta_relative


def bcv_cutoff_fm(a_projectile: float, a_target: float) -> float:
    """Benesh-Cook-Vary cutoff used in Pshenichnov et al., Eq. (31)."""

    return 1.34 * (
        a_projectile ** (1.0 / 3.0)
        + a_target ** (1.0 / 3.0)
        - 0.75
        * (a_projectile ** (-1.0 / 3.0) + a_target ** (-1.0 / 3.0))
    )


def photon_density(
    energy_mev: np.ndarray,
    impact_parameter_fm: np.ndarray,
    *,
    charge: int,
    gamma_relative: float,
    beta_relative: float | None = None,
) -> np.ndarray:
    r"""Point-charge EPA density ``d^3N/(domega d^2b)`` in MeV^-1 fm^-2.

    This is Eq. (1) of Pshenichnov et al., Phys. Rev. C 64, 024903 (2001),
    with ``hbar*c`` restored inside ``x``.
    """

    if beta_relative is None:
        beta_relative = np.sqrt(1.0 - gamma_relative**-2)
    omega = np.asarray(energy_mev, dtype=float)
    b = np.asarray(impact_parameter_fm, dtype=float)
    x = omega * b / (gamma_relative * beta_relative * HBARC_MEV_FM)
    prefactor = ALPHA_EM * charge**2 / np.pi**2
    return (
        prefactor
        * x**2
        / (beta_relative**2 * omega * b**2)
        * (k1(x) ** 2 + k0(x) ** 2 / gamma_relative**2)
    )


def impact_parameter_integrated_flux(
    energy_mev: np.ndarray,
    b_min_fm: float,
    *,
    charge: int,
    gamma_relative: float,
    beta_relative: float | None = None,
) -> np.ndarray:
    r"""Exact point-charge ``dN/domega`` integrated over ``b >= b_min``.

    The result has units MeV^-1 and provides a first-order cross-check of the
    two-dimensional impact-parameter calculation.
    """

    if beta_relative is None:
        beta_relative = np.sqrt(1.0 - gamma_relative**-2)
    omega = np.asarray(energy_mev, dtype=float)
    xi = omega * b_min_fm / (gamma_relative * beta_relative * HBARC_MEV_FM)
    k0_xi, k1_xi = k0(xi), k1(xi)
    bracket = xi * k0_xi * k1_xi - 0.5 * beta_relative**2 * xi**2 * (
        k1_xi**2 - k0_xi**2
    )
    return 2.0 * ALPHA_EM * charge**2 / (np.pi * beta_relative**2 * omega) * bracket


def mean_absorptions(
    impact_parameter_fm: np.ndarray,
    energy_mev: np.ndarray,
    cross_section_b: np.ndarray,
    *,
    charge: int,
    gamma_relative: float,
    beta_relative: float | None = None,
    chunk_size: int = 256,
) -> np.ndarray:
    r"""Compute ``mu(b)=integral domega n(omega,b) sigma(omega)``."""

    return mean_absorptions_many(
        impact_parameter_fm,
        energy_mev,
        np.asarray(cross_section_b, dtype=float)[None, :],
        charge=charge,
        gamma_relative=gamma_relative,
        beta_relative=beta_relative,
        chunk_size=chunk_size,
    )[0]


def mean_absorptions_many(
    impact_parameter_fm: np.ndarray,
    energy_mev: np.ndarray,
    cross_sections_b: np.ndarray,
    *,
    charge: int,
    gamma_relative: float,
    beta_relative: float | None = None,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute opacities for several cross sections with one flux evaluation.

    ``cross_sections_b`` has shape ``(n_channels, n_energies)`` and the return
    value has shape ``(n_channels, n_impact_parameters)``.
    """

    b = np.asarray(impact_parameter_fm, dtype=float)
    omega = np.asarray(energy_mev, dtype=float)
    sigma_fm2 = np.atleast_2d(np.asarray(cross_sections_b, dtype=float)) * BARN_TO_FM2
    if sigma_fm2.shape[1] != omega.size:
        raise ValueError("Cross-section and energy-grid sizes do not match")
    delta = np.diff(omega)
    weights = np.empty_like(omega)
    weights[0] = 0.5 * delta[0]
    weights[-1] = 0.5 * delta[-1]
    weights[1:-1] = 0.5 * (delta[:-1] + delta[1:])
    weighted_sigma = sigma_fm2 * weights[None, :]
    output = np.empty((sigma_fm2.shape[0], b.size), dtype=float)
    for start in range(0, b.size, chunk_size):
        stop = min(start + chunk_size, b.size)
        density = photon_density(
            omega[None, :],
            b[start:stop, None],
            charge=charge,
            gamma_relative=gamma_relative,
            beta_relative=beta_relative,
        )
        output[:, start:stop] = (density @ weighted_sigma.T).T
    return output


def integrate_probability_barn(impact_parameter_fm: np.ndarray, probability: np.ndarray) -> float:
    r"""Return ``2*pi integral b db P(b)`` in barns using a log-b grid."""

    b = np.asarray(impact_parameter_fm, dtype=float)
    p = np.asarray(probability, dtype=float)
    return float(2.0 * np.pi * trapezoid(b**2 * p, np.log(b)) / BARN_TO_FM2)
