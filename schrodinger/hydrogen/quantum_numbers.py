"""
Hydrogenic Quantum Number Validation, Spectroscopic Notation, and Degeneracy Analysis.

Quantum numbers for a single-electron hydrogen-like atom:
  - Principal quantum number:       n  in {1, 2, 3, ...}
  - Orbital angular momentum:       l  in {0, 1, ..., n - 1}
  - Magnetic quantum number:        m_l in {-l, ..., +l}
  - Electron spin quantum number:   s = 1/2 (fixed for an electron)
  - Spin magnetic projection:       m_s in {-1/2, +1/2}

Degeneracy in the ideal non-relativistic Coulomb problem:
  - Orbital degeneracy:             g_n^(orb) = n^2
  - Total spin-orbital degeneracy:  g_n^(tot) = 2 * n^2
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.spin.states import (
    QuantumNumberLike,
    format_half_integer,
    validate_magnetic_number
)


# Conventional spectroscopic letters skipping 'j' (s, p, d, f, g, h, i, k, l, m, n, o, q, r, t, u, v, w, x, y, z)
_SPECTROSCOPIC_LETTERS: str = "spdfghiklmnoqrtuvwxyz"


def orbital_letter(l: int) -> str:
    """Returns conventional spectroscopic subshell symbol (0->s, 1->p, 2->d, 3->f, 4->g, ...)."""
    if isinstance(l, bool) or not isinstance(l, (int, np.integer)) or int(l) < 0:
        raise InvalidPhysicalParameterError(f"Orbital quantum number l must be a non-negative integer. Got: {l!r}.")
    li = int(l)
    if li < len(_SPECTROSCOPIC_LETTERS):
        return _SPECTROSCOPIC_LETTERS[li]
    return f"[l={li}]"


@dataclass(frozen=True)
class HydrogenQuantumNumbers:
    """Validated set of hydrogenic quantum numbers (n, l, m_l, s=1/2, m_s)."""
    n: int
    l: int = 0
    m_l: int = 0
    m_s: Fraction = Fraction(1, 2)
    s: Fraction = Fraction(1, 2)

    def __init__(
        self,
        n: int,
        l: int = 0,
        m_l: int = 0,
        m_s: QuantumNumberLike = Fraction(1, 2)
    ):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
            raise InvalidPhysicalParameterError(
                f"Principal quantum number n must be an integer >= 1. Received: {n!r}."
            )
        if isinstance(l, bool) or not isinstance(l, (int, np.integer)) or int(l) < 0:
            raise InvalidPhysicalParameterError(
                f"Orbital quantum number l must be a non-negative integer. Received: {l!r}."
            )
        if isinstance(m_l, bool) or not isinstance(m_l, (int, np.integer)):
            raise InvalidPhysicalParameterError(
                f"Magnetic quantum number m_l must be an integer. Received: {m_l!r}."
            )
        ni, li, mi = int(n), int(l), int(m_l)
        if li >= ni:
            raise InvalidPhysicalParameterError(
                f"Invalid hydrogenic state: l={li} must satisfy 0 <= l <= n - 1 for n={ni}."
            )
        if abs(mi) > li:
            raise InvalidPhysicalParameterError(
                f"Invalid hydrogenic state: m_l={mi} must satisfy -{li} <= m_l <= +{li}."
            )
        s_frac, ms_frac = validate_magnetic_number(Fraction(1, 2), m_s, j_name="s", m_name="m_s")

        object.__setattr__(self, "n", ni)
        object.__setattr__(self, "l", li)
        object.__setattr__(self, "m_l", mi)
        object.__setattr__(self, "s", s_frac)
        object.__setattr__(self, "m_s", ms_frac)

    @property
    def n_r(self) -> int:
        """Radial node count n_r = n - l - 1."""
        return self.n - self.l - 1

    @property
    def num_radial_nodes(self) -> int:
        return self.n - self.l - 1

    @property
    def num_angular_nodes(self) -> int:
        return self.l

    @property
    def num_total_nodes(self) -> int:
        return self.n - 1

    @property
    def subshell_letter(self) -> str:
        return orbital_letter(self.l)

    @property
    def subshell_label(self) -> str:
        """Spectroscopic subshell label, e.g., '1s', '2p', '3d'."""
        return f"{self.n}{self.subshell_letter}"

    @property
    def state_label(self) -> str:
        """Full ket-style state label including m_l and m_s."""
        return f"|{self.subshell_label}, m_l={self.m_l:+d}, m_s={format_half_integer(self.m_s)}>"

    @property
    def orbital_degeneracy(self) -> int:
        """Orbital degeneracy g_n = n^2 for principal shell n."""
        return self.n * self.n

    @property
    def spin_orbital_degeneracy(self) -> int:
        """Total spin-orbital degeneracy g_n = 2 * n^2 for principal shell n."""
        return 2 * self.n * self.n

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "l": self.l,
            "m_l": self.m_l,
            "s": format_half_integer(self.s),
            "m_s": format_half_integer(self.m_s),
            "n_r": self.n_r,
            "subshell": self.subshell_label,
            "label": self.state_label,
            "radial_nodes": self.num_radial_nodes,
            "angular_nodes": self.num_angular_nodes,
            "orbital_degeneracy": self.orbital_degeneracy,
            "spin_orbital_degeneracy": self.spin_orbital_degeneracy
        }


@dataclass(frozen=True)
class DegeneracyLevelInfo:
    """Degeneracy breakdown for principal shell n."""
    n: int
    orbital_degeneracy: int
    spin_orbital_degeneracy: int
    subshells: Tuple[str, ...]
    subshell_counts_orbital: Dict[str, int]
    subshell_counts_with_spin: Dict[str, int]
    note: str


class HydrogenDegeneracyAnalyzer:
    """Computes ideal Coulomb degeneracies, subshell breakdowns, and full state enumerations."""

    @staticmethod
    def orbital_degeneracy(n: int) -> int:
        HydrogenQuantumNumbers(n=n)
        return int(n) * int(n)

    @staticmethod
    def spin_orbital_degeneracy(n: int) -> int:
        HydrogenQuantumNumbers(n=n)
        return 2 * int(n) * int(n)

    @staticmethod
    def shell_summary(n: int) -> DegeneracyLevelInfo:
        HydrogenQuantumNumbers(n=n)
        ni = int(n)
        subshells = tuple(f"{ni}{orbital_letter(lv)}" for lv in range(ni))
        orb_counts = {f"{ni}{orbital_letter(lv)}": (2 * lv + 1) for lv in range(ni)}
        spin_counts = {k: 2 * v for k, v in orb_counts.items()}
        return DegeneracyLevelInfo(
            n=ni,
            orbital_degeneracy=ni * ni,
            spin_orbital_degeneracy=2 * ni * ni,
            subshells=subshells,
            subshell_counts_orbital=orb_counts,
            subshell_counts_with_spin=spin_counts,
            note=(
                "Non-relativistic Coulomb degeneracy g_n = n^2 (2n^2 with spin) holds in the ideal "
                "pure 1/r potential; fine structure, external magnetic/electric fields, and the Lamb shift lift it."
            )
        )

    @staticmethod
    def enumerate_states(n: int, include_spin: bool = True) -> Tuple[HydrogenQuantumNumbers, ...]:
        """Enumerates every valid quantum-number combination in principal shell n."""
        HydrogenQuantumNumbers(n=n)
        ni = int(n)
        out: List[HydrogenQuantumNumbers] = []
        spins = (Fraction(1, 2), Fraction(-1, 2)) if include_spin else (Fraction(1, 2),)
        for lv in range(ni):
            for ml in range(-lv, lv + 1):
                for ms in spins:
                    out.append(HydrogenQuantumNumbers(n=ni, l=lv, m_l=ml, m_s=ms))
        return tuple(out)

    @classmethod
    def degeneracy_table(cls, n_max: int = 4) -> List[Dict[str, Any]]:
        if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 1:
            raise InvalidPhysicalParameterError(f"n_max must be an integer >= 1. Got: {n_max!r}.")
        rows: List[Dict[str, Any]] = []
        for n_val in range(1, n_max + 1):
            info = cls.shell_summary(n_val)
            rows.append({
                "n": info.n,
                "subshells": ", ".join(info.subshells),
                "orbital_degeneracy_n2": info.orbital_degeneracy,
                "spin_orbital_degeneracy_2n2": info.spin_orbital_degeneracy
            })
        return rows
