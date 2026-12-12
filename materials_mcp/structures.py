"""Ordered, periodic snapshots. Site order is part of the structure identity."""

import math
from collections import Counter
from itertools import product

import numpy as np
from pydantic import Field, model_validator

from .models import MAX_SITES, Element, Inputs, Vector


class Crystal(Inputs):
    symbols: list[Element] = Field(min_length=1, max_length=MAX_SITES)
    cell: tuple[Vector, Vector, Vector]
    positions: list[Vector] = Field(min_length=1, max_length=MAX_SITES)
    slab: bool = False
    adsorbates: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def geometry(self):
        n = len(self.symbols)
        if len(self.positions) != n or any(i < 0 or i >= n for i in self.adsorbates):
            raise ValueError("Site count or adsorbate indices are inconsistent")
        if self.adsorbates and not self.slab:
            raise ValueError("Adsorbates require a slab")
        cell = np.array(self.cell)
        if np.max(np.abs(cell)) > 1000 or np.max(np.abs(self.positions)) > 1e5:
            raise ValueError("Check geometry units (Å)")
        if abs(np.linalg.det(cell)) < 0.5 * n:
            raise ValueError("Singular or excessively dense cell")
        # Bound the search for close periodic images even for non-orthogonal cells.
        cutoff = 0.5
        bounds = cutoff * np.linalg.norm(np.linalg.inv(cell), axis=0)
        if max(bounds) >= 1:
            raise ValueError("Cell heights must exceed 0.5 Å")
        if n > 1:
            frac = self.fractional()
            for i, point in enumerate(frac[:-1]):
                delta = frac[i + 1 :] - point
                delta -= np.rint(delta)
                close = delta[(abs(delta) < bounds).all(axis=1)]
                if not len(close):
                    continue
                for shift in product(*[(-1, 0, 1) if b > 0.5 else (0,) for b in bounds]):
                    if np.any(np.linalg.norm((close + shift) @ cell, axis=1) < cutoff):
                        raise ValueError("Overlapping sites (<0.5 Å including periodic images)")
        return self

    def fractional(self):
        return np.linalg.solve(np.asarray(self.cell).T, np.asarray(self.positions).T).T % 1

    def summary(self):
        counts = Counter(self.symbols)
        divisor = math.gcd(*counts.values())
        formula = "".join(
            e + (str(k // divisor) if k != divisor else "") for e, k in sorted(counts.items())
        )
        return {
            "formula_reduced": formula,
            "composition": dict(counts),
            "sites": len(self.symbols),
            "cell_volume_ang3": float(abs(np.linalg.det(self.cell))),
            "slab": self.slab,
            "adsorbate_indices": self.adsorbates,
        }

    def atoms(self):
        from ase import Atoms

        atoms = Atoms(self.symbols, positions=self.positions, cell=self.cell, pbc=True)
        if self.slab:
            atoms.set_tags([2 if i in self.adsorbates else 1 for i in range(len(atoms))])
        return atoms

    @classmethod
    def from_atoms(cls, atoms, *, slab=False, adsorbates=()):
        if not atoms.pbc.all() or atoms.constraints:
            raise ValueError("Only unconstrained periodic structures are supported")
        if any(
            len(v) != 1 or list(v.values()) != [1.0]
            for v in atoms.info.get("occupancy", {}).values()
        ):
            raise ValueError("Choose a fully occupied ordering before import")
        return cls(
            symbols=atoms.get_chemical_symbols(),
            cell=atoms.cell.tolist(),
            positions=atoms.positions.tolist(),
            slab=slab,
            adsorbates=list(adsorbates),
        )

    def poscar(self):
        """Group by species as required by POSCAR. Keep order within each group."""
        counts = Counter(self.symbols)
        frac = self.fractional()
        rows = [
            "Materials MCP",
            "1.0",
            *[" ".join(map(str, row)) for row in self.cell],
            " ".join(counts),
            " ".join(map(str, counts.values())),
            "Direct",
        ]
        rows.extend(
            " ".join(map(str, frac[i]))
            for e in counts
            for i, symbol in enumerate(self.symbols)
            if symbol == e
        )
        return "\n".join(rows) + "\n"

    def cif(self):
        """Explicit P1 sites. Retain atom order and avoid inferring symmetry."""
        a, b, c = np.array(self.cell)

        def angle(u, v):
            return np.degrees(
                np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
            )

        rows = [
            "data_materials_mcp",
            "_symmetry_space_group_name_H-M 'P 1'",
            "_symmetry_Int_Tables_number 1",
        ]
        rows.extend(
            f"_cell_length_{name} {np.linalg.norm(v)}"
            for name, v in zip("abc", (a, b, c), strict=True)
        )
        rows.extend(
            [
                f"_cell_angle_alpha {angle(b, c)}",
                f"_cell_angle_beta {angle(c, a)}",
                f"_cell_angle_gamma {angle(a, b)}",
                "loop_",
                "_atom_site_label",
                "_atom_site_type_symbol",
                "_atom_site_fract_x",
                "_atom_site_fract_y",
                "_atom_site_fract_z",
                "_atom_site_occupancy",
            ]
        )
        for i, (e, (x, y, z)) in enumerate(zip(self.symbols, self.fractional(), strict=True)):
            rows.append(f"{e}{i + 1} {e} {x} {y} {z} 1")
        return "\n".join(rows) + "\n"
