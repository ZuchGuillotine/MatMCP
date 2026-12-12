"""Site-specific edits. Every edit creates a new, validated snapshot."""

import math
from itertools import product

import numpy as np

from ..models import MAX_SITES, Adsorb, Frenkel, Modification, Slab, Substitute, Supercell, Vacancy
from ..structures import Crystal


def modify(source: Crystal, edit: Modification) -> Crystal:
    n = len(source.symbols)
    cell = np.asarray(source.cell)
    if isinstance(edit, Supercell):
        if n * math.prod(edit.repeat) > MAX_SITES:
            raise ValueError(f"Supercell exceeds {MAX_SITES} sites")
        if source.slab and edit.repeat[2] != 1:
            raise ValueError("Repeat a slab only in the two in-plane directions")
        translations = np.array(list(product(*(range(k) for k in edit.repeat)))) @ cell
        positions = (translations[:, None, :] + source.positions).reshape(-1, 3)
        return Crystal(
            symbols=source.symbols * len(translations),
            cell=(np.diag(edit.repeat) @ cell).tolist(),
            positions=positions.tolist(),
            slab=source.slab,
            adsorbates=[i * n + j for i in range(len(translations)) for j in source.adsorbates],
        )
    if isinstance(edit, Slab):
        if source.slab or math.gcd(*edit.miller) != 1:
            raise ValueError("Use a bulk cell and nonzero coprime Miller indices")
        if n * edit.layers > MAX_SITES:
            raise ValueError("Slab exceeds site limit")
        try:
            from ase.build import surface
        except ImportError as exc:
            raise ValueError("Install the ase extra in the server environment for slabs") from exc
        result = surface(
            source.atoms(), edit.miller, edit.layers, vacuum=edit.vacuum_ang, periodic=True
        )
        return Crystal.from_atoms(result, slab=True)

    data = source.model_dump()
    if isinstance(edit, Adsorb):
        if not source.slab:
            raise ValueError("Cleave a slab before adsorption")
        position = np.asarray(edit.xy_fractional) @ cell[:2]
        position[2] = (
            max(x[2] for i, x in enumerate(source.positions) if i not in source.adsorbates)
            + edit.height_ang
        )
        data["positions"].append(position.tolist())
        data["symbols"].append(edit.element)
        data["adsorbates"].append(n)
    else:
        i = edit.index
        if i >= n or source.symbols[i] != edit.expected_element:
            raise ValueError("Site or expected element mismatch. Inspect the parent sites first.")
        if isinstance(edit, Vacancy):
            data["positions"].pop(i)
            data["symbols"].pop(i)
            data["adsorbates"] = [j - (j > i) for j in source.adsorbates if j != i]
            if len(data["adsorbates"]) == n - 1:
                raise ValueError("Cannot remove the last substrate atom")
        elif isinstance(edit, Substitute):
            if edit.element == edit.expected_element:
                raise ValueError("Select a different dopant")
            data["symbols"][i] = edit.element
        elif isinstance(edit, Frenkel):
            target = np.array(edit.interstitial_fractional)
            delta = target - source.fractional()[i]
            if np.linalg.norm((delta - np.rint(delta)) @ cell) < 0.5:
                raise ValueError("Choose a distinct interstitial position")
            data["positions"][i] = (target @ cell).tolist()
    return Crystal.model_validate(data)
