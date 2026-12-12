"""Bounded OPTIMADE requests. Neither URLs nor arbitrary filters come from MCP callers."""

import asyncio
import json
import re

import httpx

from .models import Search
from .structures import Crystal

GNOME = "https://optimade-gnome.odbx.science/v1/structures"
MP = "https://optimade.materialsproject.org/v1/structures"


def build_filter(q: Search) -> str:
    terms = [f"nsites <= {q.max_sites}"]
    if q.elements:
        terms.append("elements HAS ALL " + ", ".join(json.dumps(x) for x in q.elements))
        if q.exact_elements:
            terms.append(f"nelements = {len(q.elements)}")
    for group in q.any_of:
        terms.append("elements HAS ANY " + ", ".join(json.dumps(x) for x in group))
    if q.max_decomposition_ev_per_atom is not None:
        terms.append(f"_gnome_decomposition_energy_per_atom <= {q.max_decomposition_ev_per_atom}")
    if q.bandgap_range:
        low, high = q.bandgap_range
        terms.extend([f"_gnome_bandgap >= {low}", f"_gnome_bandgap <= {high}"])
    if q.space_group is not None:
        terms.append(f"_gnome_space_group_it_number = {q.space_group}")
    return " AND ".join(terms)


async def request_page(client, url, expression, limit, offset=0, fields=None):
    params = {"filter": expression, "page_limit": limit, "page_offset": offset}
    if fields:
        params["response_fields"] = fields
    async with client.stream("GET", url, params=params) as response:
        response.raise_for_status()
        body = bytearray()
        async for block in response.aiter_bytes():
            if len(body) + len(block) > 6_000_000:
                raise ValueError("Provider page too large, reduce limit or max_sites")
            body.extend(block)
    page = json.loads(body)
    if not isinstance(page, dict) or not isinstance(page.get("data"), list) or page.get("errors"):
        raise ValueError("Provider returned an invalid OPTIMADE collection")
    return page


def decode(attrs: dict) -> Crystal:
    if attrs["dimension_types"] != [1, 1, 1]:
        raise ValueError("Only periodic 3D structures are supported")
    if set(attrs.get("structure_features") or []) & {
        "disorder",
        "assemblies",
        "implicit_atoms",
        "site_attachments",
    }:
        raise ValueError("Disordered or incomplete structure")
    species = {}
    for item in attrs["species"]:
        symbols = item["chemical_symbols"]
        if len(symbols) != 1 or item["concentration"] != [1.0] or item["name"] in species:
            raise ValueError("Unresolved species, partial occupancy or disorder")
        species[item["name"]] = symbols[0]
    names = attrs["species_at_sites"]
    if len(names) != attrs["nsites"]:
        raise ValueError("Site count mismatch")
    return Crystal(
        symbols=[species[name] for name in names],
        cell=attrs["lattice_vectors"],
        positions=attrs["cartesian_site_positions"],
    )


async def cross_check(client, formulas: set[str]) -> dict:
    """One bounded MP query. No geometry equivalence or novelty claim."""
    valid = sorted(f for f in formulas if re.fullmatch(r"(?:[A-Z][a-z]?[0-9]*){1,32}", f))
    if not valid:
        return {"status": "no_valid_formulas"}
    expression = " OR ".join(f'chemical_formula_reduced = "{f}"' for f in valid)
    try:
        async with asyncio.timeout(10):
            page = await request_page(client, MP, expression, 50, fields="chemical_formula_reduced")
        matches = {f: [] for f in valid}
        for item in page["data"][:50]:
            formula = item["attributes"]["chemical_formula_reduced"]
            if formula in matches:
                matches[formula].append(item["id"])
        return {
            "status": "formula_only",
            "matches": matches,
            "more_data_available": page.get("meta", {}).get("more_data_available"),
            "note": "Same reduced formula does not establish a phase match or novelty.",
        }
    except (TimeoutError, httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "unavailable", "note": "Retained GNoME candidates without MP evidence."}
