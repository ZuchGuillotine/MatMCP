"""Screening inputs are priors, never qualification criteria."""

import asyncio
import math

import httpx

from .api import GNOME, build_filter, cross_check, decode, request_page
from .models import Search
from .store import Store

PROFILES = {
    "refractory": {
        "query": {
            "any_of": [["Hf", "Zr", "Ta"], ["C", "B", "N"]],
            "max_decomposition_ev_per_atom": 0.02,
        },
        "control": "Compare with a known carbide or boride at the same size, temperature and pressure.",
        "follow_up": "Relax bulk, then run replicated NPT temperature points. Check oxidation and creep separately.",
    },
    "wide_gap": {
        "query": {"bandgap_range": [1.8, 4.5], "any_of": [["C", "Si", "Ga", "Al", "N"]]},
        "control": "Use a known polymorph and its pristine supercell before introducing neutral defects.",
        "follow_up": "Converge supercell size and defect sites. Recheck gaps, charge states and damage with independent methods.",
    },
    "oxide_coating": {
        "query": {
            "elements": ["O"],
            "any_of": [["Al", "Si", "Ti", "Zr", "Y"]],
            "max_decomposition_ev_per_atom": 0.02,
        },
        "control": "Compare clean and decorated slabs across terminations, area, thickness and vacuum.",
        "follow_up": "Check surface chemistry with DFT. Validate erosion under representative oxygen fluence.",
    },
}
REFERENCE = "PBE decomposition energy relative to known phases excluding GNoME, not a combined hull distance."


def number(attrs, key):
    v = attrs.get(key)
    if v is not None and (type(v) not in (float, int) or not math.isfinite(v)):
        raise ValueError("Invalid provider number")
    return v


async def search(store: Store, query: Search, *, transport=None):
    expression = build_filter(query)
    results, rejected = [], []
    async with httpx.AsyncClient(
        timeout=10, transport=transport, headers={"User-Agent": "MaterialsMCP/0.2"}
    ) as client:
        async with asyncio.timeout(20):
            page = await request_page(client, GNOME, expression, query.limit, query.offset)
        rows = page["data"][: query.limit]
        for i, item in enumerate(rows):
            try:
                attrs = item["attributes"]
                crystal = decode(attrs)
                summary = crystal.summary()
                props = {
                    "bandgap_ev": number(attrs, "_gnome_bandgap"),
                    "decomposition_ev_per_atom": number(
                        attrs, "_gnome_decomposition_energy_per_atom"
                    ),
                    "formation_ev_per_atom": number(attrs, "_gnome_formation_energy_per_atom"),
                    "space_group": number(attrs, "_gnome_space_group_it_number"),
                }
                # Some providers silently ignore unknown extensions. Never accept an
                # unverified candidate when the corresponding predicate was requested.
                symbols = set(crystal.symbols)
                if (
                    summary["sites"] > query.max_sites
                    or not symbols.issuperset(query.elements)
                    or (query.exact_elements and symbols != set(query.elements))
                    or any(not symbols.intersection(g) for g in query.any_of)
                    or (query.space_group and props["space_group"] != query.space_group)
                    or (
                        query.bandgap_range
                        and not query.bandgap_range[0]
                        <= props["bandgap_ev"]
                        <= query.bandgap_range[1]
                    )
                    or (
                        query.max_decomposition_ev_per_atom is not None
                        and not props["decomposition_ev_per_atom"]
                        <= query.max_decomposition_ev_per_atom
                    )
                ):
                    raise ValueError("Filter mismatch")
                source = {
                    "provider": "odbx/gnome",
                    "endpoint": GNOME,
                    "id": item["id"],
                    "last_modified": attrs.get("last_modified"),
                    "properties": props,
                    "reference": REFERENCE,
                }
                saved = store.save(crystal, source)
                results.append({**saved, "provider_id": item["id"], **props})
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                rejected.append({"row": i, "reason": "Invalid, unsupported or outside filter"})
        more = page.get("meta", {}).get("more_data_available")
        response = {
            "filter": expression,
            "reference": REFERENCE,
            "candidates": results,
            "rejected": rejected,
            "more_data_available": more,
            "next_offset": query.offset + len(rows) if rows and more else None,
        }
        if query.cross_check_mp and results:
            response["materials_project"] = await cross_check(
                client, {x["formula_reduced"] for x in results}
            )
        return response
