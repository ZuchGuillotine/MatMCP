import asyncio

import httpx
import pytest

from materials_mcp.api import build_filter
from materials_mcp.gnome import PROFILES, search
from materials_mcp.models import Search

ROW = {
    "id": "fixture",
    "attributes": {
        "nsites": 2,
        "dimension_types": [1, 1, 1],
        "cartesian_site_positions": [[0, 0, 0], [2, 2, 2]],
        "lattice_vectors": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        "species": [
            {"name": s + "1", "chemical_symbols": [s], "concentration": [1]} for s in ("Ga", "N")
        ],
        "species_at_sites": ["Ga1", "N1"],
        "_gnome_bandgap": 2.4,
        "_gnome_space_group_it_number": 216,
        "_gnome_decomposition_energy_per_atom": -0.1,
    },
}


@pytest.mark.parametrize(
    "bad",
    [
        {"elements": ['Al" OR nsites > 0']},
        {"bandgap_range": [4, 2]},
        {"space_group": 231},
        {"max_decomposition_ev_per_atom": float("nan")},
        {"max_hull_ev": 0.2},
        {"exact_elements": True},
        {"any_of": [[]]},
    ],
)
def test_invalid_query(bad):
    with pytest.raises(ValueError):
        Search(**bad)


def test_profiles():
    for recipe in PROFILES.values():
        assert build_filter(Search(**recipe["query"]))
    assert build_filter(Search(**PROFILES["refractory"]["query"])).count("HAS ANY") == 2


def test_federation(store):
    def request(req):
        assert req.url.path == "/v1/structures"
        if req.url.host == "optimade.materialsproject.org":
            assert req.url.params["filter"] == 'chemical_formula_reduced = "GaN"'
            return httpx.Response(
                200,
                json={"data": [{"id": "mp-x", "attributes": {"chemical_formula_reduced": "GaN"}}]},
            )
        assert req.url.host == "optimade-gnome.odbx.science"
        assert 'elements HAS ALL "Ga", "N" AND nelements = 2' in req.url.params["filter"]
        assert "_gnome_space_group_it_number = 216" in req.url.params["filter"]
        assert "_gnome_decomposition_energy_per_atom <= 0.0" in req.url.params["filter"]
        assert req.url.params["page_offset"] == "8"
        invalid = [
            {"_gnome_bandgap": 0},
            {"_gnome_bandgap": None},
            {"species": [{"name": "Ga1", "chemical_symbols": ["Ga"], "concentration": [0.5]}]},
            {"dimension_types": [1, 1, 0]},
            {"structure_features": ["disorder"]},
        ]
        rows = [ROW] + [
            {"attributes": {**ROW["attributes"], **patch}, "id": "bad"} for patch in invalid
        ]
        return httpx.Response(200, json={"data": rows, "meta": {"more_data_available": True}})

    query = Search(
        elements=["Ga", "N"],
        exact_elements=True,
        space_group=216,
        bandgap_range=[1.8, 4.5],
        max_decomposition_ev_per_atom=0,
        offset=8,
        cross_check_mp=True,
    )
    result = asyncio.run(search(store, query, transport=httpx.MockTransport(request)))
    assert result["materials_project"]["matches"] == {"GaN": ["mp-x"]}
    assert len(result["rejected"]) == 5 and result["next_offset"] == 14
    (candidate,) = result["candidates"]
    assert candidate["formation_ev_per_atom"] is None
    assert "positions" not in candidate
    assert store.load(candidate["structure_id"])[0].symbols == ["Ga", "N"]


def test_mp_error_preserves_gnome(store):
    def request(req):
        if req.url.host == "optimade.materialsproject.org":
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [ROW]})

    result = asyncio.run(
        search(store, Search(cross_check_mp=True), transport=httpx.MockTransport(request))
    )
    assert len(result["candidates"]) == 1
    assert result["materials_project"]["status"] == "unavailable"
