"""Shared input contracts. Lengths are in Å, energies in eV and times in fs."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

ELEMENTS = frozenset(
    """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No
Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split()
)
MAX_SITES = 1024


def element(value: str) -> str:
    if value not in ELEMENTS:
        raise ValueError("Use a case-sensitive chemical element symbol")
    return value


Element = Annotated[str, AfterValidator(element)]
Elements = Annotated[list[Element], Field(max_length=16)]
Index = Annotated[int, Field(ge=0, lt=MAX_SITES, strict=True)]
Fraction = Annotated[float, Field(ge=0, lt=1)]
Vector = tuple[float, float, float]
Repeat = Annotated[int, Field(ge=1, le=12, strict=True)]
Miller = Annotated[int, Field(ge=-5, le=5, strict=True)]
StructureID = Annotated[str, Field(pattern=r"^s_[a-f0-9]{32}$")]
JobID = Annotated[str, Field(pattern=r"^j_[a-f0-9]{32}$")]


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


class Search(Inputs):
    """Require every element in elements and at least one member of each any_of group."""

    elements: Elements = Field(default_factory=list)
    any_of: list[Annotated[Elements, Field(min_length=1)]] = Field(
        default_factory=list, max_length=4
    )
    exact_elements: bool = False
    max_decomposition_ev_per_atom: float | None = None
    bandgap_range: tuple[float, float] | None = None
    space_group: int | None = Field(None, ge=1, le=230)
    max_sites: int = Field(128, ge=1, le=MAX_SITES)
    limit: int = Field(8, ge=1, le=25)
    offset: int = Field(0, ge=0, le=500000)
    cross_check_mp: bool = False

    @model_validator(mode="after")
    def check(self) -> Self:
        if len(set(self.elements)) != len(self.elements):
            raise ValueError("Duplicate required element")
        if self.exact_elements and (not self.elements or self.any_of):
            raise ValueError("Exact searches require elements and no any_of groups")
        if self.bandgap_range and not 0 <= self.bandgap_range[0] <= self.bandgap_range[1]:
            raise ValueError("Expected nonnegative [minimum, maximum] band gap in eV")
        return self


class Supercell(Inputs):
    operation: Literal["supercell"]
    repeat: tuple[Repeat, Repeat, Repeat]


class Vacancy(Inputs):
    operation: Literal["vacancy"]
    index: Index
    expected_element: Element


class Substitute(Inputs):
    operation: Literal["substitute"]
    index: Index
    expected_element: Element
    element: Element


class Frenkel(Inputs):
    operation: Literal["frenkel"]
    index: Index
    expected_element: Element
    interstitial_fractional: tuple[Fraction, Fraction, Fraction]


class Slab(Inputs):
    operation: Literal["slab"]
    miller: tuple[Miller, Miller, Miller]
    layers: int = Field(4, ge=2, le=32)
    vacuum_ang: float = Field(12, ge=8, le=60)


class Adsorb(Inputs):
    operation: Literal["adsorb"]
    element: Element
    xy_fractional: tuple[Fraction, Fraction]
    height_ang: float = Field(2, ge=0.5, le=6)


Modification = Annotated[
    Supercell | Vacancy | Substitute | Frenkel | Slab | Adsorb, Field(discriminator="operation")
]


class Settings(Inputs):
    task: Literal["omat", "oc20", "oc22", "oc25"] = "omat"
    checkpoint: Literal["uma-s-1p2p1", "uma-m-1p1"] = "uma-s-1p2p1"

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if self.checkpoint == "uma-m-1p1" and self.task in ("oc22", "oc25"):
            raise ValueError("Select uma-s-1p2p1 for oc22 or oc25")
        return self


class Relax(Settings):
    kind: Literal["relax"] = "relax"
    fmax: float = Field(0.02, ge=0.001, le=1)
    max_steps: int = Field(200, ge=1, le=2000)
    relax_cell: bool = True
    optimizer: Literal["FIRE", "LBFGS"] = "FIRE"

    @model_validator(mode="after")
    def stress(self) -> Self:
        if self.task != "omat" and self.relax_cell:
            raise ValueError("Surface calculations require relax_cell=false")
        return self


class MD(Settings):
    kind: Literal["md"] = "md"
    temp_k: float = Field(gt=0, le=5000)
    steps: int = Field(ge=1, le=100000, strict=True)
    timestep_fs: float = Field(1.0, gt=0, le=2.0)
    ensemble: Literal["nvt", "npt"] = "nvt"
    pressure_gpa: float | None = Field(None, ge=-1, le=100)
    equilibration_steps: int = Field(0, ge=0)
    seed: int = Field(42, ge=0, le=2**32 - 1)
    sample_every: int = Field(10, ge=1, le=1000)

    @model_validator(mode="after")
    def dynamics(self) -> Self:
        if self.task != "omat":
            raise ValueError("MD is scoped to periodic omat bulk cells")
        if (self.ensemble == "npt") != (self.pressure_gpa is not None):
            raise ValueError("Set pressure_gpa explicitly for NPT only, e.g. 0.0")
        if self.equilibration_steps >= self.steps:
            raise ValueError("Leave at least one step after equilibration")
        if self.steps // self.sample_every > 2000:
            raise ValueError("Increase sample_every to store at most 2000 regular samples")
        return self


Job = Annotated[Relax | MD, Field(discriminator="kind")]


class ThermalSweep(Inputs):
    """One comparable NPT series, ready to preview before using a worker."""

    temperatures_k: list[float] = Field(min_length=3, max_length=12)
    replicas: int = Field(2, ge=2, le=5)
    first_seed: int = Field(42, ge=0, le=2**32 - 61)
    steps: int = Field(ge=3, le=100000, strict=True)
    equilibration_steps: int = Field(ge=1)
    pressure_gpa: float
    timestep_fs: float = 1.0
    sample_every: int = Field(10, ge=1, le=1000)
    checkpoint: Literal["uma-s-1p2p1", "uma-m-1p1"] = "uma-s-1p2p1"

    def jobs(self) -> list[MD]:
        if len(self.temperatures_k) != len(set(self.temperatures_k)):
            raise ValueError("List each temperature once and set replicas separately")
        if (self.steps - 1) // self.sample_every <= self.equilibration_steps // self.sample_every:
            raise ValueError("Include at least two production samples per run")
        params = self.model_dump(exclude={"temperatures_k", "replicas", "first_seed"})
        return [
            MD(ensemble="npt", temp_k=temp, seed=self.first_seed + i * self.replicas + j, **params)
            for i, temp in enumerate(self.temperatures_k)
            for j in range(self.replicas)
        ]
