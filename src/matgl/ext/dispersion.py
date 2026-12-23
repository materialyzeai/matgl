"""Two-body DFT-D3(BJ) corrections for ASE calculations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from ase import units
from ase.neighborlist import first_neighbors, neighbor_list

from matgl._compat import require_tensor_list_schema
from matgl.config import MATGL_CACHE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ase import Atoms
    from nvalchemiops.torch.interactions.dispersion import D3Parameters, FourierD3Parameters

# BJ presets from simple-dftd3 v1.3.0, in (a1, a2, s8) order.
_BJ_PRESETS = {
    "b3lyp": (0.3981, 4.4211, 1.9889),
    "pbe": (0.4289, 4.4407, 0.7875),
    "pbe0": (0.4145, 4.8593, 1.2177),
    "r2scan": (0.49484001, 5.73083694, 0.78981345),
}
# The Orb asset matches the Grimme D3 archive parsed with the Toolkit-Ops example.
_D3_TABLE_URL = (
    "https://raw.githubusercontent.com/orbital-materials/orb-models/d5afa3559dc48e74494c6e96c84bc6d647d3f359/"
    "orb_models/forcefield/inference/dftd3_parameters.pt"
)
_D3_TABLE_SHA256 = "dbf929ab221dae946815783f7df4b62b43f2376d02ee504c5a8ee72a4853dddf"


def _load_default_d3_tables() -> Mapping[str, torch.Tensor]:
    try:
        return torch.hub.load_state_dict_from_url(
            _D3_TABLE_URL,
            model_dir=str(MATGL_CACHE),
            file_name=f"dftd3-{_D3_TABLE_SHA256}.pt",
            map_location="cpu",
            check_hash=True,
            weights_only=True,
            progress=False,
        )
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("Unable to load the default DFT-D3 tables. Pass a local file via d3_params.") from exc


class DFTD3:
    """Add a standard or periodic particle-mesh DFT-D3(BJ) correction to a PESCalculator."""

    def __init__(
        self,
        d3_params: D3Parameters | Mapping[str, torch.Tensor] | str | Path | None = None,
        *,
        functional: str | None = None,
        a1: float | None = None,
        a2: float | None = None,
        s8: float | None = None,
        cutoff: float | None = None,
        s6: float | None = None,
        method: Literal["standard", "fourier"] = "standard",
        smoothing_on: float | None = None,
        mesh_spacing: float | None = None,
        mesh_dimensions: tuple[int, int, int] | None = None,
    ):
        """Configure dispersion with functional-specific BJ damping parameters.

        Args:
            d3_params: Reference tables in atomic units. Accepts Toolkit-Ops D3Parameters,
                a mapping keyed by ``rcov``, ``r4r2``, ``c6ab`` and ``cn_ref``, or a path
                to a PyTorch file containing that mapping. Defaults to cached Grimme tables,
                downloaded to the MatGL cache on first use.
            functional: Case-insensitive BJ preset for PBE, PBE0, r2SCAN, or B3LYP.
                Supply either a functional or explicit ``a1``, ``a2``, and ``s8``.
            a1: Dimensionless BJ damping coefficient.
            a2: BJ damping length in Bohr.
            s8: C8 scaling factor.
            cutoff: Neighbor radius in Å. Standard D3 defaults to 25 Å for the dispersion
                and coordination-number sums. Fourier D3 defaults to 6 Å for coordination numbers.
            s6: C6 scaling factor. Defaults to 1.0 for explicit damping parameters and presets.
            method: Standard real-space D3 or Fourier D3 for fully periodic cells.
            smoothing_on: Optional start of the standard D3 switching interval in Å.
                The switch reaches zero at ``cutoff``. Requires ALCHEMI Toolkit-Ops 0.4.0 or newer.
            mesh_spacing: Target Fourier mesh spacing in Å. Defaults to 0.5 Å when using Fourier D3
                without fixed mesh dimensions.
            mesh_dimensions: Fixed Fourier mesh dimensions, as an alternative to ``mesh_spacing``.
        """
        if method not in ("standard", "fourier"):
            raise ValueError("DFT-D3 method must be 'standard' or 'fourier'.")
        if cutoff is None:
            cutoff = 6.0 if method == "fourier" else 25.0
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("DFT-D3 cutoff must be finite and positive.")
        if functional is not None:
            if any(value is not None for value in (a1, a2, s6, s8)):
                raise ValueError("Choose a DFT-D3 functional preset or explicit damping coefficients.")
            name = functional.strip().casefold()
            if name not in _BJ_PRESETS:
                available = ", ".join(_BJ_PRESETS)
                raise ValueError(f"Unknown DFT-D3 functional {functional!r}. Available presets are {available}.")
            a1, a2, s8 = _BJ_PRESETS[name]
        elif a1 is None or a2 is None or s8 is None:
            raise ValueError("DFT-D3 requires a functional preset or all of a1, a2, and s8.")
        if s6 is None:
            s6 = 1.0
        if not all(map(math.isfinite, (a1, a2, s6, s8))):
            raise ValueError("DFT-D3 damping and scaling parameters must be finite.")
        if method == "fourier":
            if mesh_spacing is not None and mesh_dimensions is not None:
                raise ValueError("Fourier DFT-D3 accepts either mesh_spacing or mesh_dimensions.")
            if mesh_dimensions is None and mesh_spacing is None:
                mesh_spacing = 0.5
            if smoothing_on is not None:
                raise ValueError("smoothing_on is only available for standard DFT-D3.")
        elif mesh_spacing is not None or mesh_dimensions is not None:
            raise ValueError("Mesh options are only available for Fourier DFT-D3.")
        if mesh_spacing is not None and (not math.isfinite(mesh_spacing) or mesh_spacing <= 0):
            raise ValueError("Fourier DFT-D3 mesh_spacing must be finite and positive.")
        if smoothing_on is not None and not 0 <= smoothing_on < cutoff:
            raise ValueError("DFT-D3 smoothing_on must be nonnegative and below the cutoff.")

        try:
            from nvalchemiops.torch.interactions.dispersion import D3Parameters, dftd3
        except ImportError as exc:
            raise ImportError("DFT-D3 requires nvalchemi-toolkit-ops. Install MatGL with the 'ops' extra.") from exc

        try:
            require_tensor_list_schema()
        except ImportError:
            self._neighbor_list = None
        else:
            from matgl.ext._alchmtk import _safe_nl

            self._neighbor_list = _safe_nl
        self._dftd3 = dftd3
        if smoothing_on is not None:
            from nvalchemiops import __version__ as ops_version
            from packaging.version import Version

            # Older kernels omitted the switching factor from the coordination-number force and virial.
            if Version(ops_version) < Version("0.4.0"):
                raise ImportError("Smoothed DFT-D3 requires nvalchemi-toolkit-ops >= 0.4.0.")
        if method == "fourier":
            try:
                from nvalchemiops.torch.interactions.dispersion import FourierD3Parameters, fourier_dftd3
            except ImportError as exc:
                raise ImportError("Fourier DFT-D3 requires nvalchemi-toolkit-ops >= 0.5.0.") from exc
            self._fourier_dftd3 = fourier_dftd3
            self._fourier_parameter_type = FourierD3Parameters

        if isinstance(d3_params, D3Parameters):
            params = d3_params
        else:
            if d3_params is None:
                tables = _load_default_d3_tables()
            elif isinstance(d3_params, (str, Path)):
                tables = torch.load(Path(d3_params).expanduser(), map_location="cpu", weights_only=True)
            else:
                tables = d3_params
            params = D3Parameters(
                rcov=tables["rcov"], r4r2=tables["r4r2"], c6ab=tables["c6ab"], cn_ref=tables["cn_ref"]
            )
        self._params = params.to(device="cpu")
        supported = (self._params.rcov > 0) & (self._params.r4r2 > 0)
        supported &= torch.isfinite(self._params.rcov) & torch.isfinite(self._params.r4r2)
        diagonal = self._params.c6ab.diagonal(dim1=0, dim2=1)
        supported &= ((diagonal > 0) & torch.isfinite(diagonal)).any(dim=(0, 1))
        self._elements = set(supported.nonzero().flatten().tolist()) - {0}
        self._fourier_cache: tuple[tuple[int, ...], FourierD3Parameters] | None = None
        self._damping = (a1, a2, s8)
        self._s6 = s6
        self._method = method
        self._cutoff = cutoff
        self._smoothing_on = 1e10 if smoothing_on is None else smoothing_on / units.Bohr
        self._smoothing_off = 1e10 if smoothing_on is None else cutoff / units.Bohr
        self._mesh_spacing = None if mesh_spacing is None else mesh_spacing / units.Bohr
        self._mesh_dimensions = mesh_dimensions

    def _fourier_parameters(self, species: tuple[int, ...], device: torch.device) -> FourierD3Parameters:
        if self._fourier_cache is not None and self._fourier_cache[0] == species:
            params = self._fourier_cache[1].to(device=device)
        else:
            tables = self._params
            params = self._fourier_parameter_type.from_tables(
                tables.rcov, tables.r4r2, tables.c6ab, tables.cn_ref, species=species, device=device
            )
        self._fourier_cache = (species, params)
        return params

    @torch.no_grad()
    def calculate(
        self, atoms: Atoms, *, device: torch.device, compute_stress: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Return the correction energy in eV, forces in eV/Å and optional stress in eV/Å³."""
        periodic = bool(atoms.pbc.any())
        if self._method == "fourier" and not atoms.pbc.all():
            raise ValueError("Fourier DFT-D3 requires periodic boundaries along all three axes.")
        species = tuple(np.unique(atoms.numbers).tolist())
        missing = set(species) - self._elements
        if missing:
            raise ValueError(f"DFT-D3 reference parameters are missing atomic numbers {sorted(missing)}.")
        if not len(atoms):
            return 0.0, np.zeros((0, 3)), None

        # Warp runs on CPU and CUDA. Keep the ML potential's device when possible.
        if device.type not in ("cpu", "cuda"):
            device = torch.device("cpu")
        positions = torch.as_tensor(atoms.positions, dtype=torch.float64, device=device)
        numbers = torch.as_tensor(atoms.numbers, dtype=torch.int32, device=device)
        cell = pbc = None
        volume = None
        if periodic:
            volume = abs(float(np.linalg.det(atoms.cell.array)))
            if not math.isfinite(volume) or volume <= 0:
                raise ValueError("Periodic DFT-D3 requires a finite, nonzero cell volume.")
            cell = torch.as_tensor(atoms.cell.array, dtype=torch.float64, device=device)
            pbc = torch.as_tensor(atoms.pbc, device=device)

        # The dispersion cutoff is independent of the ML potential's graph cutoff.
        # Build in Å so the neighbor buffer uses the same density units as MatGL's other converters.
        if self._neighbor_list is None:
            # Older PyTorch can run both D3 kernels, but cannot register the
            # Toolkit-Ops neighbor list. ASE returns pairs sorted by source.
            i, j, offsets = neighbor_list("ijS", atoms, self._cutoff)
            pairs = torch.as_tensor(np.stack((i, j)), dtype=torch.int32, device=device)
            pointer = torch.as_tensor(first_neighbors(len(atoms), i), dtype=torch.int32, device=device)
            shifts = torch.as_tensor(offsets, dtype=torch.int32, device=device) if periodic else None
        else:
            pairs, pointer, shifts, _ = self._neighbor_list(
                positions=positions.float(), cutoff=self._cutoff, cell=None if cell is None else cell.float(), pbc=pbc
            )
        positions = positions / units.Bohr
        cell = None if cell is None else cell.unsqueeze(0) / units.Bohr
        cutoff = self._cutoff / units.Bohr
        compute_virial = compute_stress and periodic

        if self._method == "fourier":
            assert cell is not None  # Fourier D3 already validated all three PBC flags.
            fourier = self._fourier_dftd3(
                positions,
                numbers,
                *self._damping,
                s6=self._s6,
                fourier_d3_params=self._fourier_parameters(species, device),
                cutoff=cutoff,
                cell=cell,
                neighbor_list=pairs,
                neighbor_ptr=pointer,
                unit_shifts=shifts,
                mesh_spacing=self._mesh_spacing,
                mesh_dimensions=self._mesh_dimensions,
                compute_virial=compute_virial,
            )
            energy, forces = fourier[:2]
            virial = fourier[2] if len(fourier) == 3 else None
        else:
            if self._params.device != device:
                self._params = self._params.to(device=device)
            standard = self._dftd3(
                positions,
                numbers,
                *self._damping,
                s6=self._s6,
                s5_smoothing_on=self._smoothing_on,
                s5_smoothing_off=self._smoothing_off,
                d3_params=self._params,
                cell=cell,
                neighbor_list=pairs,
                neighbor_ptr=pointer,
                unit_shifts=shifts,
                compute_virial=compute_virial,
            )
            energy, forces = standard[:2]
            virial = standard[3] if len(standard) == 4 else None

        # The kernels return -dE/dstrain. ASE uses tensile-positive stress.
        stress = None if virial is None or volume is None else virial[0].cpu().numpy() * (-units.Hartree / volume)
        return energy.item() * units.Hartree, forces.cpu().numpy() * (units.Hartree / units.Bohr), stress
