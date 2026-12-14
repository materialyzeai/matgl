from __future__ import annotations

import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ase import Atoms, units
from packaging.version import Version

from matgl.apps.pes import Potential
from matgl.ext.ase import PESCalculator
from matgl.ext.dispersion import DFTD3
from matgl.models import TensorNet

DAMPING = {"a1": 0.4289, "a2": 4.4407, "s8": 0.7875}


@pytest.fixture
def d3_tables():
    # A single C6 reference for hydrogen disables coordination-dependent interpolation.
    c6ab = torch.zeros((2, 2, 5, 5))
    cn_ref = torch.full_like(c6ab, -1.0)
    c6ab[1, 1, 0, 0], cn_ref[1, 1, 0, 0] = 8.0, 0.0
    return {"rcov": torch.tensor([0.0, 1.6]), "r4r2": torch.tensor([0.0, 2.0]), "c6ab": c6ab, "cn_ref": cn_ref}


@pytest.fixture
def potential():
    model = TensorNet(element_types=("H",), cutoff=3.0, units=8, num_rbf=4, nblocks=1, use_warp=False)
    return Potential(model=model).double().eval()


def test_standard_d3_molecule(potential, d3_tables):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    reference = PESCalculator(potential)
    corrected = PESCalculator(potential, dispersion=DFTD3(d3_tables, cutoff=8.0, **DAMPING))
    # A finite ASE cell on a molecule must not introduce image interactions.
    distance = 4.2  # Outside the potential's own neighbor cutoff.
    atoms = Atoms("H2", positions=[[0, 0, 0], [distance, 0, 0]], cell=[5, 6, 7])
    atoms.calc = reference
    base_energy, base_forces = atoms.get_potential_energy(), atoms.get_forces()
    atoms.calc = corrected

    radius = distance / units.Bohr
    c6, c8 = 8.0, 96.0
    damping_radius = DAMPING["a1"] * np.sqrt(c8 / c6) + DAMPING["a2"]
    denom6, denom8 = radius**6 + damping_radius**6, radius**8 + damping_radius**8
    energy = -units.Hartree * (c6 / denom6 + DAMPING["s8"] * c8 / denom8)
    force = -(units.Hartree / units.Bohr) * (
        6 * c6 * radius**5 / denom6**2 + 8 * DAMPING["s8"] * c8 * radius**7 / denom8**2
    )
    assert atoms.get_potential_energy() == pytest.approx(base_energy + energy, abs=2e-8)
    assert atoms.get_potential_energy(force_consistent=True) == atoms.get_potential_energy()
    np.testing.assert_allclose(atoms.get_forces() - base_forces, [[-force, 0, 0], [force, 0, 0]], atol=2e-8)
    np.testing.assert_allclose(atoms.get_stress(), 0.0)


@pytest.mark.parametrize(("method", "pbc"), [("standard", (True, True, False)), ("standard", True), ("fourier", True)])
def test_periodic_d3_stress_and_forces(potential, d3_tables, method, pbc):
    ops = pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    if method == "fourier" and not hasattr(ops, "fourier_dftd3"):
        pytest.skip("Fourier DFT-D3 requires nvalchemi-toolkit-ops >= 0.5.0")
    from nvalchemiops import __version__ as ops_version

    options = {}
    if method == "fourier":
        options["mesh_dimensions"] = (16, 16, 16)
    elif Version(ops_version) >= Version("0.4.0"):
        options["smoothing_on"] = 5.0
    dispersion = DFTD3(d3_tables, method=method, cutoff=7.0, **DAMPING, **options)
    atoms = Atoms("H2", positions=[[0.4, 0.2, 0.5], [2.1, 1.6, 2.1]], cell=[5, 5.5, 6], pbc=pbc)
    reference = PESCalculator(potential, stress_unit="eV/A3", use_voigt=True)
    corrected = PESCalculator(potential, stress_unit="eV/A3", use_voigt=True, dispersion=dispersion)

    def energy_delta(config):
        config.calc = reference
        bare = config.get_potential_energy()
        config.calc = corrected
        return config.get_potential_energy() - bare

    atoms.calc = reference
    base_stress, base_forces = atoms.get_stress(), atoms.get_forces()
    atoms.calc = corrected
    stress, forces = atoms.get_stress() - base_stress, atoms.get_forces() - base_forces
    assert atoms.get_potential_energy() < reference.results["energy"]

    step = 1e-3
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[0, 0] += step
    minus.positions[0, 0] -= step
    expected_force = (energy_delta(minus) - energy_delta(plus)) / (2 * step)
    assert forces[0, 0] == pytest.approx(expected_force, abs=2e-6)

    # Compare the Voigt xy component with a numerical affine shear derivative.
    for config, strain in [(plus, step), (minus, -step)]:
        config.positions = atoms.positions
        deformation = np.eye(3)
        deformation[0, 1] = strain
        config.set_cell(atoms.cell @ deformation, scale_atoms=True)
    expected_stress = (energy_delta(plus) - energy_delta(minus)) / (2 * step * atoms.get_volume())
    assert stress[5] == pytest.approx(expected_stress, abs=2e-8)

    atoms.calc = PESCalculator(potential, stress_unit="GPa", dispersion=dispersion)
    assert atoms.get_stress(voigt=False)[0, 1] * units.GPa == pytest.approx(stress[5] + base_stress[5])


def test_periodic_fourier_d3_without_coordination_neighbors(d3_tables):
    ops = pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    if not hasattr(ops, "fourier_dftd3"):
        pytest.skip("Fourier DFT-D3 requires nvalchemi-toolkit-ops >= 0.5.0")
    dispersion = DFTD3(d3_tables, method="fourier", cutoff=2.0, mesh_spacing=0.4, **DAMPING)
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    device = torch.device("cpu")
    energy, forces, stress = dispersion.calculate(atoms, device=device, compute_stress=True)
    assert energy < 0  # Dispersion reaches periodic images beyond the coordination cutoff.
    np.testing.assert_allclose(forces, 0.0, atol=1e-8)
    assert stress is not None
    assert np.all(np.diag(stress) > 0)
    atoms.pbc = (True, True, False)
    with pytest.raises(ValueError, match="all three axes"):
        dispersion.calculate(atoms, device=device)


def test_d3_rejects_hessian_and_uncovered_elements(potential, d3_tables):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    dispersion = DFTD3(d3_tables, cutoff=8.0, **DAMPING)
    potential.calc_hessian = True
    with pytest.raises(ValueError, match="Hessians"):
        PESCalculator(potential, dispersion=dispersion)
    with pytest.raises(ValueError, match=r"missing atomic numbers \[2\]"):
        dispersion.calculate(Atoms("He"), device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"method": "unknown"}, "method must be"),
        ({"cutoff": 0.0}, "cutoff must be finite and positive"),
        ({"cutoff": float("inf")}, "cutoff must be finite and positive"),
        ({"s8": float("nan")}, "damping and scaling parameters must be finite"),
        ({"method": "fourier"}, "exactly one of mesh_spacing and mesh_dimensions"),
        (
            {"method": "fourier", "mesh_spacing": 0.4, "mesh_dimensions": (16, 16, 16)},
            "exactly one of mesh_spacing and mesh_dimensions",
        ),
        ({"method": "fourier", "mesh_spacing": 0.4, "smoothing_on": 4.0}, "smoothing_on is only available"),
        ({"mesh_dimensions": (16, 16, 16)}, "Mesh options are only available"),
        ({"method": "fourier", "mesh_spacing": -0.4}, "mesh_spacing must be finite and positive"),
        ({"smoothing_on": 8.0}, "smoothing_on must be nonnegative and below the cutoff"),
    ],
)
def test_d3_rejects_invalid_configuration(d3_tables, settings, message):
    options = {"cutoff": 8.0, **DAMPING} | settings
    with pytest.raises(ValueError, match=message):
        DFTD3(d3_tables, **options)


def test_d3_reports_missing_toolkit(d3_tables, monkeypatch):
    monkeypatch.setitem(sys.modules, "nvalchemiops.torch.interactions.dispersion", None)
    with pytest.raises(ImportError, match="Install MatGL with the 'ops' extra"):
        DFTD3(d3_tables, cutoff=8.0, **DAMPING)


def test_fourier_d3_reports_missing_kernel(d3_tables, monkeypatch):
    ops = pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    monkeypatch.delattr(ops, "fourier_dftd3", raising=False)
    with pytest.raises(ImportError, match=r"Fourier DFT-D3 requires nvalchemi-toolkit-ops >= 0\.5\.0"):
        DFTD3(d3_tables, method="fourier", cutoff=6.0, mesh_spacing=0.4, **DAMPING)


def test_smoothed_d3_requires_compatible_toolkit(d3_tables, monkeypatch):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    import nvalchemiops

    monkeypatch.setattr(nvalchemiops, "__version__", "0.3.1")
    with pytest.raises(ImportError, match=r"Smoothed DFT-D3 requires nvalchemi-toolkit-ops >= 0\.4\.0"):
        DFTD3(d3_tables, cutoff=8.0, smoothing_on=6.0, **DAMPING)


def test_d3_empty_geometry(d3_tables):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    dispersion = DFTD3(d3_tables, cutoff=8.0, **DAMPING)
    energy, forces, stress = dispersion.calculate(Atoms(), device=torch.device("cpu"), compute_stress=True)
    assert energy == 0.0
    assert forces.shape == (0, 3)
    assert stress is None


def test_d3_rejects_singular_periodic_cell(d3_tables):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    dispersion = DFTD3(d3_tables, cutoff=8.0, **DAMPING)
    atoms = Atoms("H", cell=[5, 5, 0], pbc=True)
    with pytest.raises(ValueError, match="finite, nonzero cell volume"):
        dispersion.calculate(atoms, device=torch.device("cpu"))


def test_standard_d3_moves_tables_to_fallback_device(d3_tables, monkeypatch):
    ops = pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    cpu = torch.device("cpu")
    params = ops.D3Parameters(**d3_tables)
    dispersion = DFTD3(params, cutoff=8.0, **DAMPING)
    atoms = Atoms("H2", positions=[[0, 0, 0], [4.2, 0, 0]])
    expected_energy, expected_forces, _ = dispersion.calculate(atoms, device=cpu)

    # Simulate cached CUDA tables and use the real CPU kernel for the fallback calculation.
    cached_params = Mock(spec=ops.D3Parameters, device=torch.device("cuda"))
    cached_params.to.return_value = params
    monkeypatch.setattr(dispersion, "_params", cached_params)
    energy, forces, stress = dispersion.calculate(atoms, device=torch.device("mps"))
    cached_params.to.assert_called_once_with(device=cpu)
    assert energy == pytest.approx(expected_energy)
    np.testing.assert_allclose(forces, expected_forces)
    assert stress is None
