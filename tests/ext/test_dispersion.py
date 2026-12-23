from __future__ import annotations

import sys
from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from packaging.version import Version

from matgl.apps.pes import Potential
from matgl.ext import dispersion as dispersion_module
from matgl.ext.ase import PESCalculator
from matgl.ext.dispersion import DFTD3
from matgl.models import TensorNet

DAMPING = {"a1": 0.4289, "a2": 4.4407, "s8": 0.7875}


def _require_d3(method):
    ops = pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    if method == "fourier" and not hasattr(ops, "fourier_dftd3"):
        pytest.skip("Fourier DFT-D3 requires nvalchemi-toolkit-ops >= 0.5.0")


@pytest.fixture
def d3_tables():
    # A single C6 reference for hydrogen disables coordination-dependent interpolation.
    c6ab = torch.zeros((2, 2, 5, 5))
    cn_ref = torch.full_like(c6ab, -1.0)
    c6ab[1, 1, 0, 0], cn_ref[1, 1, 0, 0] = 8.0, 0.0
    return {"rcov": torch.tensor([0.0, 1.6]), "r4r2": torch.tensor([0.0, 2.0]), "c6ab": c6ab, "cn_ref": cn_ref}


@pytest.fixture
def carbon_tables():
    # Carbon block of the Grimme tables used by the default download. Keep the
    # five coordination environments so these tests exercise C6 interpolation offline.
    rcov, r4r2 = torch.zeros(7), torch.zeros(7)
    rcov[6], r4r2[6] = 1.88972604, 3.10492826
    c6ab = torch.zeros((7, 7, 5, 5))
    cn_ref = torch.full_like(c6ab, -1.0)
    cn_ref[6, 6] = torch.tensor([0.0, 0.9868, 1.9985, 2.9987, 3.9844])[:, None]
    c6ab[6, 6] = torch.tensor(
        [
            [49.1130, 46.0681, 37.8419, 35.4129, 29.2830],
            [46.0681, 43.2452, 35.5219, 33.2540, 27.5206],
            [37.8419, 35.5219, 29.3602, 27.5063, 22.9517],
            [35.4129, 33.2540, 27.5063, 25.7809, 21.5377],
            [29.2830, 27.5206, 22.9517, 21.5377, 18.2067],
        ]
    )
    return {"rcov": rcov, "r4r2": r4r2, "c6ab": c6ab, "cn_ref": cn_ref}


@pytest.fixture
def potential():
    model = TensorNet(element_types=("H", "C"), cutoff=3.0, units=8, num_rbf=4, nblocks=1, use_warp=False)
    return Potential(model=model).double().eval()


@pytest.fixture(params=["default", "ase"])
def neighbor_backend(request, monkeypatch):
    """Exercise the same numerical references when list-based custom ops are unavailable."""
    if request.param == "ase":

        def unavailable():
            raise ImportError("No tensor list support")

        monkeypatch.setattr(dispersion_module, "require_tensor_list_schema", unavailable)


def test_standard_d3_molecule(potential, d3_tables, neighbor_backend):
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


@pytest.fixture
def d3_download(d3_tables, tmp_path, monkeypatch):
    source = tmp_path / "d3-reference.pt"
    torch.save(d3_tables, source)
    cache = tmp_path / "cache"
    monkeypatch.setattr(dispersion_module, "MATGL_CACHE", cache)
    monkeypatch.setattr(dispersion_module, "_D3_TABLE_URL", source.as_uri())
    monkeypatch.setattr(dispersion_module, "_D3_TABLE_SHA256", sha256(source.read_bytes()).hexdigest())
    return source, cache


def test_pes_d3_functional_downloads_and_reuses_tables(potential, d3_download, d3_tables):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    source, cache = d3_download
    atoms = Atoms("H2", positions=[[0, 0, 0], [4.2, 0, 0]])
    atoms.calc = PESCalculator(potential, dispersion=DFTD3(d3_tables, cutoff=25.0, **DAMPING))
    expected_energy, expected_forces = atoms.get_potential_energy(), atoms.get_forces()

    atoms.calc = PESCalculator(potential, dispersion="PBE")
    assert atoms.get_potential_energy() == pytest.approx(expected_energy)
    assert len(list(cache.glob("dftd3-*.pt"))) == 1

    source.unlink()
    atoms.calc = PESCalculator(potential, dispersion="pbe")
    assert atoms.get_potential_energy() == pytest.approx(expected_energy)
    np.testing.assert_allclose(atoms.get_forces(), expected_forces)


def test_d3_download_checks_reference_table_hash(d3_download, monkeypatch):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    _, cache = d3_download
    monkeypatch.setattr(dispersion_module, "_D3_TABLE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="Pass a local file via d3_params") as error:
        DFTD3(functional="pbe")
    assert "invalid hash value" in str(error.value.__cause__)
    assert not list(cache.iterdir())


def test_d3_preset_loads_explicit_table_file(d3_tables, tmp_path):
    pytest.importorskip("nvalchemiops.torch.interactions.dispersion")
    param_file = tmp_path / "d3-reference.pt"
    torch.save(d3_tables, param_file)
    atoms = Atoms("H2", positions=[[0, 0, 0], [4.2, 0, 0]])
    cpu = torch.device("cpu")
    explicit = DFTD3(d3_tables, a1=0.49484001, a2=5.73083694, s8=0.78981345, cutoff=25.0)
    preset = DFTD3(d3_params=param_file, functional="r2SCAN")
    expected_energy, expected_forces, _ = explicit.calculate(atoms, device=cpu)
    energy, forces, _ = preset.calculate(atoms, device=cpu)
    assert energy == pytest.approx(expected_energy)
    np.testing.assert_allclose(forces, expected_forces)


@pytest.mark.parametrize(("method", "pbc"), [("standard", (True, True, False)), ("standard", True), ("fourier", True)])
def test_periodic_d3_stress_and_forces(potential, d3_tables, method, pbc):
    _require_d3(method)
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
    _require_d3("fourier")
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


def test_fourier_d3_default_settings_match_explicit(d3_tables):
    _require_d3("fourier")
    default = DFTD3(d3_tables, functional="pbe", method="fourier")
    explicit = DFTD3(d3_tables, method="fourier", cutoff=6.0, mesh_spacing=0.5, **DAMPING)
    atoms = Atoms("H2", positions=[[0.4, 0.2, 0.5], [2.1, 1.6, 2.1]], cell=[5, 5.5, 6], pbc=True)
    cpu = torch.device("cpu")
    expected_energy, expected_forces, expected_stress = explicit.calculate(atoms, device=cpu, compute_stress=True)
    energy, forces, stress = default.calculate(atoms, device=cpu, compute_stress=True)
    assert energy == pytest.approx(expected_energy)
    np.testing.assert_allclose(forces, expected_forces)
    np.testing.assert_allclose(stress, expected_stress)


@pytest.mark.parametrize("method", ["standard", "fourier"])
def test_pes_d3_displaced_diamond_against_simple_dftd3(potential, carbon_tables, monkeypatch, method, neighbor_backend):
    _require_d3(method)
    monkeypatch.setattr(dispersion_module, "_load_default_d3_tables", lambda: carbon_tables)
    atoms = bulk("C", "diamond", a=3.57, cubic=True)
    atoms.positions[0] += [0.075, -0.040, 0.120]  # Break symmetry to get nonzero forces and shear.
    atoms.calc = PESCalculator(potential, stress_unit="eV/A3")
    energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()

    # Independent simple-dftd3 1.2.1 references with RationalDampingParam(method="pbe", atm=False).
    # Compare E, -gradient and virial / volume in eV, eV/Å and ASE Voigt eV/Å³, respectively.
    if method == "standard":
        # Pair and coordination cutoffs both 25 Å.
        dispersion = "pbe"
        expected_energy = -1.52436284
        expected_force = [-0.00029084, 0.00014485, -0.00047151]
        expected_stress = [0.03332635, 0.03332475, 0.03332991, 0.00002230, -0.00000971, 0.00003732]
        energy_tol, force_tol, stress_tol = 2e-6, 1e-6, 1e-6
    else:
        # Approximate the periodic sum with a 120 Å pair cutoff and a 6 Å coordination cutoff.
        # Allow for the finite reference sum and the default 0.5 Å Fourier mesh.
        dispersion = DFTD3(functional="pbe", method="fourier")
        expected_energy = -1.52642379
        expected_force = [-0.00029000, 0.00014108, -0.00047288]
        expected_stress = [0.03340810, 0.03340652, 0.03341163, 0.00002259, -0.00001000, 0.00003765]
        energy_tol, force_tol, stress_tol = 3e-5, 2e-5, 5e-6

    atoms.calc = PESCalculator(potential, dispersion=dispersion, stress_unit="eV/A3")
    assert atoms.get_potential_energy() - energy == pytest.approx(expected_energy, abs=energy_tol)
    np.testing.assert_allclose((atoms.get_forces() - forces)[0], expected_force, atol=force_tol)
    np.testing.assert_allclose(atoms.get_stress() - stress, expected_stress, atol=stress_tol)


def _graphite(spacing):
    return Atoms(
        "C4",
        scaled_positions=[(0, 0, 0), (1 / 3, 2 / 3, 0), (0, 0, 0.5), (2 / 3, 1 / 3, 0.5)],
        cell=[2.46, 2.46, 2 * spacing, 90, 90, 120],
        pbc=True,
    )


@pytest.mark.parametrize(
    ("method", "expected_mev", "atol"), [("standard", -60.11714, 0.01), ("fourier", -60.56999, 0.15)]
)
def test_d3_graphite_layer_spacing(carbon_tables, method, expected_mev, atol):
    _require_d3(method)
    dispersion = DFTD3(carbon_tables, functional="pbe", method=method)
    cpu = torch.device("cpu")
    graphite = _graphite(3.35)
    close, _, _ = dispersion.calculate(graphite, device=cpu)
    expanded, _, _ = dispersion.calculate(_graphite(6.0), device=cpu)
    # simple-dftd3 1.2.1, two-body PBE-D3(BJ), pair/CN radii 25/25 Å and 80/6 Å, respectively.
    assert 1000 * (close - expanded) / len(graphite) == pytest.approx(expected_mev, abs=atol)


def test_fourier_d3_graphite_mesh_convergence(carbon_tables):
    _require_d3("fourier")
    cpu = torch.device("cpu")
    fixed = DFTD3(carbon_tables, functional="pbe", method="fourier", mesh_dimensions=(10, 10, 48))
    refined = DFTD3(carbon_tables, functional="pbe", method="fourier", mesh_dimensions=(20, 20, 96))
    for spacing in (3.0, 3.35, 3.50, 3.75, 4.5, 6.0):
        atoms = _graphite(spacing)
        energy, _, _ = fixed.calculate(atoms, device=cpu)
        reference, _, _ = refined.calculate(atoms, device=cpu)
        assert abs(energy - reference) / len(atoms) < 1e-6  # 1 µeV/atom


@pytest.mark.parametrize("spacing", [3.50, 3.75])
def test_fourier_d3_fixed_mesh_graphite_stress(carbon_tables, spacing):
    # Straddle cell heights where a 0.5 Å automatic mesh would change size.
    # On a fixed grid the energy derivative should still match the normal stress.
    _require_d3("fourier")
    cpu = torch.device("cpu")
    fixed = DFTD3(carbon_tables, functional="pbe", method="fourier", mesh_dimensions=(10, 10, 48))
    atoms = _graphite(spacing)
    _, _, stress = fixed.calculate(atoms, device=cpu, compute_stress=True)
    strain = 1e-4
    plus, _, _ = fixed.calculate(_graphite(spacing * (1 + strain)), device=cpu)
    minus, _, _ = fixed.calculate(_graphite(spacing * (1 - strain)), device=cpu)
    assert stress[2, 2] == pytest.approx((plus - minus) / (2 * strain * atoms.get_volume()), abs=2e-8)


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
        (
            {"method": "fourier", "mesh_spacing": 0.4, "mesh_dimensions": (16, 16, 16)},
            "accepts either mesh_spacing or mesh_dimensions",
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


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "requires a functional preset or all of a1, a2, and s8"),
        ({"functional": "unknown"}, "Unknown DFT-D3 functional"),
        ({"functional": "pbe", "s6": 0.5}, "Choose a DFT-D3 functional preset or explicit damping coefficients"),
    ],
)
def test_d3_rejects_ambiguous_damping(d3_tables, settings, message):
    with pytest.raises(ValueError, match=message):
        DFTD3(d3_tables, **settings)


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
