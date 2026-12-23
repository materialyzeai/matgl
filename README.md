[![GitHub license](https://img.shields.io/github/license/materialyzeai/matgl)](https://github.com/materialyzeai/matgl/blob/main/LICENSE)
[![Lint](https://github.com/materialyzeai/matgl/workflows/Lint/badge.svg)](https://github.com/materialyzeai/matgl/workflows/Lint/badge.svg)
[![Test](https://github.com/materialyzeai/matgl/actions/workflows/test.yml/badge.svg)](https://github.com/materialyzeai/matgl/actions/workflows/test.yml)
[![Downloads](https://static.pepy.tech/badge/matgl)](https://pepy.tech/project/matgl)
[![codecov](https://codecov.io/gh/materialyzeai/matgl/branch/main/graph/badge.svg?token=3V3O79GODQ)](https://codecov.io/gh/materialyzeai/matgl)
[![PyPI](https://img.shields.io/pypi/v/matgl?logo=pypi&logoColor=white)](https://pypi.org/project/matgl?logo=pypi&logoColor=white)

# Materials Graph Library <img src="https://github.com/materialyzeai/matgl/blob/main/assets/MatGL.png?raw=true" alt="matgl" width="30%" style="float: right">

## Official Documentation

<https://matgl.ai>

## Introduction

MatGL (Materials Graph Library) is a graph deep learning library for materials science. Mathematical graphs are a
natural representation for a collection of atoms. Graph deep learning models have been shown to consistently deliver
exceptional performance as surrogate models for the prediction of materials properties. The goal is for MatGL to serve
as an extensible platform to develop and share materials graph deep learning models.

This first version of MatGL is a collaboration between the [Materialyze.AI][materialyze] and Intel Labs.

MatGL is part of the MatML ecosystem, which includes the [MatGL] (Materials Graph Library) and [maml] (MAterials
Machine Learning) packages, the [MatPES] (Materials Potential Energy Surface) dataset, and the [MatCalc] (Materials
Calculator).

## Status

Major milestones are summarized below. Please refer to the [changelog] for details.

- v3.0.0 (May 5 2026): PyG implementations of `M3GNet` and `QET`. Corrected message-passing convention in
  `TensorNet`, `M3GNet`, and `QET`. New pre-trained weights re-released on Hugging Face (`materialyze` org), which
  is now the canonical source for all matgl models.
- v2.0.0 (Nov 13 2025): [QET] architecture added. PYG backend is now the default.
- v1.3.0 (Aug 12 2025): Pretrained molecular potentials and PyG framework added.
- v1.1.0 (May 7 2024): Implementation of [CHGNet] + pre-trained models.
- v1.0.0 (Feb 14 2024): Implementation of [TensorNet] and [SO3Net].
- v0.5.1 (Jun 9 2023): Model versioning implemented.
- v0.5.0 (Jun 8 2023): Simplified saving and loading of models. Now models can be loaded with one line of code!
- v0.4.0 (Jun 7 2023): Near feature parity with original TF implementations. Re-trained M3Gnet universal potential now
  available.
- v0.1.0 (Feb 16 2023): Initial implementations of M3GNet and MEGNet architectures have been completed. Expect
  bugs!

## Major update: v3.0.0 (May 2026)

> **DGL support removed.** The DGL backend has been removed. matgl now targets PyTorch Geometric (PyG) exclusively.
> Models that previously had only DGL implementations have either been ported to PyG or removed.

A bug in the message-passing convention of `TensorNet`, `M3GNet`, and `QET` has been corrected:
edge messages are now aggregated onto the source (center) node so each atom correctly collects information from
its neighbors. Pre-trained weights generated under the old convention are no longer numerically valid. New weights
— including `TensorNet-PES-MatPES-PBE-2025.2` and the PyG `M3GNet` / `QET` potentials — have been retrained
against the corrected convention and uploaded to the [`materialyze`](https://huggingface.co/materialyze) Hugging
Face org, which is now the canonical (and only) source for matgl pre-trained models. The legacy GitHub
`pretrained_models/` download fallback (`RemoteFile`, `PRETRAINED_MODELS_BASE_URL`) has been removed in this
release.

## Current Architectures

<div style="float: left; padding: 10px; width: 200px">
<img src="https://github.com/materialyzeai/matgl/blob/main/assets/MxGNet.png?raw=true" alt="m3gnet_schematic">
<p>Figure: Schematic of M3GNet/MEGNet</p>
</div>

Here, we summarize the currently implemented architectures in MatGL. It should be stressed that this is by no means
an exhaustive list, and we expect new architectures to be added by the core MatGL team as well as other contributors
in the future.

- [QET], pronounced as "ket", is a charge-equilibrated TensorNet architecture. It is an
  equivariant, charge-aware architecture that attains linear scaling with system size via an analytically solvable
  charge-equilibration scheme. A pre-trained QET-MatQ FP is available, which matches state-of-the-art FPs on standard
  materials property benchmarks but delivers qualitatively different predictions in systems dominated by charge
  transfer, e.g., NaCl–\ce{CaCl2} ionic liquid, reactive processes at the Li/\ce{Li6PS5Cl} solid-electrolyte interface,
  and supports simulations under applied electrochemical potentials.
- [TensorNet] is an O(3)-equivariant message-passing neural network architecture that leverages Cartesian tensor
  representations. It is a generalization of the [SO3Net] architecture, which is a minimalist SO(3)-equivariant neural
  network. In general, TensorNet has been shown to be much more data and parameter efficient than other equivariant
  architectures. It is currently the default architecture used in the [Materials Virtual Lab].
- [Crystal Hamiltonian Graph Network (CHGNet)][chgnet] is a graph neural network based MLIP. CHGNet involves atom
  graphs to capture atom bond relations and bond graph to capture angular information. It specializes in
  capturing the atomic charges through learning and predicting DFT atomic magnetic moments.
  See [original implementation][chgnetrepo]
- [Materials 3-body Graph Network (M3GNet)][m3gnet] is an invariant graph neural network architecture that
  incorporates 3-body interactions. An additional difference is the addition of the coordinates for atoms and
  the 3×3 lattice matrix in crystals, which are necessary for obtaining tensorial quantities such as forces and
  stresses via auto-differentiation. As a framework, M3GNet has diverse applications, including **Interatomic potential development.**
  With the same training data, M3GNet performs similarly to state-of-the-art
  machine learning interatomic potentials (MLIPs). However, a key feature of a graph representation is its
  flexibility to scale to diverse chemical spaces. One of the key accomplishments of M3GNet is the development of a
  [*foundation potential*][m3gnet] that can work across the entire periodic table of the elements by training on
  relaxations performed in the [Materials Project][mp]. Like the previous MEGNet architecture, M3GNet can be used to
  develop surrogate models for property predictions, achieving in many cases accuracies that are better or similar to
  other state-of-the-art ML models.
- [MatErials Graph Network (MEGNet)][megnet] is an implementation of DeepMind's [graph networks][graphnetwork] for
  machine learning in materials science. We have demonstrated its success in achieving low prediction errors in a broad
  array of properties in both [molecules and crystals][megnet]. New releases have included our recent work on
  [multi-fidelity materials property modeling][mfimegnet]. Figure 1 shows the sequential update steps of the graph
  network, whereby bonds, atoms, and global state attributes are updated using information from each other, generating
  an output graph.

For detailed performance benchmarks, please refer to the publications in the [References](#references) section.

## Installation

MatGL can be installed via pip:

```bash
pip install matgl
```

Two optional [acceleration backends](#acceleration-backends) are available — pick one based on your hardware:

```bash
pip install matgl[ops]    # NVIDIA Warp kernels for TensorNet/QET (NVIDIA GPU, train + infer)
pip install matgl[jax]    # JAX/XLA inference for TensorNet/QET (CPU / CUDA / Apple Silicon)
```

On PyTorch 2.16 with PyG 2.8, import `matgl` before `torch_geometric`. MatGL handles the
removed TorchScript decorators when it imports PyG. For TorchSim 0.6, import
`from matgl.ext.torch_sim import MatGLModel` before `import torch_sim`.

## LAMMPS support

MatGL ships a native LAMMPS `pair_style matgl` that evaluates a TorchScript-compiled MatGL **TensorNet** or
**M3GNet** PES (energies, forces, and virials) on every timestep via LibTorch, with both a CPU/serial pair style
and a Kokkos GPU/host variant (`pair_style matgl/kk`). Export a LAMMPS-loadable model from a pre-trained TensorNet
or M3GNet with `mgl create-lammps-model`. Build and usage instructions, the input-deck syntax, and current
limitations are in [`lammps/README.md`](lammps/README.md).

The C++ pair style requires a TorchScript artifact. Export it with a PyTorch build that provides
`torch.jit.script`, which PyTorch 2.16 removed. The `--no-script` option writes a Python-only checkpoint.

## Docker images

Docker images are built from [`docker/`](docker) and published to [materialyzeai/matgl] on Docker Hub with every
release, tagged by version and `latest`:

- `materialyzeai/matgl:latest` — matgl (linux/amd64, linux/arm64).
- `materialyzeai/matgl:latest-kokkos-cpu` — matgl plus LAMMPS with KOKKOS (OpenMP) and `pair_style matgl` /
  `matgl/kk`, also importable as the `lammps` Python module (linux/amd64). If you wish to use MatGL with LAMMPS, this
  is probably the easiest option.

A CUDA Kokkos variant can be built locally from `docker/Dockerfile.kokkos`.

## Usage

Pre-trained M3GNet universal potential and MEGNet models for the Materials Project formation energy and
multi-fidelity band gap are now available.

### Command line (from v0.6.2)

A CLI tool now provides the capability to perform quick relaxations or predictions using pre-trained models, as well
as other simple administrative tasks (e.g., clearing the cache). Some simple examples:

1. To perform a relaxation,

    ```bash
    mgl relax --infile Li2O.cif --outfile Li2O_relax.cif
    ```

2. To use one of the pre-trained property models,

    ```bash
    mgl predict --model M3GNet-Eform-MP-2019.4.1 --infile Li2O.cif
    ```

3. To clear the cache,

    ```bash
    mgl clear
    ```

For a full range of options, use `mgl -h`.

## Obtaining Models

Pre-trained MatGL models can be loaded from (and published to) the [Hugging Face Hub]. Any repo that contains the standard matgl
serialization artifacts (`model.pt`, `state.pt`, and `model.json`) can be loaded directly using `matgl.load_model` by
passing the repo id in `"owner/name"` form. Pre-trained models released by the [Materialyze] lab can be found under the
[Materialyze Hugging Face Organization](https://huggingface.co/materialyze).

```python
import matgl

# Load directly from a Hugging Face Hub repo id.
model = matgl.load_model("materialyze/TensorNet-PES-MatPES-r2SCAN-2025.2")

# For materialyze org, you can also just use the bare model names directly.
model = matgl.load_model("TensorNet-PES-MatPES-r2SCAN-2025.2")
```

To publish a trained model to the Hugging Face Hub, use `push_to_hub` (requires `huggingface-cli login` or a `token`):

```python
model.push_to_hub("your-username/your-matgl-model", private=False)
```

To list available matgl models, you can use the `HfApi`:

```python
from huggingface_hub import HfApi
hf = HfApi()
print(list(hf.list_models(filter="matgl")))
```

### Model Usage

The following is an example of a prediction of the formation energy for CsCl.

```python
from pymatgen.core import Lattice, Structure
import matgl

model = matgl.load_model("M3GNet-Eform-MP-2019.4.1")

# This is the structure obtained from the Materials Project.
struct = Structure.from_spacegroup("Pm-3m", Lattice.cubic(4.1437), ["Cs", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
eform = model.predict_structure(struct)
print(f"The predicted formation energy for CsCl is {float(eform.numpy()):.3f} eV/atom.")
```

## Acceleration backends

By default, matgl runs `TensorNet` / `QET` in eager PyTorch on whichever device the model lives on. Two optional
backends accelerate the inner loop of MD and relaxation: **NVIDIA Warp** (training + inference, NVIDIA GPU only)
and **JAX** (inference only, portable across CPU / CUDA / Apple Silicon). They are mutually exclusive — pick one
based on the hardware and workflow.

| Backend         | Install                  | Hardware             | Training | Inference | Models          | Typical speedup vs eager PyTorch    |
| --------------- | ------------------------ | -------------------- | -------- | --------- | --------------- | ----------------------------------- |
| PyTorch (default) | `pip install matgl`      | CPU / CUDA / MPS     | yes      | yes       | all             | 1x baseline                         |
| **Warp**        | `pip install matgl[ops]` | NVIDIA GPU (CUDA)    | yes      | yes       | TensorNet / QET | ~2-3x speed + memory at train+infer |
| **JAX**         | `pip install matgl[jax]` | CPU / CUDA / Metal   | no       | yes       | TensorNet / QET | ~2-3.5x at inference                |

**How to choose:**

- **Training a TensorNet / QET on an NVIDIA GPU** — install the `[ops]` extra and use Warp. It is the only backend
  that accelerates the *training* loop, and it cuts memory as well as wall time. `MGLPotentialTrainer` and the
  models pick it up automatically; pass `use_warp=False` only if you need to fall back.
- **Production MD or relaxation on an NVIDIA GPU** — Warp is still usually the right answer because it covers the
  full forward+backward and is auto-detected. Try JAX if you want a single fused XLA program (e.g. for very long
  trajectories with the same cell size) and want to compare.
- **Inference on Apple Silicon, CPU-only nodes, or non-CUDA accelerators** — use JAX (`[jax]` extra). It is the
  only accelerated path on Metal and is typically the fastest path on CPU. See the [JAX subsection](#jax-accelerated-inference-experimental)
  for the `applejax` Metal plugin and Apple-Silicon benchmarks.
- **Other architectures (MEGNet, CHGNet, SO3Net, M3GNet)** — neither extra applies; eager PyTorch is the path.
- **Training on non-NVIDIA hardware** — eager PyTorch on the available device. JAX does not yet cover the training
  path in matgl.

### Warp-accelerated TensorNet / QET (NVIDIA GPU)

Warp acceleration is provided by the [`nvalchemi-toolkit-ops`](https://pypi.org/project/nvalchemi-toolkit-ops/)
package, contributed by the NVIDIA Alchemi team. It replaces the PyG message-passing layers in `TensorNet` (and
therefore in `QET`, which composes a TensorNet) with hand-written NVIDIA Warp CUDA kernels for the embedding,
interaction, and tensor decomposition / composition steps, yielding **~2-3x speed and memory reduction** in both
training and inference relative to the plain PyG path.

Install the extra:

```bash
pip install matgl[ops]
```

New `TensorNet` and `QET` models use Warp when the installed PyTorch build supports its custom operators.
Otherwise they use the PyG implementation.

```python
from matgl.models import TensorNet

# Select Warp automatically on compatible builds.
model = TensorNet(element_types=("H", "C", "N", "O"))

# Force the plain PyG implementation for debugging / parity tests.
model_pyg = TensorNet(element_types=("H", "C", "N", "O"), use_warp=False)
```

A loaded pre-trained `Potential` works the same way — `matgl.load_model("TensorNet-PES-MatPES-r2SCAN-2025.2")` will
use Warp kernels when available, with no code change in `PESCalculator` /
`MolecularDynamics` / `Relaxer`. Warp requires an NVIDIA GPU at run time; on CPU-only or non-CUDA devices, leave
the extra uninstalled (or pass `use_warp=False`) and use the JAX path below instead.

### DFT-D3(BJ) dispersion in ASE

With `matgl[ops]`, `PESCalculator` can add two-body DFT-D3(BJ) to a potential's energy,
forces, and periodic stress. Standard D3 supports molecules and periodic systems, including
slabs. The particle-mesh Fourier method requires 3D periodicity and `nvalchemi-toolkit-ops>=0.5.0`.
Both dispersion methods run on CPU or CUDA. Dispersion-corrected Hessians are unavailable.
On PyTorch builds that cannot register the Toolkit-Ops neighbor list (including 2.5 and 2.6),
ASE constructs the neighbor list on CPU. Toolkit-Ops still evaluates D3 on the selected device.

The [graphite and diamond notebook](examples/DFT-D3%20Dispersion%20in%20Graphite%20and%20Diamond.ipynb)
compares both methods with a pretrained TensorNet potential, plots how the D3 energy changes
with graphite layer spacing, and checks the force on a displaced carbon atom in diamond.

Choose a BJ preset for the potential's reference functional. Preset names are case-insensitive
and include PBE, PBE0, r2SCAN, and B3LYP. Add the correction to a potential trained on reference
data without that dispersion contribution to avoid counting it twice.

```python
from matgl.ext.ase import PESCalculator
from matgl.ext.dispersion import DFTD3

# Standard PBE-D3(BJ) with a 25 Å cutoff.
atoms.calc = PESCalculator(potential, dispersion="pbe", stress_unit="eV/A3")

# For a fully periodic system, use a 6 Å coordination cutoff and a 0.5 Å mesh spacing.
fourier = DFTD3(functional="pbe", method="fourier")
atoms.calc = PESCalculator(potential, dispersion=fourier, stress_unit="eV/A3")
```

MatGL downloads the Grimme reference tables once into `~/.cache/matgl/` and checks the download's SHA-256.
For offline setup, pass `DFTD3(d3_params="/path/to/dftd3_parameters.pt", functional="pbe")` with a local
table file, such as one generated by the ALCHEMI Toolkit-Ops example.
[Reference tables](https://github.com/orbital-materials/orb-models/blob/d5afa3559dc48e74494c6e96c84bc6d647d3f359/orb_models/forcefield/inference/dftd3_parameters.pt) · [Toolkit-Ops example](https://nvidia.github.io/nvalchemi-toolkit-ops/main/examples/dispersion/01_dftd3_molecule.html)

Standard D3 truncates pair interactions at the real-space cutoff. Fourier D3 sums dispersion over
periodic images and applies the cutoff only to its modified coordination-number function. These
differences can give slightly different energies. `PESCalculator` adds the D3 energy and forces
to the potential's predictions and converts the periodic virial to stress.

When scanning cell dimensions, the automatic Fourier grid can change size and introduce small
energy jumps. Use `mesh_dimensions=(nx, ny, nz)` to keep the grid fixed and check convergence
at the largest cell. For standard D3, `smoothing_on` sets the start of the switching interval.

Use `DFTD3` to override the cutoff or supply explicit `a1`, `a2`, `s8`,
and optional `s6` in place of a preset. Cutoffs and mesh spacing are in Å. The `a2` coefficient is in Bohr.
[BJ parameter database](https://github.com/dftd3/simple-dftd3/blob/v1.3.0/assets/parameters.toml)

### JAX-accelerated inference (experimental)

The optional `matgl.ext.jax` subpackage reimplements the **inference path** (energy + forces + stress) of the PyG-backend
**TensorNet** and **QET** models in [JAX](https://docs.jax.dev). A pre-trained PyTorch potential is converted to a JAX
parameter tree and JIT-compiled by XLA into a single fused program, giving a portable (CPU / CUDA / Apple-Silicon)
**~2-3.5x speedup** over eager PyTorch for the MD / relaxation inner loop — without the NVIDIA-Warp dependency. It
requires the `jax` extra (`pip install matgl[jax]`).

`JAXPESCalculator` is a drop-in twin of `matgl.ext.ase.PESCalculator` and plugs into the usual `MolecularDynamics` /
`Relaxer` workflows:

```python
import matgl
from matgl.ext.jax import JAXPESCalculator

potential = matgl.load_model("TensorNet-PES-MatPES-r2SCAN-2025.2")
atoms.calc = JAXPESCalculator(potential, stress_unit="eV/A3")  # any ASE Atoms
```

Energies, forces and stresses match the PyTorch reference to float64 precision. The backend is inference-only and
PyG-only; training still goes through the standard PyTorch path. See `dev/jax_benchmark.py` for the benchmark harness.

#### Apple Silicon (Metal GPU)

On Apple Silicon the JAX backend is the recommended inference path. With the
community [`applejax`](https://github.com/danielpcox/applejax) PJRT plugin
(`pip install applejax`), the same `JAXPESCalculator` runs on the Metal GPU
via MLX. Benchmarks on an M5 Pro for **TensorNet** (energy + forces + stress
per step) show:

Speedups relative to PyTorch CPU are shown in brackets.

| Atoms |   PyTorch CPU |      PyTorch MPS |             JAX CPU |       **JAX Metal** |
| ----: | ------------: | ---------------: | ------------------: | ------------------: |
|     2 |        4.9 ms |  9.7 ms (0.50x)  |  **1.9 ms (2.62x)** |     8.5 ms (0.57x)  |
|    64 |       22.5 ms | 19.9 ms (1.13x)  |  **6.6 ms (3.43x)** |    12.6 ms (1.79x)  |
|   216 |       48.3 ms | 24.8 ms (1.95x)  |     18.0 ms (2.69x) | **17.9 ms (2.70x)** |
|   512 |       96.5 ms | 52.4 ms (1.84x)  |     35.9 ms (2.69x) | **31.2 ms (3.09x)** |
|  1000 |      189.6 ms | 100.6 ms (1.88x) |     72.9 ms (2.60x) | **57.7 ms (3.29x)** |
|  5832 |     1057.6 ms | 591.9 ms (1.79x) |    708.5 ms (1.49x) | **437.7 ms (2.42x)** |

JAX-Metal wins from ~500 atoms upward (1.3-1.7x over PyTorch MPS); JAX-CPU is
the fastest path for small cells. A 1 ps NVE MD on LiFePO4 with
`TensorNet-PES-MatPES-r2SCAN-2025.2` shows energy drift of 0.0007 meV/atom/ps
on JAX-Metal vs 0.0006 meV/atom/ps on PyTorch-CPU (statistically identical).

Caveats: `applejax` is float32-only (the existing float64 parity tests are
relaxed automatically) and pins `jaxlib==0.9.x`, so install it in a separate
venv from the main matgl dev environment. **QET is not yet supported on
JAX-Metal** -- the Gaussian-smeared Coulomb potential uses `jax.scipy.special.erf`,
which `applejax` currently lowers to an unsupported `stablehlo.composite` op
([applejax issue](https://github.com/danielpcox/applejax/issues)).

#### NVIDIA GPUs (Hopper H200, Ampere A40)

Benchmarks on a single H200 and a single A40 for `TensorNet-PES-MatPES-PBE-2025.2` (energy + forces + stress per step) show:

Speedups relative to PyTorch eager on the same GPU are shown in brackets. Bold marks the fastest non-eager backend at each size.

| **Atoms** | **Eager (H200)** | **Warp (H200)** | **JAX (H200)** | **Eager (A40)** | **Warp (A40)** | **JAX (A40)** |
|------:|-------------:|------------:|---------------:|------------:|-----------:|--------------:|
|    2  |     14.5 ms  | 18.9 ms (0.77x) | **3.8 ms (3.80x)** |     26.2 ms  | 32.6 ms (0.81x) | **12.3 ms (2.14x)** |
|   64  |     14.8 ms  | 19.2 ms (0.77x) | **4.3 ms (3.41x)** |     26.9 ms  | 32.8 ms (0.82x) |  **6.2 ms (4.31x)** |
|  216  |     16.3 ms  | 20.0 ms (0.81x) | **6.8 ms (2.38x)** |     30.3 ms  | 33.1 ms (0.92x) | **10.2 ms (2.96x)** |
|  512  |     19.4 ms  | 21.5 ms (0.90x) | **8.9 ms (2.18x)** |     52.6 ms  | 39.9 ms (1.32x) | **17.0 ms (3.10x)** |
| 1000  |     30.4 ms  | 24.3 ms (1.25x) | **14.6 ms (2.08x)** |    96.9 ms  | **37.5 ms (2.59x)** | 33.4 ms (2.90x) |
| 1728  |     48.1 ms  | 28.8 ms (1.67x) | **28.5 ms (1.69x)** |   163.9 ms  | **49.1 ms (3.34x)** | 71.8 ms (2.28x) |
| 2744  |     72.6 ms  | **34.2 ms (2.12x)** | 62.3 ms (1.16x) |   258.4 ms  | **67.4 ms (3.84x)** | 150.6 ms (1.72x) |
| 4096  |    105.9 ms  | **43.4 ms (2.44x)** | 44.8 ms (2.36x) |   385.7 ms  | **100.3 ms (3.84x)** | 156.9 ms (2.46x) |

Larger systems and slower GPUs benefit more from Warp.

## Model Training

In the PES training, the unit of energies, forces and stresses (optional) in the training, validation and test sets is extremely important to be consistent with the unit used in MatGL.

- energies: a list of energies with unit eV.
- forces: a list of nx3 force matrix with unit eV/Å, where n is the number of atom in each structure. n does not need to be the same for all structures.
- stresses: a list of 3x3 stress matrices with unit GPa (optional)

Note: For stresses, we use the convention that compressive stress gives negative values. Stresses obtained from VASP calculations (default unit is kBar) should be multiplied by -0.1 to work directly with the model.

`Potential` and `MGLPotentialTrainer` apply `E = data_std * E_model + data_mean + E_element_refs`.
`data_mean` is a constant added once per structure, independent of atom count. Keep it at `0.0` for an
extensive potential and supply atomic energy offsets through `element_refs`. `data_std` scales total
energies and their derivatives, including forces and stresses.

For structure-property training, `ModelLightningModule` applies its `data_mean` and `data_std` in the loss.
Calling `lit.model.save(...)` saves the raw model. To retain that normalization in an inference model, save
the existing target-transform wrapper:

```python
from matgl.data.transformer import Normalizer
from matgl.models import TransformedTargetModel

exported = TransformedTargetModel(lit.model, Normalizer(lit.data_mean, lit.data_std))
exported.save("property-model")
```

### `MGLPotentialTrainer`

`matgl.utils.training.MGLPotentialTrainer` is a high-level wrapper around `PotentialLightningModule` and `pl.Trainer` with sensible MatPES-tuned defaults (Huber loss, automatic stress weight, Adam + CosineAnnealingLR). Dataset construction is delegated to a sibling `MGLDatasetLoader` factory; the trainer itself only consumes pre-built `MGLDataset`s.

#### CLI training and evaluation

The CLI accepts MatPES-shaped JSON/JSONL and ASE Extended XYZ files. To train TensorNet from scratch and evaluate the saved potential:

```bash
mgl train -i training.extxyz -m TensorNet -o TensorNet-local --epochs 100
mgl evaluate -i test.extxyz -m TensorNet-local
```

For Extended XYZ, the default fields are `energy`, `forces`, `stress`, `charges`, and `magmoms`; override them with `--energy-key`, `--forces-key`, and the corresponding key options. Energies and forces are expected in eV and eV/Å. Stress defaults to ASE's eV/Å³ convention and is converted to matgl's GPa convention. Files can mix periodic structures, partially periodic slabs, and nonperiodic molecules. Use `--model-kwargs '{"units": 128, "nblocks": 3}'` for architecture options, or pass a saved potential instead of `TensorNet` to fine-tune it.

#### Joint molecular and materials training

`MGLDatasetLoader.from_extxyz` and `from_json` accept molecules and periodic structures in the same dataset. For a custom `MGLDataset`, use `matgl.ext.pymatgen.System2Graph(element_types=model.element_types, cutoff=model.cutoff)` to dispatch between `Molecule2Graph` and `Structure2Graph` with one element ordering.

```python
from matgl import MGLDatasetLoader, MGLPotentialTrainer
from matgl.models import TensorNet

dataset = MGLDatasetLoader.from_extxyz("molecules_and_materials.extxyz")
model = TensorNet(element_types=dataset.element_types, is_intensive=False, cutoff=5.0)
trainer = MGLPotentialTrainer(model, batch_size=16, max_epochs=100)
potential = trainer.fit(dataset, save_path="joint-potential")
```

Missing targets are represented by NaN and excluded separately for each property with `allow_missing_labels=True` (the high-level trainer default). Each Extended XYZ frame needs at least energy or forces. Molecular bulk stress is always excluded, even if a file supplies a finite molecular stress target; `Potential` returns zeros for these stress rows. Leave `stress_weight=None` to select 0.1 when periodic stress labels are available and 0.0 otherwise, or set an explicit weight. The lower-level `PotentialLightningModule` retains its explicit `allow_missing_labels=False` default, so enable it when using partially labelled data directly.

Converters attach per-graph `pbc`, `total_charge`, and `spin_multiplicity`. Extended XYZ reads net charge from `Atoms.info["total_charge"]` (or `"charge"`, then initial atomic charges), independently of target partial charges. Supply known spin multiplicities explicitly in `Atoms.info["spin_multiplicity"]`. QET consumes net charge even with `charge_weight=0`; ordinary TensorNet does not condition on charge. Spin metadata alone does not make a model spin-conditioned. Use compatible reference methods, energy offsets, and model chemistry when combining datasets.

Processed caches built from source structures are regenerated to include the metadata. Rebuild legacy cache-only datasets to obtain it; graphs without `pbc` retain the previous periodic stress behavior. The MatPES-specific optional charge/magmom extractors still drop samples missing a requested optional target, as before.

The geometry commands also accept multi-frame `.xyz` and `.extxyz` files. `mgl predict` reports one result per frame; `mgl relax -s _relaxed` writes all relaxed frames back to Extended XYZ; and `mgl md` starts one simulation per frame, using `_0`, `_1`, and so on in trajectory/log names. Nonperiodic molecular relaxation requires `--no-relax-cell`.

#### Train a TensorNet on MatPES

```python
from matgl.models import TensorNet
from matgl import MGLDatasetLoader, MGLPotentialTrainer

# 1. Download the r2SCAN MatPES dataset + per-element isolated-atom offsets
#    from materialyze/matpes on Hugging Face. One loader holds the shared HF
#    auth / cache config; both calls go through it.
loader = MGLDatasetLoader()
ds = loader.matpes_dataset(version="R2SCAN-2025.2")
refs = loader.matpes_element_refs(version="R2SCAN-2025.2", element_types=ds.element_types)

# 2. Build the model on the same element_types as the dataset.
model = TensorNet(element_types=ds.element_types, is_intensive=False, cutoff=5.0)

# 3. Configure once, fit when asked.
trainer = MGLPotentialTrainer(
    model,
    energy_weight=1.0,
    force_weight=1.0,
    stress_weight=0.1,
    lr=1e-3,
    batch_size=32,
    max_epochs=200,
    accelerator="gpu",          # "auto" / "cpu" / "gpu" / "cuda" / "mps" / "tpu"
    devices=1,
)
potential = trainer.fit(dataset=ds, atomrefs=refs, save_path="./MatPES-TensorNet")
# trainer.potential / .lit_module / .trainer / .loaders / .dataset / .atomrefs
# are populated for inspection.
```

`MGLDatasetLoader()` defaults to the `materialyze/matpes` HF dataset repo; override `repo_id` / `revision` / `token` / `cache_dir` in the constructor to point at a fork or a private mirror.

#### Logging and callbacks

`MGLPotentialTrainer` instantiates `pl.Trainer` inside `fit()` and forwards everything in `trainer_kwargs` verbatim, so any Lightning `logger` / `callbacks` setup works unchanged. The `PotentialLightningModule` logs `Total_Loss`, `Energy_MAE`, `Force_MAE`, `Stress_MAE` (plus `Magmom_MAE` / `Charge_MAE` when those heads are active) and the matching `*_RMSE` keys, each prefixed with `train_` / `val_` / `test_` — those are the names a checkpoint / early-stopping / logger sees. For per-epoch dumps of every prediction / label / error in stable sample order, matgl ships `matgl.utils.callbacks.PredictionLogger`.

#### Fine-tune a pre-trained potential

`matgl.load_model(...)` returns a `Potential` whose inner graph model is `potential.model`. Pass that inner model into `MGLPotentialTrainer` to keep the pretrained weights as the initialisation; pair it with a low learning rate, fewer epochs, and (often) zero or reduced stress weight if the fine-tuning dataset doesn't carry stresses.

```python
from matgl import load_model, MGLDatasetLoader, MGLPotentialTrainer

# 1. Load the foundation potential and extract the inner graph model.
pretrained = load_model("TensorNet-PES-MatPES-r2SCAN-2025.2")
model = pretrained.model            # the bare TensorNet — pretrained weights intact

# 2. Build / load the fine-tuning dataset. Use MGLDatasetLoader for MatPES, or
#    construct an MGLDataset yourself from your own structures + labels.
loader = MGLDatasetLoader()
ds = loader.matpes_dataset(version="R2SCAN-2025.2", element_types=model.element_types)

# 3. Reuse the MatPES atomic references so the loss starts in the right energy
#    range. Reorder them to the model's element_types.
refs = loader.matpes_element_refs(version="R2SCAN-2025.2", element_types=model.element_types)

# 4. Fine-tune with a low LR and short schedule. inference_mode is set to False
#    automatically by MGLPotentialTrainer (autograd-driven force / stress).
trainer = MGLPotentialTrainer(
    model,
    energy_weight=1.0,
    force_weight=10.0,          # bump force weight; energies are already in scale
    stress_weight=0.0,          # set to 0 if your fine-tune set has no stress
    lr=1e-4,                    # one to two orders of magnitude lower than from-scratch
    decay_steps=200,
    max_epochs=50,
    accelerator="gpu",
)
finetuned = trainer.fit(dataset=ds, atomrefs=refs, save_path="./TensorNet-finetuned")
```

The same pattern works for any pretrained `Potential` from the [`materialyze`](https://huggingface.co/materialyze) HF organisation — extract `pretrained.model`, hand it to `MGLPotentialTrainer`, and `fit`. For datasets without periodic stress labels (e.g. cluster / dimer extxyz), the default `stress_weight=None` disables stress training automatically; `stress_weight=0` disables it explicitly.

## Tutorials

We wrote [tutorials] on how to use MatGL. These were generated from [Jupyter notebooks]
[jupyternb], which can be directly run on [Google Colab].

## Resources

- [API docs][apidocs] for all classes and methods.
- [Developer Guide](developer.md) outlines the key design elements of `matgl`, especially for developers wishing to
  train and contribute matgl models.

## References

A manuscript for MatGL has been published in npj Computational Materials. please cite the following:
> **MatGL**
>
> Ko, T. W.; Deng, B.; Nassar, M.; Barroso-Luque, L.; Liu, R.; Qi, J.; Thakur, A. C.; Mishra, A. R.; Liu, E.; Ceder, G.; Miret, S.; Ong, S. P.
> *Materials Graph Library (MatGL), an Open-Source Graph Deep Learning Library for Materials Science and Chemistry.*
> npj Comput Mater 11, 253 (2025). DOI: [https://doi.org/10.1038/s41524-025-01742-y][matgl].

If you are using any of the pretrained models, please cite the relevant works below:

> **MEGNet**
>
> Chen, C.; Ye, W.; Zuo, Y.; Zheng, C.; Ong, S. P. *Graph Networks as a Universal Machine Learning Framework for
> Molecules and Crystals.* Chem. Mater. 2019, 31 (9), 3564–3572. DOI: [10.1021/acs.chemmater.9b01294][megnet].

> **Multi-fidelity MEGNet**
>
> Chen, C.; Zuo, Y.; Ye, W.; Li, X.; Ong, S. P. *Learning Properties of Ordered and Disordered Materials from
> Multi-Fidelity Data.* Nature Computational Science, 2021, 1, 46–53. DOI: [10.1038/s43588-020-00002-x][mfimegnet].

> **M3GNet**
>
> Chen, C., Ong, S.P. *A universal graph deep learning interatomic potential for the periodic table.* Nature
> Computational Science, 2023, 2, 718–728. DOI: [10.1038/s43588-022-00349-3][m3gnet].

>**CHGNet**
>
> Deng, B., Zhong, P., Jun, K. et al. *CHGNet: as a pretrained universal neural network potential for charge-informed atomistic modelling.*
> Nat Mach Intell 5, 1031–1041 (2023). DOI:[10.1038/s42256-023-00716-3][chgnet]

>**TensorNet**
>
> Simeon, G.  De Fabritiis, G. *Tensornet: Cartesian tensor representations for efficient learning of molecular potentials.*
> Adv. Neural Info. Process. Syst. 36, (2024). DOI: [10.48550/arXiv.2306.06482][tensornet]

>**SO3Net**
>
> Schütt, K. T., Hessmann, S. S. P., Gebauer, N. W. A., Lederer, J., Gastegger, M. *SchNetPack 2.0: A neural network toolbox for atomistic machine learning.*
> J. Chem. Phys. 158, 144801 (2023). DOI: [10.1063/5.0138367][so3net]

>**QET**
>
> Ko, T. W., Liu, R., Mishra, A. R., Yu, Z., Qi, J., Ong, S. P. *A Fast, Accurate, and Reactive Equivariant Foundation Potential.*
> arXiv preprint arXiv:2511.07249 (2025). DOI: [10.48550/arXiv.2511.07249][QET]

## FAQs

1. **The `M3GNet-MP-2021.2.8-PES` differs from the original TensorFlow (TF) implementation!**

   *Answer:* `M3GNet-MP-2021.2.8-PES` is a refitted model with some data improvements and minor architectural changes.
   Porting over the weights from the TF version to DGL/PyTorch is non-trivial. We have performed reasonable benchmarking
   to ensure that the new implementation reproduces the broad error characteristics of the original TF implementation
   (see [examples][jupyternb]). However, it is not expected to reproduce the TF version exactly. This refitted model
   serves as a baseline for future model improvements. We do not believe there is value in expending the resources
   to reproduce the TF version exactly.

2. **I am getting errors with `matgl.load_model()`!**

   *Answer:* The most likely reason is that you have a cached older version of the model. We often refactor models to
   ensure the best implementation. This can usually be solved by updating your `matgl` to the latest version
   and clearing your cache using the following command `mgl clear`. On the next run, the latest model will be
   downloaded. With effect from v0.5.2, we have implemented a model versioning scheme that will detect code vs model
   version conflicts and alert the user of such problems.

3. **What pre-trained models should I be using?**

   *Answer:* There is no one definitive answer. In general, the newer the architecture and dataset, the more likely
   the model performs better. However, it should also be noted that a model operating on a more diverse dataset may
   compromise on  performance on a specific system. The best way is to look at the READMEs included with each model
   and do some tests on the systems you are interested in.

4. **How do I contribute to matgl?**

   *Answer:* For code contributions, please fork and submit pull requests. You should read the
   [developer guide](developer.md) to understand the general design guidelines. We welcome pre-trained model
   contributions as well, which should also be submitted via PRs. Please follow the folder structure of the
   pretrained models. In particular, we expect all models to come with a `README.md` and notebook
   documenting its use and its key performance metrics. Also, we expect contributions to be on new properties
   or systems or to significantly outperform the existing models. We will develop an alternative means for model
   sharing in the future.

5. **None of your models do what I need. Where can I get help?**

   *Answer:* Please contact [Prof Ong][ongemail] with a brief description of your needs. For simple problems, we are
   glad to advise and point you in the right direction. For more complicated problems, we are always open to
   academic collaborations or projects. We also offer [consulting services][mqm] for companies with unique needs,
   including but not limited to custom data generation, model development and materials design.

## Acknowledgments

This work was primarily supported by the [Materials Project][mp], funded by the U.S. Department of Energy, Office of
Science, Office of Basic Energy Sciences, Materials Sciences and Engineering Division under contract no.
DE-AC02-05-CH11231: Materials Project program KC23MP. This work used the Expanse supercomputing cluster at the Extreme
Science and Engineering Discovery Environment (XSEDE), which is supported by National Science Foundation grant number
ACI-1548562.

We also acknowledge the NVIDIA Alchemi Team, specifically Roman Zubatyuk (@zubatyuk) and Alireza Moradzadeh (@moradza),
for their contributions to warp-acceleration for TensorNet, which yielded ~2-3x speed and memory usage improvements.

[m3gnetrepo]: https://github.com/materialyzeai/m3gnet "M3GNet repo"
[megnetrepo]: https://github.com/materialyzeai/megnet "MEGNet repo"
[materialyze]: http://materialyze.ai "Materialyze.AI website"
[changelog]: https://matgl.ai/changes "Changelog"
[graphnetwork]: https://arxiv.org/abs/1806.01261 "Deepmind's paper"
[megnet]: https://pubs.acs.org/doi/10.1021/acs.chemmater.9b01294 "MEGNet paper"
[mfimegnet]: https://nature.com/articles/s43588-020-00002-x "mfi MEGNet paper"
[m3gnet]: https://nature.com/articles/s43588-022-00349-3 "M3GNet paper"
[mp]: http://materialsproject.org "Materials Project"
[apidocs]: https://matgl.ai/matgl.html "MatGL API docs"
[doc]: https://matgl.ai "MatGL Documentation"
[google colab]: https://colab.research.google.com/ "Google Colab"
[jupyternb]: https://github.com/materialyzeai/matgl/tree/main/examples
[ongemail]: mailto:shyue@nus.edu.sg "Email"
[mqm]: https://materialsqm.com "MaterialsQM"
[tutorials]: https://matgl.ai/tutorials "Tutorials"
[matgl]: https://www.nature.com/articles/s41524-025-01742-y#citeas "MatGL"
[tensornet]: https://arxiv.org/abs/2306.06482 "TensorNet"
[qet]: https://arxiv.org/abs/2511.07249 "QET"
[so3net]: https://pubs.aip.org/aip/jcp/article-abstract/158/14/144801/2877924/SchNetPack-2-0-A-neural-network-toolbox-for "SO3Net"
[chgnet]: https://www.nature.com/articles/s42256-023-00716-3 "CHGNet"
[chgnetrepo]: https://github.com/CederGroupHub/chgnet "CHGNet repo"
[maml]: https://materialyzeai.github.io/maml/
[MatGL]: https://matgl.ai
[MatPES]: https://matpes.ai
[MatCalc]: https://matcalc.ai
[materialyzeai/matgl]: https://hub.docker.com/r/materialyzeai/matgl
[Hugging Face Hub]: https://huggingface.co
