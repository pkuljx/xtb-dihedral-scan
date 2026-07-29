# xtb-dihedral-scan — relaxed torsion PES scans on GFN2-xTB

Compute the rotational energy profile of any single bond. Give it an SDF/MOL
file and four atoms, and it runs a **relaxed** dihedral scan with
[xtb](https://xtb-docs.readthedocs.io/): at every scan point the torsion is held
while the rest of the molecule is geometry-optimised. Out comes the energy
profile, the optimised geometry at each point, and the raw xtb log.

Two front-ends, one shared engine (so they produce identical numbers):

| | | |
|---|---|---|
| **[Web app](#1--web-app)** | `dihedral_scan_webapp.py` | Upload, click atoms in 3D, run, explore the curve interactively. Start here. |
| **[CLI](#2--command-line)** | `dihedral_scan.py` | Scriptable and batchable; also importable as a library. |

---

## Installation

Needs `xtb` and RDKit. A conda env is the easiest route:

```bash
conda create -y -n xtb -c conda-forge python=3.11 xtb rdkit numpy matplotlib-base
conda activate xtb
```

`matplotlib-base` is only used for the CLI's PNG plot — the web app doesn't need
it. Everything else is Python standard library: **the web app has no web
framework dependency**, nothing to `pip install`.

Verify xtb is on `PATH`:

```bash
xtb --version
```

---

# 1 · Web app

```bash
conda activate xtb
python dihedral_scan_webapp.py --port 8080
```

It prints a localhost URL and a LAN URL. Open either one.

### ⏱ Before you start: expect up to ~10 minutes per molecule

A scan is not instant — **every scan point is a full geometry optimisation**, so
a 19-point scan means 19 optimisations. Budget **up to about 10 minutes for a
typical molecule** (small ones like biphenyl finish in seconds; large or
flexible ones take longer).

**Please leave the browser tab open until the scan finishes.** The calculation
itself runs server-side and will complete regardless, but the page holds the
scan's id in memory — if you close or reload the tab, the results become
unreachable and you will have to run the scan again. The status line shows live
progress and elapsed time, so you can always tell it is still working.

### Workflow in the page

1. **Upload** an SDF or MOL file. Missing hydrogens and 3D coordinates are
   generated automatically (RDKit `AddHs` + ETKDGv3 + MMFF/UFF).
2. **Click 4 atoms** in order (i–j–k–l) on the 3D structure. Every atom is
   labelled with its number; picks are coloured **red → amber → green → blue**
   in click order. The panel reports the molecule's current dihedral, and the
   start/end angles default to a full 360° turn from that value.
   *Clear selection* starts over.
3. **Set the scan parameters** — number of points and solvent, plus charge,
   unpaired electrons and force constant under *Advanced options* — then hit
   **Run scan**. Live status shows the queue position, then elapsed time.
4. **Read the energy profile** — ΔE (kcal/mol) vs. dihedral angle, with the
   global minimum marked by a star.
5. **Inspect any point.** Three interchangeable ways:
   - **click a point on the curve**;
   - **type an angle** into the query box and press Enter — it jumps to the
     nearest scan point and reports how far off it was (e.g. *"Requested 200°
     (≡ -160°) → nearest scan point is #9 at 179.9°, 20.1° away"*). Matching
     uses circular distance, so asking for 179° correctly finds a point at
     -178° as 3° away, not 357°;
   - **drag the slider** or use the **← →** buttons to step through.

   However you pick, the readout tiles show that point's **dihedral angle**, ΔE,
   absolute energy and index; a ring marks it on the curve; and the 3D viewer
   shows its optimised geometry. The view opens on the global minimum.
6. **Download** the CSV or the raw xtb log.

### Server options

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `0.0.0.0` | bind address (reachable on the LAN; use `127.0.0.1` to keep it local) |
| `--port`, `-p` | `8080` | port |
| `--threads`, `-j` | *(environment)* | `OMP_NUM_THREADS` per xtb run |
| `--xtb-bin` | `xtb` | path to the xtb executable |
| `--keep-work` | *(temp dir)* | keep each scan's xtb scratch files under this directory |

### Operational notes

- **Scans are serialised** through a single worker thread. xtb is already
  OpenMP-parallel, so running scans concurrently only makes them fight over
  cores. Extra submissions queue, and the UI reports the position.
- **State is in memory.** Uploads and results are lost when the server
  restarts. Download anything worth keeping, or pass `--keep-work`.
- **Browsers need internet access** — 3Dmol.js and Plotly load from jsDelivr.
  The API itself works offline.
- **No authentication or sandboxing.** The server runs xtb on whatever is
  uploaded, so keep it on a trusted network.

---

# 2 · Command line

```bash
conda activate xtb
python dihedral_scan.py mol.sdf --atoms 5 6 7 8 -o out/
```

`--atoms I J K L` are the four atoms defining the torsion, **in order**, and are
**1-based** by default (matching xtb's own numbering and most viewers). Pass
`--zero-based` to supply 0-based RDKit indices instead.

Indices refer to the structure **after hydrogens are added**. If your input has
no explicit H's, RDKit appends them at the end, so heavy-atom numbering is
unchanged.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--atoms I J K L`, `-a` | *required* | the torsion, in order (1-based) |
| `--zero-based` | off | treat `--atoms` as 0-based RDKit indices |
| `--start` | current dihedral | start angle (°) |
| `--end` | start + 360 | end angle (°) |
| `--steps`, `-n` | 19 | number of scan points (3–73) |
| `--solvent`, `-s` | `water` | ALPB implicit solvent, or `none` for vacuum |
| `--force-constant` | 1.0 | constraint force constant |
| `--charge`, `-c` | 0 | total charge |
| `--uhf`, `-u` | 0 | unpaired electrons |
| `--gfn` | 2 | GFN Hamiltonian (0, 1 or 2) |
| `--threads`, `-j` | *(environment)* | `OMP_NUM_THREADS` for xtb |
| `--outdir`, `-o` | `dihedral_scan_out` | output directory |
| `--no-plot` | off | skip the PNG profile |
| `--xtb-bin` | `xtb` | path to the xtb executable |
| `--list-solvents` | | print the supported ALPB solvents and exit |
| `--verbose`, `-v` | off | echo the xtb command |

Omitting `--start`/`--end` scans a full 360° turn starting from wherever the
molecule currently sits — the same default as the web UI.

### Example

```console
$ python dihedral_scan.py test_biphenyl.sdf --atoms 5 6 7 8 -n 13 --start 0 --end 180 -s none -j 8 -o out/
Reading test_biphenyl.sdf ...
  22 atoms (hydrogens included)
  torsion 5-6-7-8 currently at -53.9°
  scanning 0° -> 180° in 13 points, GFN2-xTB, solvent=vacuum

Scan complete — 13 points
 point   angle/deg               E/Eh    dE/kcal
     1       -0.07       -30.76250117      2.659
     2       15.53       -30.76427132      1.548
     3       30.29       -30.76621640      0.327
     4       44.95       -30.76673822      0.000  <- min
     ...
    13      178.64       -30.75276194      8.770

rotational barrier (max ΔE): 8.77 kcal/mol

wrote out/dihedral_scan.csv
wrote out/scan_trajectory.xyz
wrote out/xtb.log
wrote out/energy_profile.png
```

Biphenyl comes out with a ~45° twisted minimum and a ~9 kcal/mol planar barrier,
which is the correct answer.

### Outputs

| File | Contents |
|---|---|
| `dihedral_scan.csv` | `point, angle_deg, energy_hartree, relative_energy_kcal_mol` |
| `scan_trajectory.xyz` | multi-frame XYZ of the optimised geometries (open in PyMOL / VMD / ASE) |
| `xtb.log` | raw xtb output |
| `energy_profile.png` | ΔE vs. dihedral, global minimum starred |
| `xtb_work/` | scratch dir with `mol.xyz`, `scan.inp`, `xtbscan.log` |

### Use as a library

```python
from dihedral_scan import prepare_molecule, run_scan

mol = prepare_molecule("mol.sdf")
res = run_scan(mol, (5, 6, 7, 8), start=0, end=180, steps=19, solvent="water")
print(res.barrier_kcal, res.angles[res.min_index])
```

---

## How it works

1. **Prepare** — RDKit reads the SDF/MOL, adds hydrogens, and embeds 3D
   coordinates (ETKDGv3 + MMFF/UFF) if the input has none.
2. **Build the xtb input** — a `$constrain`/`$scan` block:

   ```
   $constrain
     force constant=1.0
     dihedral: i,j,k,l,<start>
   $scan
     1: start,end,steps
   $end
   ```

   The constraint carries the **start angle explicitly**, not xtb's `auto`.
   `auto` pins the constraint to the current geometry and the `$scan` range then
   never drives it — a molecule already sitting at the reference value (anti
   butane at exactly 180°) would return the same point over and over.

3. **Run** — `xtb mol.xyz --opt --input scan.inp --gfn 2 [--alpb <solvent>] [--chrg N] [--uhf N]`
4. **Parse** — `xtbscan.log` is a multi-frame XYZ whose comment lines carry
   `energy: <hartree>`. Both energies and geometries are read back.
5. **Measure** — the dihedral of each *optimised* frame is recomputed from its
   coordinates rather than assumed equal to the target, because a finite force
   constant lets it relax a degree or two off (e.g. 178.6° for a 180° request).
   Angles are wrapped to (-180, 180].
6. **Report** — ΔE = (E − E<sub>min</sub>) × 627.5094740631 kcal/mol.

## Notes and caveats

- **Cost scales with scan points.** Every point is a full geometry
  optimisation. Use `-j` / `--threads` to cap cores, and prefer scanning only
  the symmetry-unique range when the molecule allows it.
- **Relaxed scans are path-dependent.** Each point starts from the previous
  point's optimised geometry, so the rest of the molecule can carry strain along
  the sweep. On a full 360° turn, the second pass over a given angle may not
  land on the same energy as the first — visible as an asymmetric profile for a
  molecule you expect to be symmetric. This is a property of relaxed scanning,
  not a bug. Scan the symmetry-unique range (e.g. 0–180° for biphenyl), or use
  more points so each step perturbs less.
- **The first point can lag the requested start angle.** If the input geometry
  sits far from `--start`, xtb's first constrained optimisation may not pull it
  all the way there in one step — e.g. anti butane (180°) scanned from 0° reports
  point 1 at 180.00° rather than 0°. Later points track the scan grid normally,
  and the last point closes the circle. Because angles are *measured* from each
  optimised frame rather than assumed, such a point is labelled honestly instead
  of silently mislabelled; to avoid it entirely, start the scan at (or near) the
  molecule's current dihedral, which is what both front-ends default to.
- **The ±180° branch cut.** Angles wrap to (-180, 180], so a full-circle scan
  crosses that cut mid-way (…170, 180, −170…). Both plots insert a line break
  there rather than drawing one spurious line across the whole figure. Points
  are plotted in scan order, not sorted by angle, so a full-turn profile appears
  as two passes over the x-axis.
- **Solvent names** follow xtb's ALPB list; `--list-solvents` prints the
  verified set. Note it is `hexadecane`, not `hexandecane`.
- **GFN2-xTB is a semi-empirical method.** Barriers are usually good to a few
  kcal/mol, which is fine for ranking conformers and spotting preferred
  torsions, but re-optimise at DFT if you need quantitative barrier heights.

## HTTP API

The web app's endpoints are plain JSON, so you can drive it from a script:

| Method | Path | Body / returns |
|---|---|---|
| `GET` | `/` | the single-page UI |
| `GET` | `/api/solvents` | `{"solvents": [...]}` |
| `POST` | `/api/upload` | `{filename, content}` → `{job_id, natoms, molblock, symbols}` |
| `POST` | `/api/jobs/<job_id>/scan` | `{atoms, start, end, steps, solvent, force_constant, charge, uhf}` → `{scan_id, queue_position}` |
| `GET` | `/api/scans/<scan_id>` | `{status}` plus `queue_position` \| `result` \| `error` |
| `GET` | `/api/scans/<scan_id>/download/{csv,log}` | file download |

`atoms` in the scan request is **0-based** (that is what the 3D viewer reports);
the server converts to xtb's 1-based numbering. Note this differs from the CLI's
`--atoms`, which is 1-based.

## Files

| File | |
|---|---|
| `dihedral_scan_webapp.py` | web UI + JSON API (Python standard library only) |
| `dihedral_scan.py` | scan engine, CLI, importable library |
| `test_biphenyl.sdf` | test molecule; torsion `5 6 7 8` is the biaryl bond |
| `test_butane.sdf` | test molecule; torsion `1 2 3 4` is the C–C–C–C backbone |

## Credits

Built on [xtb](https://github.com/grimme-lab/xtb) (Grimme group),
[RDKit](https://www.rdkit.org/), [3Dmol.js](https://3dmol.csb.pitt.edu/) and
[Plotly](https://plotly.com/javascript/).
