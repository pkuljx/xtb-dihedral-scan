#!/usr/bin/env python
"""Relaxed dihedral (torsion) PES scan on GFN2-xTB.

A command-line reimplementation of the xtb Dihedral Scan web tool: take an
SDF/MOL file, add missing hydrogens and 3D coordinates, run a relaxed scan of
one torsion with xtb, and write out the energy profile, the trajectory and the
raw xtb log.

Pipeline
--------
1. RDKit reads the SDF/MOL, adds hydrogens, embeds/optimises 3D coordinates if
   the input has none.
2. The geometry is written as XYZ and an xtb constraint/scan input is built::

       $constrain
         force constant=1.0
         dihedral: i,j,k,l,<start>
       $scan
         1: start,end,steps
       $end

3. ``xtb mol.xyz --opt --input scan.inp --gfn 2 [--alpb water] ...`` runs the
   relaxed scan; every scan point is geometry-optimised with the torsion held.
4. ``xtbscan.log`` (multi-frame XYZ) is parsed for energies and geometries; the
   actual dihedral of each optimised frame is measured back from its
   coordinates and wrapped to (-180, 180].
5. Energies are reported relative to the global minimum in kcal/mol.

Usage
-----
    conda activate xtb
    python dihedral_scan.py mol.sdf --atoms 1 2 3 4 -o results/

See ``--help`` for all options and README.md for details.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HARTREE_TO_KCAL = 627.5094740631

# Solvents accepted by xtb's ALPB implicit solvation model (same list as the
# web UI's dropdown).
ALPB_SOLVENTS = [
    "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene", "ch2cl2",
    "chcl3", "cs2", "dioxane", "dmf", "dmso", "ether", "ethylacetate",
    "furane", "hexadecane", "hexane", "methanol", "nitromethane", "octanol",
    "phenol", "thf", "toluene", "water", "woctanol",
]


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def validate_atoms(atoms1: tuple[int, ...], natoms: int) -> None:
    """Check the four 1-based dihedral atom indices before anything expensive."""
    if len(atoms1) != 4:
        raise ValueError(f"a dihedral needs exactly 4 atoms, got {len(atoms1)}")
    for idx in atoms1:
        if not 1 <= idx <= natoms:
            raise ValueError(f"atom index {idx} out of range 1..{natoms}")
    if len(set(atoms1)) != 4:
        raise ValueError(f"the four dihedral atoms must be distinct, got {atoms1}")


def dihedral_deg(p0, p1, p2, p3) -> float:
    """Signed i-j-k-l torsion in degrees, wrapped to (-180, 180]."""
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p0, p1, p2, p3))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2

    b1n = b1 / np.linalg.norm(b1)
    # components of b0 and b2 perpendicular to the central b1 axis
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    angle = math.degrees(math.atan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))
    return 180.0 if angle == -180.0 else angle


# --------------------------------------------------------------------------- #
# structure preparation (RDKit)
# --------------------------------------------------------------------------- #
@dataclass
class Molecule:
    symbols: list[str]
    coords: np.ndarray  # (natoms, 3)
    molblock: str

    @property
    def natoms(self) -> int:
        return len(self.symbols)

    def write_xyz(self, path: Path, comment: str = "") -> None:
        lines = [str(self.natoms), comment]
        for sym, (x, y, z) in zip(self.symbols, self.coords):
            lines.append(f"{sym:<3s} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
        path.write_text("\n".join(lines) + "\n")


def prepare_molecule(path: Path, *, seed: int = 0xF00D, quiet: bool = False) -> Molecule:
    """Read an SDF/MOL file, add hydrogens, and make sure it has 3D coordinates."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    if quiet:
        RDLogger.DisableLog("rdApp.*")

    suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:  # plain .mol files also parse through MolFromMolFile
        mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    if mol is None:
        raise ValueError(f"RDKit could not parse a molecule from {path}")

    has_3d = mol.GetNumConformers() > 0 and mol.GetConformer().Is3D()
    mol = Chem.AddHs(mol, addCoords=has_3d)

    if not has_3d or mol.GetNumConformers() == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            # retry without the ETKDG torsion knowledge as a last resort
            if AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=seed) != 0:
                raise ValueError("3D embedding failed for this molecule")
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=1000)

    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(mol.GetNumAtoms())]
    )
    return Molecule(symbols=symbols, coords=coords, molblock=Chem.MolToMolBlock(mol))


# --------------------------------------------------------------------------- #
# xtb driver
# --------------------------------------------------------------------------- #
def build_scan_input(atoms1: tuple[int, int, int, int], start: float, end: float,
                     steps: int, force_constant: float) -> str:
    """xtb $constrain/$scan input for a relaxed dihedral scan (1-based atoms).

    The constraint is given the scan's *start* angle explicitly rather than
    ``auto``.  With ``auto`` xtb pins the constraint to the current geometry and
    the ``$scan`` range never drives it: a molecule already sitting at the
    reference value (e.g. anti butane at exactly 180 deg) then yields the same
    point ``steps`` times over.  Naming the start angle makes the scan sweep the
    range that was actually asked for, whatever the input geometry.
    """
    i, j, k, l = atoms1
    return (
        "$constrain\n"
        f"  force constant={force_constant}\n"
        f"  dihedral: {i},{j},{k},{l},{start}\n"
        "$scan\n"
        f"  1: {start},{end},{steps}\n"
        "$end\n"
    )


def parse_xtbscan_log(path: Path, natoms: int) -> tuple[list[float], list[list[str]], list[np.ndarray]]:
    """Parse xtb's multi-frame ``xtbscan.log`` XYZ trajectory.

    Returns (energies_hartree, per-frame symbols, per-frame coordinates).
    """
    energy_re = re.compile(r"energy:\s*(-?\d+\.\d+)")
    lines = path.read_text().splitlines()

    energies: list[float] = []
    all_symbols: list[list[str]] = []
    all_coords: list[np.ndarray] = []

    pos = 0
    while pos < len(lines):
        if not lines[pos].strip():
            pos += 1
            continue
        try:
            n = int(lines[pos].strip())
        except ValueError:
            pos += 1
            continue

        comment = lines[pos + 1] if pos + 1 < len(lines) else ""
        m = energy_re.search(comment)
        if m is None:
            raise ValueError(f"no energy found in xtbscan.log frame comment: {comment!r}")

        syms, xyz = [], []
        for row in lines[pos + 2: pos + 2 + n]:
            parts = row.split()
            syms.append(parts[0])
            xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])

        if n != natoms:
            raise ValueError(f"frame has {n} atoms, expected {natoms}")

        energies.append(float(m.group(1)))
        all_symbols.append(syms)
        all_coords.append(np.array(xyz))
        pos += 2 + n

    if not energies:
        raise ValueError("xtbscan.log contained no frames")
    return energies, all_symbols, all_coords


@dataclass
class ScanResult:
    npoints: int
    angles: list[float]
    energies_hartree: list[float]
    energies_rel_kcal: list[float]
    symbols: list[list[str]] = field(default_factory=list)
    coords: list[np.ndarray] = field(default_factory=list)
    xtb_log: str = ""

    @property
    def min_index(self) -> int:
        return int(np.argmin(self.energies_rel_kcal))

    @property
    def barrier_kcal(self) -> float:
        return max(self.energies_rel_kcal)


def run_scan(mol: Molecule, atoms1: tuple[int, int, int, int], *, start: float, end: float,
             steps: int, solvent: str | None = None, force_constant: float = 1.0,
             charge: int = 0, uhf: int = 0, gfn: int = 2, threads: int | None = None,
             xtb_bin: str = "xtb", workdir: Path | None = None,
             verbose: bool = False) -> ScanResult:
    """Run the relaxed dihedral scan and parse everything back out."""
    if shutil.which(xtb_bin) is None:
        raise RuntimeError(
            f"'{xtb_bin}' not found on PATH. Activate the xtb environment first:\n"
            f"    conda activate xtb"
        )

    validate_atoms(atoms1, mol.natoms)

    tmp_holder = None
    if workdir is None:
        tmp_holder = tempfile.TemporaryDirectory(prefix="dihedral_scan_")
        workdir = Path(tmp_holder.name)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        xyz_path = workdir / "mol.xyz"
        inp_path = workdir / "scan.inp"
        mol.write_xyz(xyz_path, comment="input geometry")
        inp_path.write_text(build_scan_input(atoms1, start, end, steps, force_constant))

        cmd = [xtb_bin, xyz_path.name, "--opt", "--input", inp_path.name, "--gfn", str(gfn)]
        if solvent:
            cmd += ["--alpb", solvent]
        if charge:
            cmd += ["--chrg", str(charge)]
        if uhf:
            cmd += ["--uhf", str(uhf)]

        env = os.environ.copy()
        if threads:
            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)
        env.setdefault("OMP_STACKSIZE", "1G")

        if verbose:
            print("[xtb] " + " ".join(cmd), file=sys.stderr)

        proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
        log = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
        (workdir / "xtb.out").write_text(log)

        scan_log = workdir / "xtbscan.log"
        if not scan_log.exists():
            raise RuntimeError(
                f"xtb produced no xtbscan.log (exit code {proc.returncode}). "
                f"Last lines of output:\n" + "\n".join(log.splitlines()[-25:])
            )

        energies, syms, coords = parse_xtbscan_log(scan_log, mol.natoms)
        angles = [dihedral_deg(*(c[i - 1] for i in atoms1)) for c in coords]
        emin = min(energies)
        rel = [(e - emin) * HARTREE_TO_KCAL for e in energies]

        return ScanResult(
            npoints=len(energies), angles=angles, energies_hartree=energies,
            energies_rel_kcal=rel, symbols=syms, coords=coords, xtb_log=log,
        )
    finally:
        if tmp_holder is not None:
            tmp_holder.cleanup()


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
def write_csv(result: ScanResult, path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["point", "angle_deg", "energy_hartree", "relative_energy_kcal_mol"])
        for i in range(result.npoints):
            w.writerow([i + 1, f"{result.angles[i]:.4f}",
                        f"{result.energies_hartree[i]:.10f}",
                        f"{result.energies_rel_kcal[i]:.6f}"])


def write_trajectory(result: ScanResult, path: Path) -> None:
    """Multi-frame XYZ of the optimised scan geometries."""
    out = []
    for i in range(result.npoints):
        out.append(str(len(result.symbols[i])))
        out.append(f"point {i + 1}  dihedral {result.angles[i]:.2f} deg  "
                   f"E {result.energies_hartree[i]:.10f} Eh  "
                   f"dE {result.energies_rel_kcal[i]:.3f} kcal/mol")
        for sym, (x, y, z) in zip(result.symbols[i], result.coords[i]):
            out.append(f"{sym:<3s} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    path.write_text("\n".join(out) + "\n")


def _plot_series(angles: list[float], energies: list[float], wrap_threshold: float = 180.0):
    """Insert NaN breaks where a full-circle scan crosses the ±180 branch cut.

    Without this, the wrap from e.g. 170 -> -170 draws one spurious line across
    the entire plot. Same trick the web UI uses.
    """
    xs: list[float] = []
    ys: list[float] = []
    for i, (a, e) in enumerate(zip(angles, energies)):
        if i > 0 and abs(a - angles[i - 1]) > wrap_threshold:
            xs.append(math.nan)
            ys.append(math.nan)
        xs.append(a)
        ys.append(e)
    return xs, ys


def write_plot(result: ScanResult, path: Path, title: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, ys = _plot_series(result.angles, result.energies_rel_kcal)
    mi = result.min_index

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.plot(xs, ys, "-o", color="#4f46e5", linewidth=2.0, markersize=5.5,
            markeredgecolor="white", markeredgewidth=1.0, label="Scan points")
    ax.plot([result.angles[mi]], [result.energies_rel_kcal[mi]], marker="*",
            markersize=16, color="#f59e0b", markeredgecolor="#92600a",
            markeredgewidth=0.8, linestyle="none", label="Global minimum")

    ax.set_xlabel("Dihedral angle (°)")
    ax.set_ylabel("Relative energy (kcal/mol)")
    if title:
        ax.set_title(title, fontsize=11)
    ax.grid(True, color="#eef0f3", linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dihedral_scan.py",
        description="Relaxed dihedral PES scan on GFN2-xTB (CLI version of the "
                    "xtb Dihedral Scan web tool).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example:\n"
               "  python dihedral_scan.py mol.sdf --atoms 1 2 3 4 -o out/ --solvent water\n",
    )
    p.add_argument("input", type=Path, nargs="?", help="input .sdf or .mol file")
    p.add_argument("--atoms", "-a", type=int, nargs=4, metavar=("I", "J", "K", "L"),
                   help="the four atoms defining the torsion, in order. "
                        "1-based by default (matches xtb / most viewers)")
    p.add_argument("--zero-based", action="store_true",
                   help="interpret --atoms as 0-based RDKit indices instead")
    p.add_argument("--start", type=float, default=None,
                   help="start angle in degrees (default: the molecule's current dihedral)")
    p.add_argument("--end", type=float, default=None,
                   help="end angle in degrees (default: start + 360)")
    p.add_argument("--steps", "-n", type=int, default=19,
                   help="number of scan points (default: 19)")
    p.add_argument("--solvent", "-s", default="water",
                   help="ALPB implicit solvent, or 'none'/'vacuum' for gas phase "
                        "(default: water). --list-solvents shows the choices")
    p.add_argument("--force-constant", type=float, default=1.0,
                   help="constraint force constant (default: 1.0)")
    p.add_argument("--charge", "-c", type=int, default=0, help="total charge (default: 0)")
    p.add_argument("--uhf", "-u", type=int, default=0,
                   help="number of unpaired electrons (default: 0)")
    p.add_argument("--gfn", type=int, default=2, choices=[0, 1, 2],
                   help="GFN Hamiltonian (default: 2)")
    p.add_argument("--threads", "-j", type=int, default=None,
                   help="OMP threads for xtb (default: leave to the environment)")
    p.add_argument("--outdir", "-o", type=Path, default=Path("dihedral_scan_out"),
                   help="output directory (default: ./dihedral_scan_out)")
    p.add_argument("--no-plot", action="store_true", help="skip the PNG energy profile")
    p.add_argument("--xtb-bin", default="xtb", help="path to the xtb executable")
    p.add_argument("-v", "--verbose", action="store_true", help="echo the xtb command")
    p.add_argument("--list-solvents", action="store_true",
                   help="print the supported ALPB solvents and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_solvents:
        print("ALPB solvents: " + ", ".join(ALPB_SOLVENTS))
        print("Use --solvent none for a vacuum calculation.")
        return 0

    # 'input' and '--atoms' are only optional so that --list-solvents can stand
    # alone; for an actual scan they are both required.
    if args.input is None or args.atoms is None:
        parser.error("the following arguments are required: input, --atoms/-a")

    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2

    solvent = None if args.solvent.lower() in ("", "none", "vacuum", "gas") else args.solvent
    if solvent and solvent not in ALPB_SOLVENTS:
        print(f"error: unknown solvent {solvent!r}; see --list-solvents", file=sys.stderr)
        return 2

    print(f"Reading {args.input} ...")
    try:
        mol = prepare_molecule(args.input, quiet=not args.verbose)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"  {mol.natoms} atoms (hydrogens included)")

    atoms1 = tuple(i + 1 for i in args.atoms) if args.zero_based else tuple(args.atoms)
    try:
        validate_atoms(atoms1, mol.natoms)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    current = dihedral_deg(*(mol.coords[i - 1] for i in atoms1))

    # Same defaults as the web UI: scan a full turn starting from where the
    # molecule currently sits.
    start = round(current) if args.start is None else args.start
    end = start + 360.0 if args.end is None else args.end

    print(f"  torsion {'-'.join(map(str, atoms1))} currently at {current:.1f}°")
    print(f"  scanning {start:g}° -> {end:g}° in {args.steps} points, "
          f"GFN{args.gfn}-xTB, solvent={solvent or 'vacuum'}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    workdir = args.outdir / "xtb_work"

    try:
        result = run_scan(
            mol, atoms1, start=start, end=end, steps=args.steps, solvent=solvent,
            force_constant=args.force_constant, charge=args.charge, uhf=args.uhf,
            gfn=args.gfn, threads=args.threads, xtb_bin=args.xtb_bin,
            workdir=workdir, verbose=args.verbose,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    csv_path = args.outdir / "dihedral_scan.csv"
    traj_path = args.outdir / "scan_trajectory.xyz"
    log_path = args.outdir / "xtb.log"
    write_csv(result, csv_path)
    write_trajectory(result, traj_path)
    log_path.write_text(result.xtb_log)

    print(f"\nScan complete — {result.npoints} points")
    print(f"{'point':>6} {'angle/deg':>11} {'E/Eh':>18} {'dE/kcal':>10}")
    for i in range(result.npoints):
        mark = "  <- min" if i == result.min_index else ""
        print(f"{i + 1:>6} {result.angles[i]:>11.2f} {result.energies_hartree[i]:>18.8f} "
              f"{result.energies_rel_kcal[i]:>10.3f}{mark}")
    print(f"\nrotational barrier (max ΔE): {result.barrier_kcal:.2f} kcal/mol")

    print(f"\nwrote {csv_path}")
    print(f"wrote {traj_path}")
    print(f"wrote {log_path}")
    if not args.no_plot:
        png_path = args.outdir / "energy_profile.png"
        try:
            write_plot(result, png_path,
                       title=f"{args.input.name}  torsion {'-'.join(map(str, atoms1))}")
            print(f"wrote {png_path}")
        except ImportError:
            print("note: matplotlib not installed, skipping the PNG plot", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
