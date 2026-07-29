#!/usr/bin/env python
"""Web front-end for the GFN2-xTB relaxed dihedral scan.

Run it and open the printed URL:

    conda activate xtb
    python dihedral_scan_webapp.py --port 8080

Then in the browser: upload an SDF/MOL, click 4 atoms to define the torsion,
set the scan parameters, and run. The energy profile is plotted interactively —
click any point on the curve (or type an angle into the query box) to see that
point's dihedral angle, relative energy and 3D geometry.

Implementation notes
--------------------
* Zero third-party web dependencies: this uses the standard library's
  ``ThreadingHTTPServer``. The browser reads the uploaded file itself with
  ``FileReader`` and POSTs it as JSON, so there is no multipart parsing.
* All the chemistry lives in ``dihedral_scan.py``; this file is only transport
  plus UI.
* Scans are serialised through a single worker thread. xtb is already
  OpenMP-parallel, so running several scans at once just causes CPU contention;
  extra submissions queue up and the UI reports the queue position.
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import re
import socket
import sys
import tempfile
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dihedral_scan import (  # noqa: E402
    ALPB_SOLVENTS,
    ScanResult,
    dihedral_deg,
    prepare_molecule,
    run_scan,
    validate_atoms,
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024


# --------------------------------------------------------------------------- #
# server-side state
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    """An uploaded, 3D-prepared molecule."""
    job_id: str
    name: str
    molecule: object  # dihedral_scan.Molecule


@dataclass
class Scan:
    scan_id: str
    job_id: str
    params: dict
    status: str = "queued"  # queued | running | done | failed
    result: dict | None = None
    error: str | None = None
    log: str = ""
    csv: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)


class Store:
    """In-memory job/scan registry plus the single-slot scan worker."""

    def __init__(self, *, threads: int | None, xtb_bin: str, keep_work: Path | None):
        self.jobs: dict[str, Job] = {}
        self.scans: dict[str, Scan] = {}
        self.order: list[str] = []  # scan ids awaiting or running, in submission order
        self.lock = threading.Lock()
        self.q: queue.Queue[str] = queue.Queue()
        self.threads = threads
        self.xtb_bin = xtb_bin
        self.keep_work = keep_work
        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    # -- jobs ----------------------------------------------------------------
    def add_job(self, name: str, molecule) -> Job:
        job = Job(job_id=uuid.uuid4().hex[:12], name=name, molecule=molecule)
        with self.lock:
            self.jobs[job.job_id] = job
        return job

    # -- scans ---------------------------------------------------------------
    def submit(self, job_id: str, params: dict) -> Scan:
        scan = Scan(scan_id=uuid.uuid4().hex[:12], job_id=job_id, params=params)
        with self.lock:
            self.scans[scan.scan_id] = scan
            self.order.append(scan.scan_id)
        self.q.put(scan.scan_id)
        return scan

    def queue_position(self, scan_id: str) -> int:
        """1 = next up / currently running."""
        with self.lock:
            try:
                return self.order.index(scan_id) + 1
            except ValueError:
                return 0

    def _finish(self, scan_id: str) -> None:
        with self.lock:
            if scan_id in self.order:
                self.order.remove(scan_id)

    def _run_worker(self) -> None:
        while True:
            scan_id = self.q.get()
            scan = self.scans.get(scan_id)
            if scan is None:
                self.q.task_done()
                continue
            try:
                scan.status = "running"
                self._execute(scan)
                scan.status = "done"
            except Exception as exc:
                scan.status = "failed"
                scan.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                self._finish(scan_id)
                self.q.task_done()

    def _execute(self, scan: Scan) -> None:
        job = self.jobs[scan.job_id]
        p = scan.params
        workdir = None
        if self.keep_work is not None:
            workdir = self.keep_work / scan.scan_id
        result: ScanResult = run_scan(
            job.molecule,
            tuple(p["atoms1"]),
            start=p["start"], end=p["end"], steps=p["steps"],
            solvent=p["solvent"], force_constant=p["force_constant"],
            charge=p["charge"], uhf=p["uhf"], gfn=p["gfn"],
            threads=self.threads, xtb_bin=self.xtb_bin, workdir=workdir,
        )
        scan.log = result.xtb_log
        scan.csv = _result_csv(result)
        scan.result = {
            "npoints": result.npoints,
            "angles": [round(a, 3) for a in result.angles],
            "energies_hartree": result.energies_hartree,
            "energies_rel_kcal": [round(e, 5) for e in result.energies_rel_kcal],
            "min_index": result.min_index,
            "barrier_kcal": round(result.barrier_kcal, 3),
            "frames": [_frame_xyz(result, i) for i in range(result.npoints)],
            "atoms1": list(p["atoms1"]),
            "solvent": p["solvent"] or "vacuum",
            "molecule": job.name,
        }


def _frame_xyz(result: ScanResult, i: int) -> str:
    out = io.StringIO()
    out.write(f"{len(result.symbols[i])}\n")
    out.write(f"point {i + 1}  dihedral {result.angles[i]:.2f} deg  "
              f"dE {result.energies_rel_kcal[i]:.3f} kcal/mol\n")
    for sym, (x, y, z) in zip(result.symbols[i], result.coords[i]):
        out.write(f"{sym:<3s} {x:>14.8f} {y:>14.8f} {z:>14.8f}\n")
    return out.getvalue()


def _result_csv(result: ScanResult) -> str:
    rows = ["point,angle_deg,energy_hartree,relative_energy_kcal_mol"]
    for i in range(result.npoints):
        rows.append(f"{i + 1},{result.angles[i]:.4f},"
                    f"{result.energies_hartree[i]:.10f},"
                    f"{result.energies_rel_kcal[i]:.6f}")
    return "\n".join(rows) + "\n"


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "DihedralScanWeb/1.0"
    store: Store  # injected below

    # -- plumbing ------------------------------------------------------------
    def log_message(self, fmt, *args):  # quieter default logging
        sys.stderr.write("[web] %s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def _fail(self, code: int, detail: str) -> None:
        self._json(code, {"detail": detail})

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            raise ValueError("empty request body")
        if n > MAX_UPLOAD_BYTES:
            raise ValueError(f"request too large ({n} bytes, limit {MAX_UPLOAD_BYTES})")
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # -- routes --------------------------------------------------------------
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, INDEX_HTML.encode(), "text/html; charset=utf-8")
        if path == "/api/solvents":
            return self._json(200, {"solvents": ALPB_SOLVENTS})

        m = re.fullmatch(r"/api/scans/([0-9a-f]{6,32})", path)
        if m:
            return self._scan_status(m.group(1))

        m = re.fullmatch(r"/api/scans/([0-9a-f]{6,32})/download/(log|csv)", path)
        if m:
            return self._download(m.group(1), m.group(2))

        self._fail(404, "not found")

    do_HEAD = do_GET

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/upload":
                return self._upload()
            m = re.fullmatch(r"/api/jobs/([0-9a-f]{6,32})/scan", path)
            if m:
                return self._submit_scan(m.group(1))
            self._fail(404, "not found")
        except ValueError as exc:
            self._fail(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._fail(500, f"{type(exc).__name__}: {exc}")

    # -- handlers ------------------------------------------------------------
    def _upload(self) -> None:
        data = self._read_json()
        name = str(data.get("filename") or "molecule.sdf")
        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("no file content received")

        suffix = ".sdf" if not name.lower().endswith(".mol") else ".mol"
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as fh:
            fh.write(content)
            tmp = Path(fh.name)
        try:
            mol = prepare_molecule(tmp, quiet=True)
        except Exception as exc:
            raise ValueError(f"could not prepare this molecule: {exc}") from exc
        finally:
            tmp.unlink(missing_ok=True)

        job = self.store.add_job(Path(name).name, mol)
        self._json(200, {
            "job_id": job.job_id,
            "natoms": mol.natoms,
            "molblock": mol.molblock,
            "symbols": mol.symbols,
        })

    def _submit_scan(self, job_id: str) -> None:
        job = self.store.jobs.get(job_id)
        if job is None:
            raise ValueError("unknown job id — please re-upload the molecule")
        data = self._read_json()

        atoms = data.get("atoms")
        if not isinstance(atoms, list) or len(atoms) != 4:
            raise ValueError("need exactly 4 atom indices")
        # The viewer sends 0-based RDKit indices; xtb wants 1-based.
        atoms1 = tuple(int(a) + 1 for a in atoms)
        validate_atoms(atoms1, job.molecule.natoms)

        try:
            steps = int(data.get("steps", 19))
            start = float(data.get("start", 0.0))
            end = float(data.get("end", 360.0))
            force_constant = float(data.get("force_constant", 1.0))
            charge = int(data.get("charge", 0))
            uhf = int(data.get("uhf", 0))
            gfn = int(data.get("gfn", 2))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bad numeric parameter: {exc}") from exc

        if not 3 <= steps <= 73:
            raise ValueError("scan points must be between 3 and 73")
        if start == end:
            raise ValueError("start and end angle must differ")
        if force_constant <= 0:
            raise ValueError("force constant must be positive")
        if uhf < 0:
            raise ValueError("unpaired electrons cannot be negative")
        if gfn not in (0, 1, 2):
            raise ValueError("gfn must be 0, 1 or 2")

        solvent = data.get("solvent") or None
        if solvent is not None and solvent not in ALPB_SOLVENTS:
            raise ValueError(f"unknown solvent {solvent!r}")

        scan = self.store.submit(job_id, {
            "atoms1": atoms1, "start": start, "end": end, "steps": steps,
            "solvent": solvent, "force_constant": force_constant,
            "charge": charge, "uhf": uhf, "gfn": gfn,
        })
        self._json(200, {"scan_id": scan.scan_id,
                         "queue_position": self.store.queue_position(scan.scan_id)})

    def _scan_status(self, scan_id: str) -> None:
        scan = self.store.scans.get(scan_id)
        if scan is None:
            return self._fail(404, "unknown scan id")
        payload = {"status": scan.status}
        if scan.status == "queued":
            payload["queue_position"] = self.store.queue_position(scan_id)
        elif scan.status == "done":
            payload["result"] = scan.result
        elif scan.status == "failed":
            payload["error"] = scan.error
        self._json(200, payload)

    def _download(self, scan_id: str, kind: str) -> None:
        scan = self.store.scans.get(scan_id)
        if scan is None or scan.status != "done":
            return self._fail(404, "no finished scan with that id")
        if kind == "log":
            body, ctype, fname = scan.log.encode(), "text/plain; charset=utf-8", "xtb.log"
        else:
            body, ctype, fname = scan.csv.encode(), "text/csv; charset=utf-8", "dihedral_scan.csv"
        self._send(200, body, ctype,
                   {"Content-Disposition": f'attachment; filename="{fname}"'})


# --------------------------------------------------------------------------- #
# front-end (single embedded page)
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>xtb Dihedral Scan</title>
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.1.0/build/3Dmol-min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.30.0/plotly.min.js"></script>
<style>
  :root {
    --bg: #f6f7f9; --panel: #fff; --ink: #12141c; --muted: #6b7280;
    --line: #e3e6ea; --accent: #4f46e5; --accent-soft: #eef0fe;
    --gold: #f59e0b; --danger: #b91c1c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  header {
    background: #fff; border-bottom: 1px solid var(--line); padding: 14px 22px;
    display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;
  }
  header h1 { margin: 0; font-size: 17px; }
  header .sub { color: var(--muted); font-size: 12.5px; }
  main {
    display: grid; grid-template-columns: minmax(340px, 1fr) minmax(420px, 1.35fr);
    gap: 18px; padding: 18px; align-items: start; max-width: 1500px; margin: 0 auto;
  }
  @media (max-width: 950px) { main { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
    padding: 16px 18px;
  }
  .step { display: flex; gap: 10px; align-items: flex-start; margin: 20px 0 10px; }
  .step:first-child { margin-top: 0; }
  .badge {
    flex: none; width: 22px; height: 22px; border-radius: 50%;
    background: var(--accent-soft); color: var(--accent);
    font-size: 12px; font-weight: 600; display: grid; place-items: center;
  }
  .step h2 { margin: 0; font-size: 14px; }
  .step p { margin: 2px 0 0; color: var(--muted); font-size: 12.5px; }
  label { display: block; font-size: 12.5px; color: var(--muted); margin-bottom: 8px; }
  input[type=number], input[type=text], select {
    width: 100%; margin-top: 4px; padding: 7px 9px; font: inherit;
    color: var(--ink); background: #fff;
    border: 1px solid var(--line); border-radius: 6px;
  }
  .grid { display: grid; gap: 10px; grid-template-columns: repeat(3, 1fr); }
  .btn {
    font: inherit; font-weight: 500; padding: 8px 14px; border-radius: 7px;
    border: 1px solid var(--line); background: #fff; color: var(--ink); cursor: pointer;
  }
  .btn:hover:not(:disabled) { background: #f3f4f6; }
  .btn:disabled { opacity: .5; cursor: not-allowed; }
  .btn-primary {
    background: var(--accent); border-color: var(--accent); color: #fff; width: 100%;
    padding: 10px; margin-top: 6px;
  }
  .btn-primary:hover:not(:disabled) { background: #4338ca; }
  .btn-sm { padding: 5px 10px; font-size: 12.5px; }
  .viewer {
    position: relative; width: 100%; height: 320px; background: #fbfbfd;
    border: 1px solid var(--line); border-radius: 8px; overflow: hidden;
  }
  .status { font-size: 12.5px; color: var(--muted); margin: 8px 0 0; white-space: pre-wrap; }
  .status.err { color: var(--danger); }
  .mono { font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; }
  .pill {
    display: inline-block; background: var(--accent-soft); color: var(--accent);
    border-radius: 5px; padding: 1px 7px; font-weight: 600;
  }
  #plot { width: 100%; height: 340px; }
  .readout {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
    gap: 10px; margin: 12px 0 0;
  }
  .readout div {
    background: #fafbfc; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px;
  }
  .readout .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .03em; }
  .readout .v { font-size: 16px; font-weight: 600; margin-top: 2px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .row > label { margin-bottom: 0; flex: 1 1 130px; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  details.adv summary { cursor: pointer; color: var(--muted); font-size: 12.5px; margin: 4px 0 8px; }
  .hint { color: var(--muted); font-size: 12px; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <h1>xtb Dihedral Scan</h1>
  <span class="sub">Relaxed potential energy surface scans on GFN2-xTB</span>
</header>

<main>
  <!-- ------------------------------- setup ------------------------------- -->
  <section class="panel">
    <div class="step">
      <span class="badge">1</span>
      <div><h2>Upload molecule</h2>
        <p>SDF or MOL. Missing hydrogens and 3D coordinates are generated automatically.</p></div>
    </div>
    <label class="btn btn-sm" style="display:inline-block;width:auto">
      <input type="file" id="file" accept=".sdf,.mol" hidden />
      <span id="file-label">Choose file…</span>
    </label>
    <p id="upload-status" class="status"></p>

    <div class="step">
      <span class="badge">2</span>
      <div><h2>Define dihedral</h2>
        <p>Click 4 atoms in order (i–j–k–l) on the structure.</p></div>
    </div>
    <div class="viewer" id="viewer"></div>
    <p id="sel-status" class="status">No molecule loaded yet</p>
    <button id="clear-sel" class="btn btn-sm" disabled>Clear selection</button>

    <div class="step">
      <span class="badge">3</span>
      <div><h2>Scan parameters</h2><p>Passed straight to xtb.</p></div>
    </div>
    <!-- novalidate on purpose: the advanced fields live inside a collapsed
         <details>, and a hidden invalid control makes the browser block submit
         with a message it cannot show. All parameters are validated server-side
         and any complaint comes back into #scan-status where it is readable. -->
    <form id="form" novalidate>
      <div class="grid">
        <label>Start angle (°)<input type="number" id="start" value="0" step="any" /></label>
        <label>End angle (°)<input type="number" id="end" value="360" step="any" /></label>
        <label>Scan points<input type="number" id="steps" value="19" min="3" max="73" step="1" /></label>
      </div>
      <label style="margin-top:10px">Solvent (ALPB implicit solvation)
        <select id="solvent"></select>
      </label>
      <details class="adv">
        <summary>Advanced options</summary>
        <div class="grid">
          <label>Force constant<input type="number" id="fc" value="1.0" step="any" min="0.01" /></label>
          <label>Charge<input type="number" id="charge" value="0" step="1" /></label>
          <label>Unpaired e−<input type="number" id="uhf" value="0" min="0" step="1" /></label>
        </div>
      </details>
      <button type="submit" id="run" class="btn btn-primary" disabled>Run scan</button>
    </form>
    <p id="scan-status" class="status"></p>
  </section>

  <!-- ------------------------------ results ------------------------------ -->
  <section class="panel">
    <div class="step">
      <span class="badge">4</span>
      <div><h2>Energy profile</h2>
        <p>Relative energy vs. dihedral angle. Click any point to inspect it.</p></div>
    </div>
    <div id="plot"></div>

    <div class="step">
      <span class="badge">5</span>
      <div><h2>Inspect a point</h2>
        <p>Type an angle to jump to the nearest scan point, or click the curve above.</p></div>
    </div>
    <div class="row">
      <label>Query angle (°)<input type="number" id="query-angle" step="1" placeholder="e.g. 90" disabled /></label>
      <button id="query-go" class="btn btn-sm" disabled>Go to nearest point</button>
    </div>
    <p id="query-note" class="hint"></p>

    <div class="readout">
      <div><div class="k">Point</div><div class="v mono" id="ro-point">–</div></div>
      <div><div class="k">Dihedral</div><div class="v mono" id="ro-angle">–</div></div>
      <div><div class="k">ΔE</div><div class="v mono" id="ro-de">–</div></div>
      <div><div class="k">E (Hartree)</div><div class="v mono" id="ro-abs" style="font-size:13px">–</div></div>
    </div>

    <div class="viewer" id="traj" style="margin-top:12px"></div>
    <div class="row" style="justify-content:center;margin-top:8px">
      <button id="prev" class="btn btn-sm" disabled>←</button>
      <span class="mono" id="frame-label">–</span>
      <button id="next" class="btn btn-sm" disabled>→</button>
    </div>
    <input type="range" id="slider" min="0" max="0" value="0" disabled />
    <p id="summary" class="status"></p>
    <div class="row" style="margin-top:8px">
      <button id="dl-csv" class="btn btn-sm" disabled>Download CSV</button>
      <button id="dl-log" class="btn btn-sm" disabled>Download xtb log</button>
    </div>
  </section>
</main>

<script>
const el = (id) => document.getElementById(id);
const S = {
  jobId: null, natoms: 0, sel: [], shapes: [],
  viewer: null, traj: null,
  scanId: null, result: null, frame: 0, indexMap: null, poll: null, t0: 0,
};

function status(id, msg, isErr) {
  const n = el(id);
  n.textContent = msg;
  n.classList.toggle("err", !!isErr);
}

// ---------------------------------------------------------------- solvents
const SOLVENT_LABELS = {
  water: "Water", dmso: "DMSO", dmf: "DMF", methanol: "Methanol",
  octanol: "Octanol", woctanol: "Wet octanol", acetone: "Acetone",
  acetonitrile: "Acetonitrile", ether: "Ether", thf: "THF",
  dioxane: "1,4-Dioxane", ethylacetate: "Ethyl acetate",
  chcl3: "Chloroform (CHCl3)", ch2cl2: "Dichloromethane (CH2Cl2)",
  cs2: "Carbon disulfide (CS2)", nitromethane: "Nitromethane",
  benzene: "Benzene", toluene: "Toluene", aniline: "Aniline", phenol: "Phenol",
  benzaldehyde: "Benzaldehyde", furane: "Furan", hexane: "n-Hexane",
  hexadecane: "n-Hexadecane",
};

async function loadSolvents() {
  const sel = el("solvent");
  sel.innerHTML = '<option value="">Vacuum (no solvent)</option>';
  try {
    const r = await fetch("/api/solvents");
    const d = await r.json();
    for (const s of d.solvents) {
      const o = document.createElement("option");
      o.value = s;
      o.textContent = SOLVENT_LABELS[s] || s;
      sel.appendChild(o);
    }
    sel.value = "water";
  } catch (e) { /* vacuum-only is a usable fallback */ }
}

// ------------------------------------------------------------------ viewer
function initViewers() {
  S.viewer = $3Dmol.createViewer(el("viewer"), { backgroundColor: "#fbfbfd" });
  S.traj = $3Dmol.createViewer(el("traj"), { backgroundColor: "#fbfbfd" });
}

function styleMol(v) {
  v.setStyle({}, { stick: { radius: 0.13 }, sphere: { scale: 0.26 } });
}

function loadForSelection(molblock) {
  const v = S.viewer;
  v.clear();
  v.addModel(molblock, "sdf");   // RDKit molblock; 3Dmol has no separate "mol" reader
  styleMol(v);
  // Label every atom with its 1-based number so the click order is checkable.
  v.getModel().selectedAtoms({}).forEach((a) => {
    v.addLabel(String(a.index + 1), {
      position: { x: a.x, y: a.y, z: a.z },
      fontSize: 9, fontColor: "#4b5563", backgroundColor: "white",
      backgroundOpacity: 0.55, borderThickness: 0, inFront: true,
    });
  });
  v.setClickable({}, true, (atom) => pickAtom(atom));
  v.zoomTo();
  v.render();
  updateSel();
}

function pickAtom(atom) {
  if (S.sel.length >= 4) return;
  if (S.sel.includes(atom.index)) return;   // no repeats — a dihedral needs 4 distinct atoms
  S.sel.push(atom.index);
  const colors = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6"];
  S.shapes.push(S.viewer.addSphere({
    center: { x: atom.x, y: atom.y, z: atom.z },
    radius: 0.42, color: colors[S.sel.length - 1], opacity: 0.75,
  }));
  S.viewer.render();
  updateSel();
}

function clearSel() {
  S.shapes.forEach((s) => S.viewer.removeShape(s));
  S.shapes = [];
  S.sel = [];
  S.viewer.render();
  updateSel();
}

function dihedral(p0, p1, p2, p3) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const b0 = sub(p0, p1), b1 = sub(p2, p1), b2 = sub(p3, p2);
  const n = Math.hypot(...b1), b1n = b1.map((c) => c / n);
  const v = b0.map((c, i) => c - dot(b0, b1n) * b1n[i]);
  const w = b2.map((c, i) => c - dot(b2, b1n) * b1n[i]);
  return Math.atan2(dot(cross(b1n, v), w), dot(v, w)) * 180 / Math.PI;
}

function currentDihedral() {
  const by = {};
  S.viewer.getModel().selectedAtoms({}).forEach((a) => { by[a.index] = a; });
  const p = S.sel.map((i) => [by[i].x, by[i].y, by[i].z]);
  return dihedral(p[0], p[1], p[2], p[3]);
}

function updateSel() {
  el("clear-sel").disabled = S.sel.length === 0;
  const shown = S.sel.map((i) => i + 1);
  if (S.sel.length === 0) {
    status("sel-status", S.jobId ? "Click 4 atoms on the structure above, in order"
                                : "No molecule loaded yet");
  } else if (S.sel.length < 4) {
    status("sel-status", `Selected atoms: ${shown.join(" – ")}  (${4 - S.sel.length} more needed)`);
  } else {
    const a = currentDihedral();
    // Same default as the reference tool: scan a full turn from where we are.
    el("start").value = Math.round(a);
    el("end").value = Math.round(a) + 360;
    status("sel-status", `Selected atoms: ${shown.join(" – ")}   current dihedral ≈ ${a.toFixed(1)}°`);
  }
  el("run").disabled = !(S.jobId && S.sel.length === 4);
}

// ------------------------------------------------------------------ upload
async function upload(file) {
  reset();
  el("file-label").textContent = file.name;
  status("upload-status", "Reading file and preparing 3D structure…");
  let text;
  try {
    text = await file.text();
  } catch (e) {
    return status("upload-status", "Error: could not read that file", true);
  }
  try {
    const r = await fetch("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content: text }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "upload failed");
    S.jobId = d.job_id;
    S.natoms = d.natoms;
    status("upload-status", `Loaded — ${d.natoms} atoms (hydrogens included)`);
    loadForSelection(d.molblock);
  } catch (e) {
    status("upload-status", "Error: " + e.message, true);
  }
}

// -------------------------------------------------------------------- scan
async function submit(ev) {
  ev.preventDefault();
  if (!S.jobId || S.sel.length !== 4) return;
  stopPoll();
  el("run").disabled = true;
  status("scan-status", "Submitting…");
  const nums = {
    start: parseFloat(el("start").value),
    end: parseFloat(el("end").value),
    steps: parseInt(el("steps").value, 10),
    force_constant: parseFloat(el("fc").value),
    charge: parseInt(el("charge").value, 10),
    uhf: parseInt(el("uhf").value, 10),
  };
  const blank = Object.keys(nums).filter((k) => !isFinite(nums[k]));
  if (blank.length) {
    status("scan-status", "Please fill in: " + blank.join(", "), true);
    el("run").disabled = false;
    return;
  }
  const body = Object.assign({ atoms: S.sel, solvent: el("solvent").value || null }, nums);
  try {
    const r = await fetch(`/api/jobs/${S.jobId}/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "submission failed");
    S.scanId = d.scan_id;
    S.t0 = Date.now();
    poll();
  } catch (e) {
    status("scan-status", "Error: " + e.message, true);
    el("run").disabled = false;
  }
}

function stopPoll() { if (S.poll) { clearTimeout(S.poll); S.poll = null; } }

async function poll() {
  try {
    const r = await fetch(`/api/scans/${S.scanId}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "status query failed");
    const secs = Math.round((Date.now() - S.t0) / 1000);
    if (d.status === "queued") {
      const ahead = Math.max(0, (d.queue_position || 1) - 1);
      status("scan-status", ahead > 0
        ? `Queued — ${ahead} job${ahead === 1 ? "" : "s"} ahead (one scan runs at a time)`
        : "Queued — starting shortly…");
      S.poll = setTimeout(poll, 1200);
    } else if (d.status === "running") {
      status("scan-status", `Running… ${secs}s elapsed`);
      S.poll = setTimeout(poll, 1200);
    } else if (d.status === "done") {
      status("scan-status", `Complete — ${d.result.npoints} points in ${secs}s`);
      el("run").disabled = false;
      render(d.result);
    } else {
      status("scan-status", "Scan failed:\n" + (d.error || "unknown error"), true);
      el("run").disabled = false;
    }
  } catch (e) {
    status("scan-status", "Error: " + e.message, true);
    el("run").disabled = false;
  }
}

// ----------------------------------------------------------------- results
// Angles wrap to (-180, 180], so a full-circle scan crosses that branch cut
// mid-way (…170, 180, -170…). Insert a gap there rather than drawing one
// spurious line straight across the plot; every point keeps its marker.
function series(angles, energies) {
  const x = [], y = [], map = [];
  for (let i = 0; i < angles.length; i++) {
    if (i > 0 && Math.abs(angles[i] - angles[i - 1]) > 180) {
      x.push(null); y.push(null); map.push(-1);
    }
    x.push(angles[i]); y.push(energies[i]); map.push(i);
  }
  return { x, y, map };
}

function render(result) {
  S.result = result;
  const { x, y, map } = series(result.angles, result.energies_rel_kcal);
  S.indexMap = map;
  const mi = result.min_index;

  const curve = {
    x, y, mode: "lines+markers", type: "scatter", name: "Scan points",
    line: { color: "#4f46e5", width: 2.4, shape: "spline", smoothing: 0.3 },
    marker: { size: 8, color: "#4f46e5", line: { color: "#fff", width: 1.4 } },
    connectgaps: false,
    hovertemplate: "dihedral %{x:.1f}°<br>ΔE %{y:.2f} kcal/mol<extra></extra>",
  };
  const minPt = {
    x: [result.angles[mi]], y: [result.energies_rel_kcal[mi]],
    mode: "markers", type: "scatter", name: "Global minimum",
    marker: { size: 14, color: "#f59e0b", symbol: "star",
              line: { color: "#92600a", width: 1 } },
    hovertemplate: "global minimum<br>dihedral %{x:.1f}°<extra></extra>",
  };
  // Vertical marker showing which point is currently being inspected.
  const cursor = {
    x: [result.angles[0]], y: [result.energies_rel_kcal[0]],
    mode: "markers", type: "scatter", name: "Selected",
    marker: { size: 15, color: "rgba(0,0,0,0)", symbol: "circle",
              line: { color: "#111827", width: 2.2 } },
    hoverinfo: "skip",
  };

  Plotly.newPlot("plot", [curve, minPt, cursor], {
    margin: { t: 14, l: 58, r: 16, b: 46 },
    plot_bgcolor: "#fff", paper_bgcolor: "#fff",
    font: { size: 12, color: "#12141c" },
    showlegend: false, hovermode: "closest",
    xaxis: { title: "Dihedral angle (°)", gridcolor: "#eef0f3", showline: true,
             linecolor: "#d7dbe0", ticks: "outside", zerolinecolor: "#d7dbe0" },
    yaxis: { title: "Relative energy (kcal/mol)", gridcolor: "#eef0f3", showline: true,
             linecolor: "#d7dbe0", ticks: "outside", zerolinecolor: "#d7dbe0" },
  }, { responsive: true, displaylogo: false });

  el("plot").on("plotly_click", (ev) => {
    const p = ev.points[0];
    if (p.curveNumber === 0) {
      const idx = S.indexMap[p.pointIndex];
      if (idx >= 0) showFrame(idx);
    } else if (p.curveNumber === 1) {
      showFrame(mi);
    }
  });

  const sl = el("slider");
  sl.min = 0; sl.max = result.npoints - 1; sl.value = 0; sl.disabled = false;
  ["prev", "next", "dl-csv", "dl-log", "query-angle", "query-go"]
    .forEach((id) => { el(id).disabled = false; });

  const span = Math.max(...result.energies_rel_kcal);
  status("summary",
    `${result.molecule} · torsion ${result.atoms1.join("-")} · GFN2-xTB · ${result.solvent}\n` +
    `minimum at ${result.angles[mi].toFixed(1)}°, highest point ${span.toFixed(2)} kcal/mol above it`);

  showFrame(mi);   // open on the global minimum — the most useful default
}

function setCursor(idx) {
  Plotly.restyle("plot", {
    x: [[S.result.angles[idx]]], y: [[S.result.energies_rel_kcal[idx]]],
  }, [2]);
}

function showFrame(idx) {
  const r = S.result;
  if (!r) return;
  idx = Math.max(0, Math.min(r.npoints - 1, idx));
  S.frame = idx;

  const v = S.traj;
  v.clear();
  v.addModel(r.frames[idx], "xyz");
  styleMol(v);
  v.zoomTo();
  v.render();

  el("slider").value = idx;
  el("ro-point").textContent = `${idx + 1} / ${r.npoints}`;
  el("ro-angle").textContent = `${r.angles[idx].toFixed(1)}°`;
  el("ro-de").textContent = `${r.energies_rel_kcal[idx].toFixed(2)} kcal/mol`;
  el("ro-abs").textContent = r.energies_hartree[idx].toFixed(8);
  el("frame-label").textContent =
    `point ${idx + 1}/${r.npoints}   ${r.angles[idx].toFixed(1)}°   ` +
    `ΔE ${r.energies_rel_kcal[idx].toFixed(2)} kcal/mol`;
  setCursor(idx);
}

// Nearest scan point to a requested angle, comparing the *circular* distance so
// that asking for 179° matches a point at -178° (1° away, not 357°).
function circDist(a, b) {
  // shortest angular separation, always in [0, 180]
  return Math.abs((((a - b + 180) % 360) + 360) % 360 - 180);
}

function nearestPoint(target) {
  const r = S.result;
  let best = 0, bestD = Infinity;
  for (let i = 0; i < r.npoints; i++) {
    const d = circDist(r.angles[i], target);
    if (d < bestD) { bestD = d; best = i; }
  }
  return { index: best, delta: bestD };
}

function queryAngle() {
  if (!S.result) return;
  const raw = parseFloat(el("query-angle").value);
  if (!isFinite(raw)) {
    el("query-note").textContent = "Enter an angle in degrees.";
    return;
  }
  const { index, delta } = nearestPoint(raw);
  showFrame(index);
  const wrapped = ((raw % 360) + 540) % 360 - 180;
  el("query-note").textContent =
    `Requested ${raw.toFixed(1)}° (≡ ${wrapped.toFixed(1)}°) → nearest scan point is #${index + 1} ` +
    `at ${S.result.angles[index].toFixed(1)}°, ${delta.toFixed(1)}° away, ` +
    `ΔE = ${S.result.energies_rel_kcal[index].toFixed(2)} kcal/mol. ` +
    `Scan points are discrete — increase "Scan points" for finer resolution.`;
}

// ------------------------------------------------------------------- reset
function reset() {
  stopPoll();
  S.jobId = null; S.scanId = null; S.result = null; S.frame = 0; S.indexMap = null;
  clearSelSafe();
  if (S.traj) { S.traj.clear(); S.traj.render(); }
  if (window.Plotly) Plotly.purge("plot");
  ["prev", "next", "dl-csv", "dl-log", "query-angle", "query-go", "run", "clear-sel"]
    .forEach((id) => { el(id).disabled = true; });
  const sl = el("slider");
  sl.value = 0; sl.max = 0; sl.disabled = true;
  el("frame-label").textContent = "–";
  ["ro-point", "ro-angle", "ro-de", "ro-abs"].forEach((id) => { el(id).textContent = "–"; });
  el("query-note").textContent = "";
  el("query-angle").value = "";
  status("scan-status", "");
  status("summary", "");
}

function clearSelSafe() {
  if (!S.viewer) { S.sel = []; S.shapes = []; return; }
  clearSel();
}

// ------------------------------------------------------------------- wiring
window.addEventListener("DOMContentLoaded", () => {
  initViewers();
  loadSolvents();
  reset();
  status("sel-status", "No molecule loaded yet");

  el("file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) upload(f);
  });
  el("clear-sel").addEventListener("click", clearSel);
  el("form").addEventListener("submit", submit);
  el("prev").addEventListener("click", () => showFrame(S.frame - 1));
  el("next").addEventListener("click", () => showFrame(S.frame + 1));
  el("slider").addEventListener("input", (e) => showFrame(parseInt(e.target.value, 10)));
  el("query-go").addEventListener("click", queryAngle);
  el("query-angle").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); queryAngle(); }
  });
  el("dl-csv").addEventListener("click", () => {
    if (S.scanId) window.location = `/api/scans/${S.scanId}/download/csv`;
  });
  el("dl-log").addEventListener("click", () => {
    if (S.scanId) window.open(`/api/scans/${S.scanId}/download/log`, "_blank");
  });
});
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def _lan_ip() -> str | None:
    """Best-effort local IP, so the printed URL is shareable on the LAN."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.2)
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="dihedral_scan_webapp.py",
        description="Web UI for GFN2-xTB relaxed dihedral scans. Upload an "
                    "SDF/MOL, click 4 atoms, run the scan, explore the energy curve.",
    )
    p.add_argument("--host", default="0.0.0.0",
                   help="bind address (default: 0.0.0.0, i.e. reachable on the LAN)")
    p.add_argument("--port", "-p", type=int, default=8080, help="port (default: 8080)")
    p.add_argument("--threads", "-j", type=int, default=None,
                   help="OMP threads per xtb run (default: leave to the environment)")
    p.add_argument("--xtb-bin", default="xtb", help="path to the xtb executable")
    p.add_argument("--keep-work", type=Path, default=None,
                   help="keep each scan's xtb scratch files under this directory "
                        "(default: use a temporary dir and delete it)")
    args = p.parse_args(argv)

    import shutil
    if shutil.which(args.xtb_bin) is None:
        print(f"error: '{args.xtb_bin}' not found on PATH. Activate the environment first:\n"
              f"    conda activate xtb", file=sys.stderr)
        return 1

    if args.keep_work is not None:
        args.keep_work.mkdir(parents=True, exist_ok=True)

    Handler.store = Store(threads=args.threads, xtb_bin=args.xtb_bin,
                          keep_work=args.keep_work)

    try:
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port} — {exc}", file=sys.stderr)
        return 1
    httpd.daemon_threads = True

    print("xtb Dihedral Scan — web UI")
    print(f"  local:   http://127.0.0.1:{args.port}/")
    ip = _lan_ip()
    if args.host == "0.0.0.0" and ip:
        print(f"  network: http://{ip}:{args.port}/")
    print("  Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
