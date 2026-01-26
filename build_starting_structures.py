#!/usr/bin/env python3
"""Build starting structures for Aβ42-Tau complexes.

This script generates two tracks of starting structures for MD simulations:
- Track A: Disordered/flexible encounter complexes
- Track B: Cross-β templated structures

Scientific context:
Aβ42 and Tau are intrinsically disordered proteins (IDPs) that form a soluble
complex promoting aggregation in Alzheimer's disease. Diverse starting
structures are required to sample the conformational ensemble in GaMD
simulations and identify druggable pockets.
"""

from __future__ import annotations

import copy
import csv
import math
import os
import random
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
from Bio.PDB import Atom, Chain, Model, PDBIO, Residue, Structure
from Bio.PDB.Polypeptide import is_aa

try:
    import PeptideBuilder
    from PeptideBuilder import Geometry
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "PeptideBuilder is required. Install with: pip install PeptideBuilder"
    ) from exc


BETA_PHI = -139.0
BETA_PSI = 135.0
CA_CA_DISTANCE = 3.5


@dataclass
class ValidationResult:
    filename: str
    ok: bool
    issues: List[str]


def _rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Return combined rotation matrix for XYZ rotations in degrees."""
    rx_rad, ry_rad, rz_rad = np.deg2rad([rx, ry, rz])
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    return rot_z @ rot_y @ rot_x


def _iter_atoms(chain: Chain.Chain) -> Iterable[Atom.Atom]:
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        for atom in residue:
            yield atom


def _center_chain(chain: Chain.Chain) -> np.ndarray:
    coords = np.array([atom.coord for atom in _iter_atoms(chain)])
    center = coords.mean(axis=0)
    for atom in _iter_atoms(chain):
        atom.coord = atom.coord - center
    return center


def _chain_center(chain: Chain.Chain) -> np.ndarray:
    coords = np.array([atom.coord for atom in _iter_atoms(chain)])
    return coords.mean(axis=0)


def _apply_rotation(chain: Chain.Chain, rotation: np.ndarray) -> None:
    for atom in _iter_atoms(chain):
        atom.coord = rotation @ atom.coord


def _apply_translation(chain: Chain.Chain, vector: np.ndarray) -> None:
    for atom in _iter_atoms(chain):
        atom.coord = atom.coord + vector


def _build_geometry() -> Geometry.geometry:
    geom = Geometry.geometry("A")
    geom.phi = BETA_PHI
    geom.psi = BETA_PSI
    geom.omega = 180.0
    return geom


def build_extended_strand(sequence: str) -> Structure.Structure:
    """Build a peptide in extended β-strand geometry."""
    geom = _build_geometry()
    structure = PeptideBuilder.initialize_res(sequence[0], geom)
    for residue in sequence[1:]:
        PeptideBuilder.add_residue(structure, residue, geom)
    return structure


def build_beta_strand(sequence: str) -> Structure.Structure:
    """Alias for extended strand builder for explicit β-sheet geometry."""
    return build_extended_strand(sequence)


def _structure_to_chain(structure: Structure.Structure, chain_id: str) -> Chain.Chain:
    model = next(structure.get_models())
    chain = next(model.get_chains())
    chain.id = chain_id
    return chain


def _combine_chains(chain_a: Chain.Chain, chain_b: Chain.Chain) -> Structure.Structure:
    structure = Structure.Structure("complex")
    model = Model.Model(0)
    model.add(chain_a)
    model.add(chain_b)
    structure.add(model)
    return structure


def place_two_chains(
    struct1: Structure.Structure,
    struct2: Structure.Structure,
    distance: float,
    rotation_angles: Tuple[float, float, float],
) -> Structure.Structure:
    chain_a = copy.deepcopy(_structure_to_chain(struct1, "A"))
    chain_b = copy.deepcopy(_structure_to_chain(struct2, "B"))

    _center_chain(chain_a)
    _center_chain(chain_b)

    rotation = _rotation_matrix_xyz(*rotation_angles)
    _apply_rotation(chain_b, rotation)

    _apply_translation(chain_b, np.array([distance, 0.0, 0.0]))

    return _combine_chains(chain_a, chain_b)


def create_antiparallel_pair(
    strand1: Structure.Structure, strand2: Structure.Structure, separation: float = 4.7
) -> Structure.Structure:
    chain_a = copy.deepcopy(_structure_to_chain(strand1, "A"))
    chain_b = copy.deepcopy(_structure_to_chain(strand2, "B"))

    _center_chain(chain_a)
    _center_chain(chain_b)

    rotation = _rotation_matrix_xyz(0.0, 0.0, 180.0)
    _apply_rotation(chain_b, rotation)

    _apply_translation(chain_b, np.array([0.0, separation, 0.0]))

    return _combine_chains(chain_a, chain_b)


def create_parallel_pair(
    strand1: Structure.Structure, strand2: Structure.Structure, separation: float = 4.7
) -> Structure.Structure:
    chain_a = copy.deepcopy(_structure_to_chain(strand1, "A"))
    chain_b = copy.deepcopy(_structure_to_chain(strand2, "B"))

    _center_chain(chain_a)
    _center_chain(chain_b)

    _apply_translation(chain_b, np.array([0.0, separation, 0.0]))

    return _combine_chains(chain_a, chain_b)


def apply_registry_shift(chain: Chain.Chain, shift_residues: int) -> None:
    """Translate chain along its axis by shift_residues * CA_CA_DISTANCE."""
    ca_coords = [atom.coord for atom in _iter_atoms(chain) if atom.name == "CA"]
    if len(ca_coords) < 2:
        return
    axis = ca_coords[-1] - ca_coords[0]
    axis = axis / np.linalg.norm(axis)
    shift = axis * (shift_residues * CA_CA_DISTANCE)
    _apply_translation(chain, shift)


def _perturb_chain(chain: Chain.Chain, max_delta: float = 0.5) -> None:
    delta = np.random.uniform(-max_delta, max_delta, size=3)
    _apply_translation(chain, delta)


def validate_structure(structure: Structure.Structure) -> ValidationResult:
    issues: List[str] = []
    chains = list(structure.get_chains())
    if len(chains) != 2:
        issues.append("Structure does not contain exactly two chains.")
        return ValidationResult("", False, issues)

    chain_a, chain_b = chains
    if chain_a.id != "A" or chain_b.id != "B":
        issues.append("Chain IDs are not A and B.")

    residues_a = [res for res in chain_a if is_aa(res, standard=True)]
    residues_b = [res for res in chain_b if is_aa(res, standard=True)]

    if not residues_a:
        issues.append("Chain A has no residues.")
    if not residues_b:
        issues.append("Chain B has no residues.")

    # Clash check between chains only (inter-chain clashes)
    coords_a = np.array([atom.coord for atom in _iter_atoms(chain_a)])
    coords_b = np.array([atom.coord for atom in _iter_atoms(chain_b)])
    if coords_a.size == 0 or coords_b.size == 0:
        issues.append("Missing atom coordinates.")
    else:
        for coord in coords_a:
            distances = np.linalg.norm(coords_b - coord, axis=1)
            if np.any(distances < 2.0):
                issues.append("Inter-chain clash detected (<2.0 Å).")
                break

    ok = len(issues) == 0
    return ValidationResult("", ok, issues)


def save_structure(structure: Structure.Structure, filename: str) -> None:
    io = PDBIO()
    io.set_structure(structure)
    io.save(filename)


def _write_manifest(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _readme_contents() -> str:
    return (
        "# Starting Structures for Aβ42–Tau Complexes\n\n"
        "This directory contains initial structures for molecular dynamics (MD) setup.\n\n"
        "## Track A: Disordered Encounter Complexes\n"
        "Extended Aβ42 and Tau peptides are placed at varied center-of-mass (COM) distances\n"
        "with randomized rotations. These represent early, flexible encounter states for\n"
        "sampling intrinsically disordered protein (IDP) interactions.\n\n"
        "## Track B: Cross-β Templates\n"
        "Aβ42 and Tau fragments are modeled as β-strands with amyloid-like geometry\n"
        "(φ=-139°, ψ=135°). Parallel and antiparallel orientations are generated with\n"
        "registry shifts to represent structured oligomeric states.\n"
    )


def generate_disordered_encounters(
    ab42_seq: str,
    tau_seq: str,
    tau_label: str,
    output_dir: str,
    summary_rows: List[dict],
) -> List[dict]:
    track_dir = os.path.join(output_dir, "track_a_disordered")
    os.makedirs(track_dir, exist_ok=True)

    distances = [15, 20, 25]
    angles = [0, 90, 180, 270]
    manifest_rows: List[dict] = []

    for distance in distances:
        for rotation_id in range(5):
            rotations = (random.choice(angles), random.choice(angles), random.choice(angles))
            ab_struct = build_extended_strand(ab42_seq)
            tau_struct = build_extended_strand(tau_seq)

            complex_struct = place_two_chains(ab_struct, tau_struct, distance, rotations)

            filename = f"AB42_{tau_label}_d{distance}_r{rotation_id}.pdb"
            filepath = os.path.join(track_dir, filename)

            _resolve_clashes_and_save(complex_struct, filepath)

            manifest_rows.append(
                {
                    "filename": filename,
                    "distance": distance,
                    "rotation_id": rotation_id,
                    "rotation_angles": ";".join(map(str, rotations)),
                }
            )
            summary_rows.append(
                {
                    "filename": os.path.join("track_a_disordered", filename),
                    "track": "A",
                    "ab42_fragment": "full",
                    "tau_fragment": tau_label,
                    "orientation": "random",
                    "registry_shift": "",
                    "initial_com_distance": distance,
                    "notes": "disordered encounter",
                }
            )

    manifest_path = os.path.join(track_dir, "manifest_trackA.csv")
    _write_manifest(manifest_path, manifest_rows)
    return manifest_rows


def generate_crossbeta_templates(
    ab42_seq: str,
    tau_seq: str,
    tau_label: str,
    output_dir: str,
    summary_rows: List[dict],
) -> List[dict]:
    track_dir = os.path.join(output_dir, "track_b_crossbeta")
    os.makedirs(track_dir, exist_ok=True)

    shifts = [-4, -2, 0, 2, 4]
    manifest_rows: List[dict] = []

    for orientation in ["parallel", "antiparallel"]:
        for shift in shifts:
            ab_struct = build_beta_strand(ab42_seq)
            tau_struct = build_beta_strand(tau_seq)

            if orientation == "parallel":
                complex_struct = create_parallel_pair(ab_struct, tau_struct)
            else:
                complex_struct = create_antiparallel_pair(ab_struct, tau_struct)

            chain_b = next(chain for chain in complex_struct.get_chains() if chain.id == "B")
            apply_registry_shift(chain_b, shift)

            filename = f"AB42_{tau_label}_{orientation}_shift{shift}.pdb"
            filepath = os.path.join(track_dir, filename)

            _resolve_clashes_and_save(complex_struct, filepath)

            manifest_rows.append(
                {
                    "filename": filename,
                    "orientation": orientation,
                    "registry_shift": shift,
                }
            )
            summary_rows.append(
                {
                    "filename": os.path.join("track_b_crossbeta", filename),
                    "track": "B",
                    "ab42_fragment": "full",
                    "tau_fragment": tau_label,
                    "orientation": orientation,
                    "registry_shift": shift,
                    "initial_com_distance": "",
                    "notes": "cross-beta template",
                }
            )

    manifest_path = os.path.join(track_dir, "manifest_trackB.csv")
    _write_manifest(manifest_path, manifest_rows)
    return manifest_rows


def _resolve_clashes_and_save(structure: Structure.Structure, filepath: str) -> None:
    chains = list(structure.get_chains())
    if len(chains) != 2:
        save_structure(structure, filepath)
        return

    chain_b = chains[1]
    for _ in range(10):
        result = validate_structure(structure)
        if result.ok:
            save_structure(structure, filepath)
            return
        _perturb_chain(chain_b)
    save_structure(structure, filepath)


def validate_all_structures(output_dir: str) -> List[ValidationResult]:
    results: List[ValidationResult] = []
    validation_path = os.path.join(output_dir, "validation_report.txt")
    with open(validation_path, "w", encoding="utf-8") as handle:
        for root, _, files in os.walk(output_dir):
            for file in files:
                if not file.endswith(".pdb"):
                    continue
                filepath = os.path.join(root, file)
                structure = _load_structure(filepath)
                result = validate_structure(structure)
                result.filename = os.path.relpath(filepath, output_dir)
                results.append(result)
                status = "OK" if result.ok else "FAIL"
                handle.write(f"{result.filename}: {status}\n")
                if result.issues:
                    for issue in result.issues:
                        handle.write(f"  - {issue}\n")
    return results


def _load_structure(filepath: str) -> Structure.Structure:
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    return parser.get_structure("loaded", filepath)


def _write_summary_csv(output_dir: str, rows: List[dict]) -> None:
    path = os.path.join(output_dir, "summary.csv")
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_pymol_script(output_dir: str) -> None:
    script_path = os.path.join(output_dir, "view_structures.pml")
    lines = [
        "reinitialize",
        "bg_color white",
    ]
    for root, _, files in os.walk(output_dir):
        for file in sorted(files):
            if not file.endswith(".pdb"):
                continue
            rel = os.path.relpath(os.path.join(root, file), output_dir)
            obj_name = os.path.splitext(file)[0]
            lines.append(f"load {rel}, {obj_name}")
            lines.append(f"color red, {obj_name} and chain A")
            lines.append(f"color blue, {obj_name} and chain B")
    lines.append("set grid_mode, 1")
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    ab42_seq = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
    tau_phf6_seq = "VQIVYKPVDLSKV"
    tau_exon7_seq = "GQKGQANATRIPAKTPPAPKTPPS"

    output_dir = "starting_structures"
    os.makedirs(output_dir, exist_ok=True)

    summary_rows: List[dict] = []

    generate_disordered_encounters(
        ab42_seq, tau_phf6_seq, "TauPHF6", output_dir, summary_rows
    )
    generate_disordered_encounters(
        ab42_seq, tau_exon7_seq, "TauExon7", output_dir, summary_rows
    )

    generate_crossbeta_templates(
        ab42_seq, tau_phf6_seq, "TauPHF6", output_dir, summary_rows
    )
    generate_crossbeta_templates(
        ab42_seq, tau_exon7_seq, "TauExon7", output_dir, summary_rows
    )

    _write_summary_csv(output_dir, summary_rows)

    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as handle:
        handle.write(_readme_contents())

    validate_all_structures(output_dir)
    _write_pymol_script(output_dir)

    print(f"Generated structures in {output_dir}/")


if __name__ == "__main__":
    main()
