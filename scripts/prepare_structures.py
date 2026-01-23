#!/usr/bin/env python3
"""Prepare protein structures for GaMD Part 1 (CPU-only)."""
from __future__ import annotations

import argparse
import itertools
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import requests
from Bio import PDB

PDB_DOWNLOAD = "https://files.rcsb.org/download/{pdb_id}.pdb"
ALPHAFOLD_DOWNLOAD = "https://alphafold.ebi.ac.uk/files/{model_id}-model_v4.pdb"
PED_CANDIDATE_URLS = [
    "https://proteinensemble.org/download/{ped_id}/{ped_id}.pdb",
    "https://proteinensemble.org/ensemble/{ped_id}.pdb",
    "https://proteinensemble.org/ensemble/{ped_id}/download",
    "https://proteinensemble.org/ensemble/{ped_id}/pdb",
]

DNA_RESNAMES = {
    "DA",
    "DT",
    "DG",
    "DC",
    "DI",
    "A",
    "T",
    "G",
    "C",
    "U",
    "DU",
}

KEEP_WATERS = False


@dataclass(frozen=True)
class StructureSpec:
    name: str
    source: str
    source_id: str
    keep_chains: Sequence[str] | None
    keep_molecules: Sequence[str] | None
    select_models: int | None
    segment_chain_count: int | None
    remove_dna: bool
    keep_ligands: Sequence[str]
    keep_metals: Sequence[str]
    mutations: dict[int, str]
    drop_metals: bool


SPECS: list[StructureSpec] = [
    # Aβ42
    StructureSpec(
        name="1Z0Q_abeta42_monomer",
        source="pdb",
        source_id="1Z0Q",
        keep_chains=None,
        keep_molecules=None,
        select_models=7,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="6SZF_abeta42_hfip",
        source="pdb",
        source_id="6SZF",
        keep_chains=None,
        keep_molecules=None,
        select_models=5,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="5OQV_abeta42_pentamer",
        source="pdb",
        source_id="5OQV",
        keep_chains=list("ABCDE"),
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="2NAO_abeta42_fibril",
        source="pdb",
        source_id="2NAO",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=12,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="7Q4B_abeta42_brain_fibril",
        source="pdb",
        source_id="7Q4B",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=12,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    # Tau K18
    StructureSpec(
        name="PED00192_tau_k18_ensemble",
        source="ped",
        source_id="PED00192",
        keep_chains=None,
        keep_molecules=None,
        select_models=10,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="PED00443_tau_k18_idpgan",
        source="ped",
        source_id="PED00443",
        keep_chains=None,
        keep_molecules=None,
        select_models=8,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="5O3L_tau_filament",
        source="pdb",
        source_id="5O3L",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=8,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="6NWP_tau_phf",
        source="pdb",
        source_id="6NWP",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=8,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="2MZ7_tau_fragment",
        source="pdb",
        source_id="2MZ7",
        keep_chains=None,
        keep_molecules=("TAU",),
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    # c-Myc
    StructureSpec(
        name="PED00049_myc_tad",
        source="ped",
        source_id="PED00049",
        keep_chains=None,
        keep_molecules=None,
        select_models=7,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="AF-P01106-F1_myc_bhlh",
        source="alphafold",
        source_id="AF-P01106-F1",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="6G6J_myc_only",
        source="pdb",
        source_id="6G6J",
        keep_chains=None,
        keep_molecules=("MYC",),
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="1NKP_myc_max_no_dna",
        source="pdb",
        source_id="1NKP",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=True,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="1MV0_myc_ligand",
        source="pdb",
        source_id="1MV0",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=("F4", "100"),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    # α-syn
    StructureSpec(
        name="PED00024_asyn_ensemble",
        source="ped",
        source_id="PED00024",
        keep_chains=None,
        keep_molecules=None,
        select_models=8,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="1XQ8_asyn_micelle",
        source="pdb",
        source_id="1XQ8",
        keep_chains=None,
        keep_molecules=None,
        select_models=1,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="2KKW_asyn_partial",
        source="pdb",
        source_id="2KKW",
        keep_chains=None,
        keep_molecules=None,
        select_models=5,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="8A9L_asyn_fibril",
        source="pdb",
        source_id="8A9L",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=8,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="8FPT_asyn_fibril_nmr",
        source="pdb",
        source_id="8FPT",
        keep_chains=None,
        keep_molecules=None,
        select_models=1,
        segment_chain_count=8,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
    # p53
    StructureSpec(
        name="2AHI_p53_wt",
        source="pdb",
        source_id="2AHI",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=("ZN",),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="2AHI_p53_R175H",
        source="pdb",
        source_id="2AHI",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={175: "HIS"},
        drop_metals=True,
    ),
    StructureSpec(
        name="2AHI_p53_R248Q",
        source="pdb",
        source_id="2AHI",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=("ZN",),
        mutations={248: "GLN"},
        drop_metals=False,
    ),
    StructureSpec(
        name="2AHI_p53_Y220C",
        source="pdb",
        source_id="2AHI",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=("ZN",),
        mutations={220: "CYS"},
        drop_metals=False,
    ),
    StructureSpec(
        name="2FEJ_p53_ensemble",
        source="pdb",
        source_id="2FEJ",
        keep_chains=None,
        keep_molecules=None,
        select_models=5,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=("ZN",),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="5G4O_p53_Y220C_apo",
        source="pdb",
        source_id="5G4O",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=("ZN",),
        mutations={},
        drop_metals=False,
    ),
    StructureSpec(
        name="2VUK_p53_R175H",
        source="pdb",
        source_id="2VUK",
        keep_chains=None,
        keep_molecules=None,
        select_models=None,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=True,
    ),
    StructureSpec(
        name="PED00086_p53_tad",
        source="ped",
        source_id="PED00086",
        keep_chains=None,
        keep_molecules=None,
        select_models=5,
        segment_chain_count=None,
        remove_dna=False,
        keep_ligands=(),
        keep_metals=(),
        mutations={},
        drop_metals=False,
    ),
]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"Failed download {url} ({response.status_code})")
    dest.write_bytes(response.content)


def download_structure(spec: StructureSpec, raw_dir: Path) -> Path:
    if spec.source == "pdb":
        url = PDB_DOWNLOAD.format(pdb_id=spec.source_id)
    elif spec.source == "alphafold":
        url = ALPHAFOLD_DOWNLOAD.format(model_id=spec.source_id)
    elif spec.source == "ped":
        for candidate in PED_CANDIDATE_URLS:
            try:
                trial = candidate.format(ped_id=spec.source_id)
                dest = raw_dir / f"{spec.source_id}.pdb"
                download_file(trial, dest)
                return dest
            except Exception:
                continue
        raise RuntimeError(f"Failed to download {spec.source_id} from PED")
    else:
        raise ValueError(f"Unknown source {spec.source}")

    dest = raw_dir / f"{spec.source_id}.pdb"
    download_file(url, dest)
    return dest


def is_water(residue: PDB.Residue.Residue) -> bool:
    return residue.id[0].startswith("W") or residue.get_resname() in {"HOH", "WAT"}


def chain_map_from_header(header: dict) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for compound in header.get("compound", {}).values():
        molecule = compound.get("molecule")
        chains = compound.get("chain")
        if not molecule or not chains:
            continue
        for chain_id in chains:
            mapping[chain_id.strip()] = molecule
    return mapping


def resolve_keep_chains(
    keep_chains: Sequence[str] | None,
    keep_molecules: Sequence[str] | None,
    chain_map: dict[str, str],
) -> Sequence[str] | None:
    if keep_chains:
        return keep_chains
    if not keep_molecules:
        return None
    selected = []
    for chain_id, molecule in chain_map.items():
        for keyword in keep_molecules:
            if keyword.lower() in molecule.lower():
                selected.append(chain_id)
                break
    return selected or None


def strip_structure(
    structure: PDB.Structure.Structure,
    keep_chains: Sequence[str] | None,
    keep_ligands: Sequence[str],
    keep_metals: Sequence[str],
    remove_dna: bool,
    drop_metals: bool,
) -> None:
    for model in list(structure):
        for chain in list(model):
            if keep_chains and chain.id not in keep_chains:
                model.detach_child(chain.id)
                continue
            for residue in list(chain):
                resname = residue.get_resname().strip()
                hetflag = residue.id[0].strip()
                if remove_dna and resname in DNA_RESNAMES:
                    chain.detach_child(residue.id)
                    continue
                if is_water(residue) and not KEEP_WATERS:
                    chain.detach_child(residue.id)
                    continue
                if hetflag:
                    if resname in keep_ligands:
                        continue
                    if resname in keep_metals and not drop_metals:
                        continue
                    chain.detach_child(residue.id)


BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT", "CB"}


def apply_mutations(structure: PDB.Structure.Structure, mutations: dict[int, str]) -> None:
    if not mutations:
        return
    for model in structure:
        for chain in model:
            for residue in list(chain):
                if residue.id[0].strip():
                    continue
                resseq = residue.id[1]
                if resseq in mutations:
                    new_name = mutations[resseq]
                    residue.resname = new_name
                    for atom in list(residue):
                        if atom.name not in BACKBONE_ATOMS:
                            residue.detach_child(atom.id)


def select_models_diverse(structure: PDB.Structure.Structure, count: int) -> list[int]:
    model_ids = [model.id for model in structure]
    if count >= len(model_ids):
        return model_ids
    ca_sets = []
    for model in structure:
        atoms = [atom for atom in model.get_atoms() if atom.get_id() == "CA"]
        ca_sets.append(atoms)
    rmsd = np.zeros((len(ca_sets), len(ca_sets)))
    sup = PDB.Superimposer()
    for i, j in itertools.combinations(range(len(ca_sets)), 2):
        if len(ca_sets[i]) != len(ca_sets[j]):
            rmsd[i, j] = rmsd[j, i] = np.inf
            continue
        sup.set_atoms(ca_sets[i], ca_sets[j])
        rmsd[i, j] = rmsd[j, i] = sup.rms
    selected = [0]
    while len(selected) < count:
        remaining = [i for i in range(len(ca_sets)) if i not in selected]
        scores = [min(rmsd[idx, j] for j in selected) for idx in remaining]
        next_idx = remaining[int(np.argmax(scores))]
        selected.append(next_idx)
    return [model_ids[i] for i in selected]


def extract_segment(structure: PDB.Structure.Structure, chain_count: int) -> None:
    for model in structure:
        chains = list(model)
        for chain in chains[chain_count:]:
            model.detach_child(chain.id)


def write_models(
    structure: PDB.Structure.Structure,
    output_dir: Path,
    base_name: str,
    selected_models: Iterable[int] | None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    io = PDB.PDBIO()
    outputs = []
    for model in structure:
        if selected_models and model.id not in selected_models:
            continue
        io.set_structure(model)
        suffix = f"model{model.id:02d}" if selected_models else "model00"
        out_path = output_dir / f"{base_name}_{suffix}.pdb"
        io.save(str(out_path))
        outputs.append(out_path)
    return outputs


def run_pdb2pqr(input_pdb: Path, output_pdb: Path, log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{input_pdb.stem}_pdb2pqr.log"
    cmd = [
        "pdb2pqr",
        "--ff=AMBER",
        "--with-ph=7.0",
        "--drop-water",
        "--keep-chain",
        "--pdb-output",
        str(output_pdb),
        str(input_pdb),
    ]
    with log_file.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, check=True, stdout=handle, stderr=subprocess.STDOUT)


def process_structure(spec: StructureSpec, raw_dir: Path, work_dir: Path, out_dir: Path) -> None:
    raw_path = download_structure(spec, raw_dir)
    header = PDB.parse_pdb_header(str(raw_path))
    chain_map = chain_map_from_header(header)
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure(spec.name, str(raw_path))

    keep_chains = resolve_keep_chains(spec.keep_chains, spec.keep_molecules, chain_map)

    strip_structure(
        structure,
        keep_chains=keep_chains,
        keep_ligands=spec.keep_ligands,
        keep_metals=spec.keep_metals,
        remove_dna=spec.remove_dna,
        drop_metals=spec.drop_metals,
    )
    apply_mutations(structure, spec.mutations)
    if spec.segment_chain_count:
        extract_segment(structure, spec.segment_chain_count)

    selected_models = None
    if spec.select_models:
        selected_models = select_models_diverse(structure, spec.select_models)

    model_paths = write_models(structure, work_dir, spec.name, selected_models)
    for model_path in model_paths:
        out_name = model_path.name.replace(".pdb", "_prepared.pdb")
        out_path = out_dir / out_name
        run_pdb2pqr(model_path, out_path, out_dir / "logs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("project"))
    args = parser.parse_args()

    base_dir = args.project_dir
    raw_dir = base_dir / "structures" / "raw"
    work_dir = base_dir / "structures" / "work"
    out_dir = base_dir / "structures" / "prepared"

    raw_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in SPECS:
        print(f"Processing {spec.name}")
        process_structure(spec, raw_dir, work_dir, out_dir)


if __name__ == "__main__":
    main()
