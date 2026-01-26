# Structure preparation scripts

## Part 1: download + clean structures (CPU-only)

```bash
bash scripts/master_part1.sh
```

### What it does
- Creates `project/structures/{raw,work,prepared}`
- Downloads PDB, PED, and AlphaFold structures
- Cleans structures (removes waters, DNA, and unwanted ligands)
- Selects diverse models for ensembles
- Extracts fibril segments
- Applies p53 mutations and removes Zn for R175H
- Adds missing atoms and hydrogens with `pdb2pqr`

### Outputs
Prepared structures are written to:

```
project/structures/prepared
```

Logs are saved under:

```
project/structures/prepared/logs
project/logs/part1_prepare.log
```
