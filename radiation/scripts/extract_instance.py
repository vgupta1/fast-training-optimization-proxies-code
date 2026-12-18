"""Extract a compact optimization instance from a PortPy patient.

Runs on a machine with PortPy and the raw data. Writes to --out:
  D.npz            sparse dose-influence matrix (voxels x beamlets), dose in Gy PER FRACTION
  Qx.npz, Qy.npz   PortPy's neighbor-difference matrices for the smoothness term
  structures.npz   for each structure s: idx_s (rows of D) and vol_s (voxel volumes, cc)
  meta.json        sizes, coverage of the dose grid, PortPy's objective weights and clinical criteria

Nothing is down-sampled. Usage:
  python scripts/extract_instance.py --data-dir ../portpy_data/data --patient Lung_Patient_2 --out instance
"""
import argparse
import json
import os

import numpy as np
import portpy.photon as pp
import scipy.sparse as sp

PROTOCOL = "Lung_2Gy_30Fx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--patient", default="Lung_Patient_2")
    ap.add_argument("--out", default="instance")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = pp.DataExplorer(data_dir=a.data_dir, patient_id=a.patient)
    structs = pp.Structures(data)
    beams = pp.Beams(data)  # only the planner's beams were downloaded
    opt_params = data.load_config_opt_params(protocol_name=PROTOCOL)
    criteria = pp.ClinicalCriteria(data, protocol_name=PROTOCOL)

    # Build the structures that are not stored: five rings around the PTV, lungs minus GTV.
    structs.create_opt_structures(opt_params=opt_params, clinical_criteria=criteria)
    inf = pp.InfluenceMatrix(structs=structs, beams=beams)
    D = sp.csr_matrix(inf.A, dtype=np.float64)
    n = D.shape[1]

    Qx, Qy, num_rows, num_cols = pp.Optimization.get_smoothness_matrix(inf.beamlets_dict)
    Qx, Qy = sp.csr_matrix(Qx, dtype=np.float64), sp.csr_matrix(Qy, dtype=np.float64)

    arrays, info = {}, {}
    for s in structs.get_structures():
        idx = np.asarray(inf.get_opt_voxels_idx(s), dtype=np.int64)
        if len(idx) == 0:
            print("no optimization voxels:", s)
            continue
        assert idx.min() >= 0 and idx.max() < D.shape[0]
        arrays["idx_" + s] = idx
        arrays["vol_" + s] = np.asarray(inf.get_opt_voxels_volume_cc(s), dtype=np.float64)
        info[s] = {"voxels": int(len(idx)), "nnz": int(D[idx].nnz),
                   "fraction_in_grid": float(structs.get_fraction_of_vol_in_calc_box(s))}

    sp.save_npz(os.path.join(a.out, "D.npz"), D)
    sp.save_npz(os.path.join(a.out, "Qx.npz"), Qx)
    sp.save_npz(os.path.join(a.out, "Qy.npz"), Qy)
    np.savez_compressed(os.path.join(a.out, "structures.npz"), **arrays)
    meta = {"patient": a.patient, "protocol": PROTOCOL,
            "voxels": int(D.shape[0]), "beamlets": int(n), "nnz": int(D.nnz),
            "beam_ids": [int(b) for b in beams.get_all_beam_ids()],
            "beamlets_per_beam": [int(b["end_beamlet_idx"] - b["start_beamlet_idx"] + 1)
                                  for b in inf.beamlets_dict],
            "num_fractions": int(criteria.get_num_of_fractions()),
            "num_rows": int(num_rows), "num_cols": int(num_cols),
            "structures": info, "opt_params": opt_params,
            "clinical_criteria": criteria.clinical_criteria_dict}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in meta if k not in ("opt_params", "clinical_criteria")}, indent=1))


if __name__ == "__main__":
    main()
