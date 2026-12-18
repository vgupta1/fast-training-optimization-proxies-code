"""Download the raw PortPy files for one patient (3.2 GB) from Hugging Face, at a fixed version.

Gets the patient-level files and the clinical planner's beams only.
  python scripts/download_data.py --out portpy_data
"""
import argparse

from huggingface_hub import snapshot_download

REPO = "PortPy-Project/PortPy_Dataset"
REVISION = "336b356c4b3066ece5136ccd099c80f270b4f8c4"   # dataset version used in the paper
PATIENT = "Lung_Patient_2"
PLANNER_BEAMS = (0, 37, 42, 48, 54, 60, 66)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="portpy_data")
    a = ap.parse_args()
    p = f"data/{PATIENT}"
    files = [f"{p}/{f}" for f in ("PlannerBeams.json", "StructureSet_MetaData.json", "StructureSet_Data.h5",
                                  "OptimizationVoxels_MetaData.json", "OptimizationVoxels_Data.h5",
                                  "CT_MetaData.json", "CT_Data.h5")]
    files += [f"{p}/Beams/Beam_{b}_{s}" for b in PLANNER_BEAMS for s in ("MetaData.json", "Data.h5")]
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=a.out, allow_patterns=files)
    print("done:", a.out)
