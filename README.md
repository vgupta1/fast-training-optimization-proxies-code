# Code for the optimization proxies paper

- `radiation/`: radiation therapy with dose thresholds as lambda (PortPy lung data).
- `d_optimal/` (to come): multitask D-optimal design, adapted from Qiran Dong's code,
  https://github.com/Cumberkid/learn-optimization-proxy.
- `slurm/`: batch files for USC CARC.

## Radiation

`radiation/instance/` is a compact instance (40 MB) built from one PortPy patient, Lung_Patient_2, without
down-sampling: 6,004 beamlets and 386,584 voxels. The experiments need only this folder. To rebuild it from the
raw data (Python 3.12; 3.2 GB download, not stored in this repo):

    pip install -r requirements-extract.txt
    cd radiation
    python scripts/download_data.py --out portpy_data
    python scripts/extract_instance.py --data-dir portpy_data/data --out instance

`radproxy/instance.py` holds the thresholds, h and its gradient; `radproxy/solve.py` is the CVXPY model.
`scripts/solve_draws.py` solves at random draws of lambda; `scripts/summarize_draws.py` reports solve times,
how often each threshold binds, and how well one fixed plan does.
The ridge constant RIDGE = 1e-6 is a placeholder.

Data: PortPy dataset, CC-BY-NC-4.0, https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset.

## CARC

The batch files use our CARC account; to run them elsewhere, change the `--account` line.

    bash slurm/setup_env.sh                                        # once
    sbatch slurm/radiation_one.sbatch       # time one solve
    sbatch slurm/radiation_draws.sbatch     # 200 draws

## License

Code: MIT (see `LICENSE`). Data in `radiation/instance/`: CC-BY-NC-4.0, adapted from the PortPy dataset
(see `radiation/instance/LICENSE.md`).
