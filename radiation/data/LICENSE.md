# License for the data in this folder

The files in this folder are not covered by the MIT license of the code in this repository.

They are adapted from the PortPy dataset (https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset),
version 336b356c4b3066ece5136ccd099c80f270b4f8c4, patient Lung_Patient_2, and are shared under the same license,
Creative Commons Attribution-NonCommercial 4.0 International (https://creativecommons.org/licenses/by-nc/4.0/).

Changes: `radiation/scripts/extract_data.py` kept the clinical planner's beams and the beamlets selected by
PortPy, combined the sparse dose matrices, and added derived structures (rings around the tumor, lungs minus tumor).
`probe_plans.npy` holds optimal plans that we computed from these data. `meta.json` also contains the lung protocol settings distributed with the PortPy software, version 1.2.1.
