# POLKA · CS 180 final paper

Open main.pdf for the verified four-page paper followed by one page of references. Compile main.tex with Tectonic (`tectonic main.tex`) or use XeLaTeX with BibTeX. The included IEEEtran.cls and figures are local. Recheck pagination if changing the TeX engine.

## Evidence behind the paper

- The author order follows the November 13 proposal. Figure 6 is its virtual-camera illustration. The three-scale example includes context, while the evaluated hand model uses two scales.
- Figures 1–4 and 7 come from the CS 180 deck assets (splash, hardware, tracking_fig, dit_arch and tasks). The tasks montage depicts human demonstrations. The robot observation comes from rollout_3x.mp4.
- Figure 5 uses the timestamps and normalized gripper_open columns of the AirPods take-001 tracks.npz export. Run `python plot.py` with NumPy and Matplotlib to regenerate it from opening.csv. This is optional.
- Calibration checks follow the presentation. Tracker details follow gripper_sim/dot_acquisition.py, dot_tracker.py, tracker.py, stereo_fit.py, spline_smoothing.py and scripts/spline_track.py.
- Table I follows runs/track_accuracy/tracking_accuracy_table.tex and the static 191619, sweep 193925 and fast 204246 analysis reports from December 4. The calibrated comparison uses abs_cad. Aligned uses rel_world. Timing offsets were fit per recording.
- Table II uses notebook/LOG.md EXP-U029 final results with the splits recorded in EXP-U026 and EXP-U027. The training settings are in runs/exp_u029_robust_recipe/launch_sphynx.sh and the checkpoint configuration. The recorded AirPods rollout has no verified checkpoint identifier. No aggregate physical success rate is claimed.
