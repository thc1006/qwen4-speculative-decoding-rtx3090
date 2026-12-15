The chain scripts that ran Phase K's load pilot and run on 2026-12-14, and their logs.
chain_kpilot_20261214_102906: pilot on eb8787c, at the five limits, passed (k_control.txt); its directory is
  results/pilot/kload_20261214_102906.
chain_k1_20261214_155200: the run on eb8787c, the pilot's commit, from 15:52 on 2026-12-14 to 00:49 on
  2026-12-15; its directory is results/k1_20261214_155230. It wrote no report: analysis/k_report.py was
  written and reviewed after the run and before its data was read.
The two scripts are as they ran. chain_g_common.sh is Phase J's, unchanged.
analysis/k_report.py reproduces analysis/k_report_k1_20261214_155230.md byte for byte from the run's directory.
