The chain scripts that ran Phase N's load pilots and run on 2026-12-15 and 2026-12-16, and their logs.
chain_npilot_20261215_182633: pilot on 303fdc8, passed (n_control.txt); its directory is
  results/pilot/nload_20261215_182733, whose kernel.log holds 3 NVRM out-of-memory lines, written while
  about 14 GB of agents' copies of the repository were in the scratch directory, a tmpfs in host memory.
chain_npilot_20261215_192856: pilot on 303fdc8, refused at the driver's preflight before any request:
  test_no_phase_n_data_exists failed on the first pilot's directory (fixed by PR #60). No directory.
chain_npilot_20261215_215338: pilot on e53d2cd, passed (n_control.txt); its directory is
  results/pilot/nload_20261215_215608, the pilot the run names.
chain_n1_20261216_103002: the run on e53d2cd, the pilot's commit, from 10:30 to 17:10 on 2026-12-16; its
  directory is results/n1_20261216_103002. Its grades, n_grade.json, were written after the run by
  analysis/n_grade.py.
The scripts and logs are as they ran. chain_g_common.sh is Phase J's, unchanged.
analysis/n_report.py reproduces analysis/n_report_n1_20261216_103002.md byte for byte from the run's directory.
