The chain scripts that ran Phase P's load pilots and run on 2026-12-17 and 2026-12-18, and their logs.
chain_ppilot_20261217_222615: pilot on 3f4bc4b, refused at the driver's preflight before any request: two
  tests failed when the suite ran serially, where the parallel runner had passed (fixed by PR #69). No
  directory.
chain_ppilot_20261218_040141: pilot on 2d36292; its directory is results/pilot/pload_20261218_040141. The
  control refused it (p_control.txt) in the four arms at two and four in flight: it read the CPU list of the
  taskset the driver puts before the server as the server's -c (fixed by PR #70).
chain_ppilot_20261218_080049: pilot on 546b380, passed (p_control.txt); its directory is
  results/pilot/pload_20261218_080049, the pilot the run names.
chain_p1_20261218_092029: the run on 546b380, the pilot's commit, from 09:20 to 16:28 on 2026-12-18; its
  directory is results/p1_20261218_092059. Its grades, n_grade.json, were written after the run by
  analysis/n_grade.py.
The scripts and logs are as they ran. chain_g_common.sh is Phase J's, unchanged.
The runner's sq1/all_results.json, 130 MB, is committed as sq1/all_results.json.gz (gzip -n -9): GitHub
refuses a file past 100 MB. Its records are the 64 per-arm records, which tests/test_p_results.py checks,
and no script reads it.
analysis/p_report.py reproduces analysis/p_report_p1_20261218_092059.md byte for byte from the run's directory.
