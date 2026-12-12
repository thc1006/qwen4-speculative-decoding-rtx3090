The chain scripts that ran Phase I's load pilots and run on 2026-12-10 and 2026-12-12, and their logs.
chain_ipilot_20261210_001039: pilot on 581a7bc, on the old file with the four arms registered before the
  revision of 2026-12-12, passed (i_control.txt); its directory is results/pilot/iload_20261210_001039.
  The revision made a pilot on the new file a condition of the run, so this pilot did not let the run start.
chain_ipilot_20261212_071820: pilot on 574d16b, on the new file with the six arms, passed (i_control.txt).
chain_i1_20261212_075003: the run on 574d16b and its report.
The three scripts are as they ran. chain_g_common.sh is Phase M's, unchanged.
results/i1_20261212_075103/sq1/all_results.json is 64 MB, above GitHub's 50 MB warning and under its
100 MB limit; it is kept as the runner wrote it, as every earlier run's is. analysis/i_report.py does
not read it: it reads the per-arm files beside it, and gives the same report without it.
