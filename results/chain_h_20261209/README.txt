The chain scripts that ran Phase H's load pilot and run on 2026-12-09, and their logs.
chain_hpilot_20261209_014129: pilot on 4978550, refused at preflight: two files copied from another
  repository into tests/ when this one was set up, excluded from git by .git/info/exclude, failed
  under `unittest discover`, which the preflight runs since Phase H. They were moved out of tests/
  and the pilot was run again on the same commit; no directory had been made. Its console, the
  failures of those files' tests, is not kept here; chain.log has the refusal's first line.
chain_hpilot_20261209_015633: pilot on 4978550, passed (h_control.txt).
chain_h1_20261209_021306: the run on 4978550 and its report.
The three scripts are as they ran. chain_g_common.sh is Phase G's with H_PILOT added to the variables
it unsets.
