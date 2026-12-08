The chain scripts that ran Phase H's load pilot and run on 2026-12-09, and their logs.
chain_hpilot_20261209_014129: pilot on 4978550, refused at preflight: a test module,
  tests/test_harness_invariants.py, and its helper tests/fake_llama_server.py, copied from another
  repository into tests/ when this one was set up and excluded from git by .git/info/exclude; the
  module's tests failed under `unittest discover` (110 failures, 346 errors), which the preflight
  runs since Phase H. Both files were moved out of tests/ and the pilot was run again on the same
  commit; no directory had been made. Its console, the failures of that module's tests, is not
  kept here; chain.log has the refusal line and a cut tail of the console.
chain_hpilot_20261209_015633: pilot on 4978550, passed (h_control.txt).
chain_h1_20261209_021306: the run on 4978550 and its report.
The three scripts are as they ran. chain_g_common.sh is Phase G's with H_PILOT added to the variables
it unsets.
