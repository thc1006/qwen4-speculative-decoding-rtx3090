The chain scripts that ran Phase J's load pilot and run on 2026-12-13, and their logs.
chain_jpilot_20261213_045849: pilot on 19a0b7f, at a context of 114,688 tokens, passed (j_control.txt); its
  directory is results/pilot/jload_20261213_045949. The addendum of 2026-12-13 recorded it and gave the run's
  context and manifest.
chain_j1_20261213_055334: the run on def447b, which differs from 19a0b7f in PREREGISTRATION.md alone (the
  addendum), and its report.
The three scripts are as they ran. chain_g_common.sh is Phase I's with J_PILOT, J_CTX and J_FALLBACK added to
the variables it unsets.
analysis/j_report.py reproduces the report byte for byte from the run's directory and the prompt files in
bench/g_build/prompts_114688, which are not committed; without them it adds a note that it could not compare
them with the manifest.
