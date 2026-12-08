The chain scripts that ran Phase G's load pilots and run on 2026-12-08, and their logs.
chain_gpilot_20261208_074519: pilot at -c 131072 (commit ed951a8), memory margin failed.
chain_gpilot_20261208_091525: pilot at -c 122880 (e510322), refused at preflight (a test read untracked results; fixed in #33).
chain_gpilot_20261208_094116: pilot at -c 122880 (ae345d2), refused at preflight (the unit-test process segfaulted).
chain_gpilot_20261208_094720: pilot at -c 122880 (ae345d2), memory margin failed.
chain_gpilot_20261208_101610: pilot at -c 114688 (c095a3e), passed; pp_predictions_114688.md is
  analysis/g_predictions.py --ctx 114688 --pp run by hand, since the chain called it without --ctx.
chain_g1_20261208_110258: the run at -c 114688 (5bab643) and its reports.
The three scripts are as they stood after the run. Earlier they differed: G_CTX was added to
chain_gpilot.sh and chain_g1.sh after the first pilot, PYTHONFAULTHANDLER=1 to chain_g_common.sh
after the segfault, and --ctx to chain_gpilot.sh's g_predictions call after the 114688 pilot.
