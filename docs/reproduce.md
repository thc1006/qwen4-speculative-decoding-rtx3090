# How to recompute

Clone the whole history, not a shallow copy or an archive: the reports of
Phases G and J check that each load pilot's commit is an ancestor of its
run's, and without the history they read the answers recorded in
[`docs/pilot_ancestry.json`](pilot_ancestry.json) and say so when a pair
is not there; the order of registrations and runs is checked against the
history only in a full clone.

The analysis and the tests use the standard library alone and run here with
Python 3.13, except `analysis/plot.py`, `analysis/e_predictions.py` and
`analysis/g_more.py`, which need the packages in
[`requirements.txt`](../requirements.txt); `analysis/g_more.py` also reads the
model's first GGUF file and the llama.cpp clone's gguf-py.
`analysis/make_figure_glyphs.py`, which remakes the letter shapes the figures
are drawn with, needs fontTools, which matplotlib installs. The scripts that
read the model files' headers, `analysis/diag/mtp_verify.py`,
`analysis/diag/n_files.py` and `analysis/diag/p_rows.py`, import the llama.cpp
clone's gguf-py, and `analysis/diag/n_files.py` also jinja2. Each report in
the table below is its script's output from the run's committed files, and
`tests/test_reports.py` regenerates them from any directory and compares them
byte for byte. A report notes when `bench/retest_runner.py` in the tree is not
the one the run used; those note lines are expected for runs older than the
tree.

| report | command |
|---|---|
| [`l1_report_l1_20261205_004021.md`](../analysis/l1_report_l1_20261205_004021.md) | `python3 analysis/l1_report.py results/l1_20261205_004021` |
| [`l2_report_l2_20261205_012903.md`](../analysis/l2_report_l2_20261205_012903.md) | `python3 analysis/l2_report.py results/l2_20261205_012903` |
| [`l3_report_l3_20261205_025955.md`](../analysis/l3_report_l3_20261205_025955.md) | `python3 analysis/l3_report.py results/l3_20261205_025955` |
| [`l3_dips_l3_20261205_025955.md`](../analysis/l3_dips_l3_20261205_025955.md) | `python3 analysis/l3_dips.py results/l3_20261205_025955` |
| [`a_report_a_20261205_144004.md`](../analysis/a_report_a_20261205_144004.md) | `python3 analysis/a_report.py results/a_20261205_144004` |
| [`a_report_a2_20261206_172812.md`](../analysis/a_report_a2_20261206_172812.md) | `python3 analysis/a_report.py results/a2_20261206_172812 results/a_20261205_144004` |
| [`a_extra_a_20261205_144004.md`](../analysis/a_extra_a_20261205_144004.md) | `python3 analysis/a_extra.py results/a_20261205_144004` |
| [`a_more_a_20261205_144004.md`](../analysis/a_more_a_20261205_144004.md) | `python3 analysis/a_more.py results/a_20261205_144004` |
| [`a_predictions_output.md`](../analysis/a_predictions_output.md) | `python3 analysis/a_predictions.py` |
| [`b_report_b_20261205_191636.md`](../analysis/b_report_b_20261205_191636.md) | `python3 analysis/b_report.py results/b_20261205_191636` |
| [`b_extra_b_20261205_191636.md`](../analysis/b_extra_b_20261205_191636.md) | `python3 analysis/b_extra.py results/b_20261205_191636` |
| [`d_report_d1_20261206_191559.md`](../analysis/d_report_d1_20261206_191559.md) | `python3 analysis/d_report.py results/d1_20261206_191559` |
| [`d_report_d2_20261206_230950.md`](../analysis/d_report_d2_20261206_230950.md) | `python3 analysis/d_report.py results/d2_20261206_230950` |
| [`d_report_d3_20261207_020901.md`](../analysis/d_report_d3_20261207_020901.md) | `python3 analysis/d_report.py results/d3_20261207_020901` |
| [`d_report_e1_20261207_065552.md`](../analysis/d_report_e1_20261207_065552.md) | `python3 analysis/d_report.py results/e1_20261207_065552` |
| [`d_report_f1_20261207_163236.md`](../analysis/d_report_f1_20261207_163236.md) | `python3 analysis/d_report.py results/f1_20261207_163236` |
| [`crash_summary_20261207.md`](../analysis/crash_summary_20261207.md) | `python3 analysis/crash_summary.py analysis/a_report_a_20261205_144004.md analysis/a_report_a2_20261206_172812.md analysis/d_report_d1_20261206_191559.md analysis/d_report_d2_20261206_230950.md analysis/d_report_d3_20261207_020901.md analysis/d_report_e1_20261207_065552.md analysis/d_report_f1_20261207_163236.md` |
| [`e_more_e1_20261207_065552.md`](../analysis/e_more_e1_20261207_065552.md) | `python3 analysis/e_more.py results/e1_20261207_065552` |
| [`f_precision_e1_20261207_065552.md`](../analysis/f_precision_e1_20261207_065552.md) | `python3 analysis/f_precision.py results/e1_20261207_065552` |
| [`f_predictions_e1_20261207_065552.md`](../analysis/f_predictions_e1_20261207_065552.md) | `python3 analysis/f_predictions.py results/e1_20261207_065552` |
| [`f_reuse_e1_20261207_065552.md`](../analysis/f_reuse_e1_20261207_065552.md) | `python3 analysis/f_reuse.py results/e1_20261207_065552` |
| [`g_predictions_output.md`](../analysis/g_predictions_output.md) | `python3 analysis/g_predictions.py` |
| [`g_predictions_output_122880.md`](../analysis/g_predictions_output_122880.md) | `python3 analysis/g_predictions.py --ctx 122880` |
| [`g_predictions_output_114688.md`](../analysis/g_predictions_output_114688.md) | `python3 analysis/g_predictions.py --ctx 114688` |
| [`g_report_g1_20261208_110258.md`](../analysis/g_report_g1_20261208_110258.md) | `python3 analysis/g_report.py results/g1_20261208_110258` |
| [`g_more_g1_20261208_110258.md`](../analysis/g_more_g1_20261208_110258.md) | `python3 analysis/g_more.py results/g1_20261208_110258` |
| [`h_predictions_output.md`](../analysis/h_predictions_output.md) | `python3 analysis/h_predictions.py` |
| [`h_report_h1_20261209_021336.md`](../analysis/h_report_h1_20261209_021336.md) | `python3 analysis/h_report.py results/h1_20261209_021336` |
| [`h_more_h1_20261209_021336.md`](../analysis/h_more_h1_20261209_021336.md) | `python3 analysis/h_more.py results/h1_20261209_021336` |
| [`m_predictions_output.md`](../analysis/m_predictions_output.md) | `python3 analysis/m_predictions.py` |
| [`m_report_m1_20261210_164550.md`](../analysis/m_report_m1_20261210_164550.md) | `python3 analysis/m_report.py results/m1_20261210_164550` |
| [`i_predictions_output.md`](../analysis/i_predictions_output.md) | `python3 analysis/i_predictions.py` |
| [`i2_predictions_output.md`](../analysis/i2_predictions_output.md) | `python3 analysis/i2_predictions.py` |
| [`i_report_i1_20261212_075103.md`](../analysis/i_report_i1_20261212_075103.md) | `python3 analysis/i_report.py results/i1_20261212_075103` |
| [`j2_predictions_output.md`](../analysis/j2_predictions_output.md) | `python3 analysis/j2_predictions.py` |
| [`j_report_j1_20261213_055404.md`](../analysis/j_report_j1_20261213_055404.md) | `python3 analysis/j_report.py results/j1_20261213_055404` |
| [`k2_predictions_output.md`](../analysis/k2_predictions_output.md) | `python3 analysis/k2_predictions.py` |
| [`k_report_k1_20261214_155230.md`](../analysis/k_report_k1_20261214_155230.md) | `python3 analysis/k_report.py results/k1_20261214_155230` |
| [`n_predictions_output.md`](../analysis/n_predictions_output.md) | `python3 analysis/n_predictions.py` |
| [`n_report_n1_20261216_103002.md`](../analysis/n_report_n1_20261216_103002.md) | `python3 analysis/n_report.py results/n1_20261216_103002` |
| [`p_predictions_output.md`](../analysis/p_predictions_output.md) | `python3 analysis/p_predictions.py` |
| [`p_report_p1_20261218_092059.md`](../analysis/p_report_p1_20261218_092059.md) | `python3 analysis/p_report.py results/p1_20261218_092059` |
| [`q_predictions_output.md`](../analysis/q_predictions_output.md) | `python3 analysis/q_predictions.py --probe results/probe/qprobe_20261223_201353` |
| [`q_report_q1_20261224_162816.md`](../analysis/q_report_q1_20261224_162816.md) | `python3 analysis/q_report.py results/q1_20261224_162816` |
| [`q_more_q1_20261224_162816.md`](../analysis/q_more_q1_20261224_162816.md) | `python3 analysis/q_more.py results/q1_20261224_162816` |
| [`r_predictions_output.md`](../analysis/r_predictions_output.md) | `python3 analysis/r_predictions.py` |
| [`r_report_r1_20261227_091754.md`](../analysis/r_report_r1_20261227_091754.md) | `python3 analysis/r_report.py results/r1_20261227_091754` |
| [`s_report_s1_20261229_032951.md`](../analysis/s_report_s1_20261229_032951.md) | `python3 analysis/s_report.py results/s1_20261229_032951` |
| [`s_predictions_output.md`](../analysis/s_predictions_output.md) | `python3 analysis/s_predictions.py` |
| [`t_predictions_output.md`](../analysis/t_predictions_output.md) | `python3 analysis/t_predictions.py` |
| [`t_report_t1_20261231_141350.md`](../analysis/t_report_t1_20261231_141350.md) | `python3 analysis/t_report.py results/t1_20261231_141350` |
| [`v_predictions_output.md`](../analysis/v_predictions_output.md) | `python3 analysis/v_predictions.py` |
| [`v_report_v1_20270101_123000.md`](../analysis/v_report_v1_20270101_123000.md) | `python3 analysis/v_report.py results/v1_20270101_123000` |
| [`w_predictions_output.md`](../analysis/w_predictions_output.md) | `python3 analysis/w_predictions.py` |

Phases G and J read prompt files that `bench/g_prompts.py` builds into
`bench/g_build`, which git does not track, from four books, llama.cpp source
files at the pinned commit and the model's tokenizer. The books are kept as
fixed copies in `bench/g_sources/`, gzipped, the bytes whose sha256
`bench/g_sources.json` pins: unpack them into `bench/g_build/sources/` and
build with `--offline`, and Gutenberg's own copies, which may change, are not
needed. Without those prompt files the G and J reports note that they could
not compare them, and `tests/test_reports.py` compares them without those note
lines; it skips `analysis/g_more.py`, and says why, when what that script
reads is missing.

Running a phase again needs more than the repository holds, and the drivers
check for most of it and stop without it. The main things are these. The
llama.cpp builds: `build_llamacpp.sh`, `bench/build_pr33778.sh` for the #33778
tree (checked by its tree id) and, for Phases N, P, Q, R, S and V, upstream
4897f0762, made with the steps its
[record](builds/4897f0762-upstream.PROVENANCE.txt) lists and checked by
`bench/n_builds.py`; Phase T builds the same commit on its host, as [that
host's record](builds/4897f0762-second-host.PROVENANCE.txt) lists. From
Phase H on, a driver runs only the builds its phase registered, every file at
the sha256 their records give and each clone at its recorded commit, so a
rebuild that does not reproduce them is refused. The model files: the weights
(`fetch_quant.sh`), for Phases M, I, J, K, N, P, Q, R, S, T and V the new file
(built by `bench/fetch_mtp1207.py`), for Phase N Qwen3.6's file (checked by
the sha256 Phase N's section gives) and for D1's draft-model setting its
drafter (`bench/fetch_drafter.sh`). The prompt inputs: for Phases H, I, M, K,
N, P, Q, R, S and V the three sources of Phase H's prompts
(`bench/h_prompts.py fetch`), and for Phases G and J the books unpacked as
above and the packages `bench/g_prompts.py check` imports (numpy, PyYAML and
jinja2). Tools and host: `fincore` (L2), `stress-ng` (L3), GNU `/usr/bin/time`
(B, L2 and L3), a directory `~/dev/qwen3.6-speculative-decoding-rtx3090/` for
the lock file of L1 to L3, A and B, an RTX 3090 with the NVIDIA driver, at
420 W with +100 MHz graphics and +800 MT/s memory offsets when a driver starts
(the driver zeroes them itself for G, H, M, I, J, K, N, P, Q, R, S and V;
those of L1 to L3 check the power limit and not the offsets), passwordless
`sudo`, an X server on display :0 for `nvidia-settings`, and a settings file
in the operator's home directory (`bench/run_a.sh` lines 138 and 139 and the
same check in `bench/run_b.sh`, `bench/run_d.sh` and `bench/run_replay.sh`).
Phase T runs on a second host, prepared as [its harness](../bench/T_HARNESS.md)
describes. The drivers' checks, in `bench/run_*.sh`, name the rest. The
verdict line of the last full mutation run, with its commit and date, is kept
in [`tests/MUTATION_RUN.txt`](../tests/MUTATION_RUN.txt).
