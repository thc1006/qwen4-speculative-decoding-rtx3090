# Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push and
needs no GPU: the tests start fake servers in place of llama.cpp. Every job
runs on the runner label its `runs-on` names, one Ubuntu release and not the
latest; the label is pinned, and the image under it is GitHub's, updated from
week to week (each job's log names its version). The actions are pinned by
commit. Each job passes or fails with
the exit status of the command that checks: no step ignores a failure, and no
job or step has an `if:` condition. The total job runs only after every
mutation shard has passed, so a failed shard leaves it skipped; the run is then
red, but a skipped job counts as passing, so total alone must not be made a
required check.

- **static**: pyflakes, pinned by version and hash, over `analysis`, `bench`
  and `tests`.
- **unit**: the whole suite through `tests/run_parallel.py`, one test class to
  a process, each in network and PID namespaces of its own, from a full clone,
  since some tests read past commits. The job first runs
  [`.github/runner_setup.sh`](../.github/runner_setup.sh), which refuses to run
  anywhere but on a GitHub-hosted runner, turns off AppArmor's restriction on
  unprivileged user namespaces
  (`kernel.apparmor_restrict_unprivileged_userns`), stops and masks snapd,
  whose squashfs mounts the grading sandbox of `analysis/n_grade.py` cannot
  remount read-only, and makes the namespaces the tests make once, failing if
  it cannot. `tests/run_parallel.py` decides this job's verdict; few mutations
  guard it, those of its refusals and of the skips it writes down.
- **mutation**: `tests/mutate.py` in sixteen shards, one test at a time,
  after the same setup, since the tests of `analysis/n_grade.py` are controls
  of mutations in every shard. `--shard=I/N` takes the mutations whose index in
  the list leaves I when divided by N, so shards 0 to N-1 run every mutation
  once, and `tests/test_ci.py` checks that the workflow lists every shard of
  the N it divides by. A runner has no model files, llama.cpp clone or sibling
  repository, and the tests that read them are skipped there: with
  `--unchecked-if-skipped` a mutation whose test is skipped whole, with its
  defect in and without, is listed as UNCHECKED, and each shard's last line
  counts those apart from the problems. Only the full run on the bench host
  checks them.
- **total**: once every shard has passed, their last lines must be shards 0
  to N-1 of one N, their counts adding up to the whole list's length, and
  their UNCHECKED to the list below.

What a runner cannot check is named in
[`tests/ci_expected.json`](../tests/ci_expected.json): the 18 tests the unit job
skips, each by id with its reason, and the 14 mutations the mutation job lists
as UNCHECKED. Sixteen of those tests run only on the bench host, where the
model files, the llama.cpp clone and the build's tree, the cached GSM8K source
(`bench/h_build/sources/gsm8k_test.jsonl`), and the qwen3.6 and Qwen3.8
repositories are. One needs eleven CPUs, since it pins the Phase Q probe's
client to CPUs 8 to 10 and a runner has four, so it and its mutation QP42 are
skipped there. The last checks how a kernel answers `pidfd_open` for a session
leader that died while its session lives on: the bench host's gives EINVAL, a
runner's ESRCH, so on a runner that test and its mutation BD27 are skipped.
`tests/ci_expected.py` holds each run to the list, so a skip or an UNCHECKED
more or fewer fails the job.
