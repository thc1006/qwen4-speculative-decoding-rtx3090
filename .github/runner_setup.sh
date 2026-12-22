#!/bin/bash
# The runner as the tests need it; run by the unit and mutation jobs of
# .github/workflows/ci.yml before any test.
set -euo pipefail

# tests/run_parallel.py runs each test class under unshare --map-current-user,
# and analysis/n_grade.py grades each program under unshare -r -n -m -p -i.
# Ubuntu 24.04 lets AppArmor take every capability from an unprivileged user
# namespace (kernel.apparmor_restrict_unprivileged_userns=1), and then neither
# can bring a loopback up or mount anything.
f=/proc/sys/kernel/apparmor_restrict_unprivileged_userns
if [ -e "$f" ]; then
  echo "before: $(cat "$f")"
  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
else
  echo "$f does not exist"
fi

# analysis/n_grade.py's sandbox remounts every mount read-only, and a snap's
# squashfs mount cannot be remounted from a user namespace, so the sandbox
# fails its setup. The image has no snap installed, but one was mounted
# (/snap/core22) partway through a run: snapd and the socket that installs lxd
# on demand are stopped and masked, and no squashfs mount may be left.
sudo systemctl disable --now snapd.socket snapd.service lxd-installer.socket
sudo systemctl mask snapd.socket snapd.service lxd-installer.socket
awk '$9 == "squashfs" {print $5}' /proc/self/mountinfo | while read -r m; do
  sudo umount "$m"
done
left=$(awk '$9 == "squashfs" {print $5}' /proc/self/mountinfo)
if [ -n "$left" ]; then
  echo "squashfs mounts left: $left" >&2
  exit 1
fi

unshare --version
nproc
