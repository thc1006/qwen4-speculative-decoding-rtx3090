"""bench/fetch_mtp1207.py: Phase M's new file built from the old one.

A small GGUF v3 file stands for the old first file and a copy differing only in
its blk.40 bytes for the new revision's; a registration section states their
values in the sentences of PREREGISTRATION.md's Phase M section, and the HTTP
Range requests are answered from the new copy in memory, so nothing touches the
network. One test reads the real section.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import fetch_mtp1207 as FM  # noqa: E402

NAME = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
NAME2 = "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
OLD_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
REV = "1234567890abcdef1234567890abcdef12345678"

# The sentences of Phase M's section that the script reads, with the values as fields
# and the line breaks where the registration has them.
SECTION = """\
## Phase M: the MTP head of 2026-12-07 against the earlier one

**Why.** On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP
layer, and unsloth published new GGUF files: commit
{rev} of `{repo}`
changed the first of UD-IQ4_XS's two files and left the second as it was.

**The two files.** The old file is the registered one: revision
{old_rev},
`models/UD-IQ4_XS/{name}`, {old_size}
bytes, sha256
{old_sha}, with its
second file, {size2} bytes, sha256
{sha2}. The new file
is revision {rev}'s first file,
`models/UD-IQ4_XS-mtp1207/{name}`, sha256
`{new_sha}`,
{new_size} bytes. Hugging Face's listing gives that revision's second file
the same size and sha256 as the old revision's, {size2} bytes, sha256
{sha2}, and the new
directory holds it as a hard link to the old one, one inode.

The new file was not downloaded whole. It was built here from the old one: the
bytes [{lo}, {hi}), which hold the {n_mtp} tensors of `blk.40`, the
MTP layer, and no other tensor, were replaced by the same range fetched at
{short_rev}. The header, bytes [0,
{data_start}), is the same at both revisions.

**What the harness must do.**

- add a script that builds the new file from the old one as
  `analysis/diag/mtp_verify.py` did, fetching only the MTP layer's bytes at
  {rev}, and refuses unless the header
  bytes are the same;
"""

# A section on either side, stating other values in the same sentences: the cut must leave them out.
AROUND = """\
# Registration

## Phase L: before

The new file is revision {rev}'s first file,
`models/UD-IQ4_XS-mtp1207/{name}`, sha256 `{sha}`, 1 bytes.

"""
AFTER = """
## Phase N: after

fetching only the MTP layer's bytes at {rev}, and refuses unless the header
"""

REAL = {
    "repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "rev": "9bf175881f7277a5721b020e78d42b0983b07cb1",
    "old_path": "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "old_size": 20516282464,
    "old_sha": "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
    "new_path": "models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "new_size": 20516282464,
    "new_sha": "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
    "shard2_size": 11520258240,
    "shard2_sha": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "lo": 19155584096,
    "hi": 19749470304,
    "n_mtp": 30,
    "data_start": 11006560,
}


def gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf(tensors: list[tuple[str, int]], arch: str = "qwen4", seed: int = 1) -> tuple[bytes, dict]:
    """A GGUF v3 file whose tensors lie in the listed order; {name: absolute offset}.

    The tensor infos are written in another order than the data, so the reader must sort."""
    rnd = random.Random(seed)
    kv = [
        gstr("general.architecture") + struct.pack("<I", 8) + gstr(arch),
        gstr("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32),
        gstr("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 3)
        + gstr("a") + gstr("bc") + gstr("def"),
        gstr("qwen4.block_count") + struct.pack("<I", 4) + struct.pack("<I", 41),
        gstr("qwen4.rope.freq_base") + struct.pack("<I", 6) + struct.pack("<f", 1e6),
        gstr("general.flag") + struct.pack("<I", 7) + struct.pack("<?", True),
        gstr("general.ids") + struct.pack("<I", 9) + struct.pack("<IQ", 5, 2) + struct.pack("<ii", -1, 7),
        gstr("general.big") + struct.pack("<I", 10) + struct.pack("<Q", 1 << 40),
    ]
    rel, off = {}, 0
    for name, size in tensors:
        rel[name] = off
        off += -(-size // 32) * 32
    end = off
    infos = []
    for name, size in sorted(tensors, key=lambda t: t[0]):
        infos.append(gstr(name) + struct.pack("<I", 2) + struct.pack("<QQ", size // 4, 1)
                     + struct.pack("<I", 0) + struct.pack("<Q", rel[name]))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + b"".join(infos)
    data_start = -(-len(head) // 32) * 32
    data = bytearray(rnd.randbytes(end))
    return head + bytes(data_start - len(head)) + bytes(data), {n: data_start + o for n, o in rel.items()}


LAYOUT = [("token_embd.weight", 400), ("blk.0.attn_q.weight", 96), ("blk.39.ffn_up.weight", 200),
          ("blk.40.attn_q.weight", 132), ("blk.40.ffn_down_exps.weight", 256), ("blk.40.nextn.enorm.weight", 40),
          ("output.weight", 300), ("output_norm.weight", 16)]
# another tensor between blk.40's
INTERLOPER = [("token_embd.weight", 400), ("blk.40.attn_q.weight", 132), ("blk.39.ffn_up.weight", 200),
              ("blk.40.ffn_down_exps.weight", 256), ("blk.40.nextn.enorm.weight", 40), ("output.weight", 300)]
# blk.40 last in the file
AT_END = [("token_embd.weight", 400), ("output.weight", 300), ("blk.40.attn_q.weight", 132),
          ("blk.40.nextn.enorm.weight", 44)]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def commas(n: int) -> str:
    return f"{n:,}"


class Fixture:
    """Old files on disk, the new revision's first file in memory, and a registration."""

    def __init__(self, test: unittest.TestCase, layout=LAYOUT):
        self.tmp = Path(tempfile.mkdtemp(prefix="m_build_"))
        test.addCleanup(shutil.rmtree, self.tmp, True)
        self.models = self.tmp / "models"
        self.old_dir = self.models / "UD-IQ4_XS"
        self.new_dir = self.models / "UD-IQ4_XS-mtp1207"
        self.old_dir.mkdir(parents=True)
        self.old_bytes, offs = gguf(layout)
        mtp = sorted(o for n, o in offs.items() if n.startswith("blk.40."))
        after = [o for n, o in offs.items() if not n.startswith("blk.40.") and o > mtp[-1]]
        self.lo, self.hi = mtp[0], (min(after) if after else len(self.old_bytes))
        self.n_mtp = len(mtp)
        self.data_start = min(offs.values())
        rnd = random.Random(7)
        new = bytearray(self.old_bytes)
        new[self.lo:self.hi] = rnd.randbytes(self.hi - self.lo)
        self.remote = bytes(new)
        self.expected = self.remote
        self.old = self.old_dir / NAME
        self.old.write_bytes(self.old_bytes)
        self.shard2_bytes = random.Random(3).randbytes(777)
        (self.old_dir / NAME2).write_bytes(self.shard2_bytes)
        self.fields = {
            "rev": REV, "repo": REPO, "old_rev": OLD_REV, "name": NAME, "short_rev": REV[:8],
            "old_size": commas(len(self.old_bytes)), "old_sha": sha(self.old_bytes),
            "new_size": commas(len(self.old_bytes)), "new_sha": sha(self.expected),
            "size2": commas(len(self.shard2_bytes)), "sha2": sha(self.shard2_bytes),
            "lo": self.lo, "hi": self.hi, "n_mtp": self.n_mtp, "data_start": self.data_start,
        }
        self.section_text = None
        self.calls = []

    def section(self) -> str:
        return self.section_text if self.section_text is not None else SECTION.format(**self.fields)

    def write_registration(self) -> Path:
        p = self.tmp / "PREREGISTRATION.md"
        p.write_text(AROUND.format(rev="f" * 40, name=NAME, sha="e" * 64) + self.section()
                     + AFTER.format(rev="d" * 40))
        return p

    def opener(self, url, start, end, status=206, body=None):
        self.calls.append((url, start, end))
        data = self.remote[start:end] if body is None else body(start, end)

        @contextlib.contextmanager
        def resp():
            r = io.BytesIO(data)
            r.status = status
            yield r
        return resp()

    def run(self, opener=None) -> tuple[int, str, str]:
        reg = self.write_registration()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = FM.main(["--old", str(self.old), "--new-dir", str(self.new_dir), "--registration", str(reg)],
                         opener=opener or self.opener)
        return rc, out.getvalue(), err.getvalue()

    def new_dir_files(self) -> list[str]:
        return sorted(os.listdir(self.new_dir)) if self.new_dir.exists() else []


class TheBuild(unittest.TestCase):
    def test_a_clean_build_gives_the_registered_file_the_link_and_the_check_files(self):
        fx = Fixture(self)
        rc, out, err = fx.run()
        self.assertEqual((rc, err), (0, ""), out + err)
        new1, new2 = fx.new_dir / NAME, fx.new_dir / NAME2
        self.assertEqual(sha(new1.read_bytes()), fx.fields["new_sha"])
        self.assertEqual(new1.read_bytes(), fx.old_bytes[:fx.lo] + fx.remote[fx.lo:fx.hi] + fx.old_bytes[fx.hi:])
        s_old, s_new = os.stat(fx.old_dir / NAME2), os.stat(new2)
        self.assertEqual((s_new.st_dev, s_new.st_ino), (s_old.st_dev, s_old.st_ino))
        self.assertEqual(s_old.st_nlink, 2)
        self.assertEqual((fx.new_dir / (NAME + ".sha256ok")).read_text(),
                         f"{fx.fields['new_sha']}  UD-IQ4_XS-mtp1207/{NAME}\n")
        self.assertEqual((fx.new_dir / (NAME2 + ".sha256ok")).read_text(),
                         f"{fx.fields['sha2']}  UD-IQ4_XS-mtp1207/{NAME2}\n")
        self.assertEqual(fx.new_dir_files(), sorted([NAME, NAME2, NAME + ".sha256ok", NAME2 + ".sha256ok"]))
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/UD-IQ4_XS/{NAME}"
        self.assertEqual(fx.calls, [(url, 0, fx.data_start), (url, fx.lo, fx.hi)])
        self.assertIn("sha256 of " + NAME, out)
        self.assertRegex(out, r"sha256 of .* bytes in [0-9.]+ s")

    def test_the_old_files_are_unchanged_bytes_and_mtime(self):
        fx = Fixture(self)
        before = [(p.read_bytes(), os.stat(p).st_mtime_ns) for p in (fx.old, fx.old_dir / NAME2)]
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, out + err)
        after = [(p.read_bytes(), os.stat(p).st_mtime_ns) for p in (fx.old, fx.old_dir / NAME2)]
        self.assertEqual(after, before)

    def test_old_files_that_cannot_be_written_are_read_and_left_as_they_were(self):
        # read-only, as the registered files are kept: any open for writing would fail
        fx = Fixture(self)
        for f in (fx.old, fx.old_dir / NAME2):
            os.chmod(f, 0o444)
        self.addCleanup(lambda: [os.chmod(f, 0o644) for f in (fx.old, fx.old_dir / NAME2)])
        rc, out, err = fx.run()
        self.assertEqual((rc, err), (0, ""), out + err)
        self.assertEqual(sha((fx.new_dir / NAME).read_bytes()), fx.fields["new_sha"])
        self.assertEqual(fx.old.read_bytes(), fx.old_bytes)

    def test_too_little_free_space_is_refused_before_anything_is_written(self):
        fx = Fixture(self)
        real = shutil.disk_usage

        def small(path):
            u = real(path)
            return u._replace(free=len(fx.old_bytes) - 1)
        with mock.patch.object(FM.shutil, "disk_usage", side_effect=small):
            rc, out, err = fx.run()
        self.assertNotEqual(rc, 0)
        self.assertIn(f"has {len(fx.old_bytes) - 1} bytes free, the new file needs {len(fx.old_bytes)}", err)
        self.assertNotIn(NAME, fx.new_dir_files())
        self.assertEqual([x for x in fx.new_dir_files() if x.endswith(".part")], [])

    def test_free_space_of_exactly_the_new_files_size_is_enough(self):
        fx = Fixture(self)
        real = shutil.disk_usage
        with mock.patch.object(FM.shutil, "disk_usage",
                               side_effect=lambda path: real(path)._replace(free=len(fx.old_bytes))):
            rc, out, err = fx.run()
        self.assertEqual((rc, err), (0, ""), out + err)
        self.assertEqual(sha((fx.new_dir / NAME).read_bytes()), fx.fields["new_sha"])

    def test_blk40_last_in_the_file_runs_to_its_end(self):
        fx = Fixture(self, AT_END)
        self.assertEqual(fx.hi, len(fx.old_bytes))
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(sha((fx.new_dir / NAME).read_bytes()), fx.fields["new_sha"])

    def test_a_rerun_fetches_nothing_and_replaces_nothing(self):
        fx = Fixture(self)
        self.assertEqual(fx.run()[0], 0)
        ino = os.stat(fx.new_dir / NAME).st_ino
        fx.calls.clear()
        rc, out, err = fx.run()
        self.assertEqual((rc, err), (0, ""), out + err)
        self.assertEqual(fx.calls, [])
        self.assertEqual(os.stat(fx.new_dir / NAME).st_ino, ino)
        self.assertEqual(os.stat(fx.old_dir / NAME2).st_nlink, 2)

    def test_a_different_new_file_in_place_is_refused_and_kept(self):
        fx = Fixture(self)
        fx.new_dir.mkdir()
        (fx.new_dir / NAME).write_bytes(b"something else")
        rc, out, err = fx.run()
        self.assertEqual(rc, 2)
        self.assertRegex(err, r"^REFUSED: .*exists with sha256")
        self.assertEqual((fx.new_dir / NAME).read_bytes(), b"something else")
        self.assertEqual(fx.calls, [])


class TheHeader(unittest.TestCase):
    def test_a_header_differing_in_one_byte_is_refused(self):
        fx = Fixture(self)
        remote = bytearray(fx.remote)
        i = fx.remote.index(b"qwen4")
        remote[i] = ord("Q")
        fx.remote = bytes(remote)
        # the bytes the build would make are the registered ones: only the header check stands
        self.assertEqual(sha(fx.old_bytes[:fx.lo] + fx.remote[fx.lo:fx.hi] + fx.old_bytes[fx.hi:]),
                         fx.fields["new_sha"])
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: the header at [0-9a-f]{40} differs from the old file's at byte %d\n$" % i)
        self.assertEqual(fx.new_dir_files(), [])


class TheRange(unittest.TestCase):
    def test_another_tensor_inside_the_blk40_run_is_refused(self):
        fx = Fixture(self, INTERLOPER)
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: tensors other than blk\.40's start inside .*: blk\.39\.ffn_up\.weight\n$")
        self.assertEqual(fx.calls, [])
        self.assertEqual(fx.new_dir_files(), [])

    def test_the_range_is_not_the_registered_one_refused(self):
        fx = Fixture(self)
        fx.fields["hi"] = fx.hi + 32
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: the blk\.40 range is \[")

    def test_another_tensor_count_is_refused(self):
        fx = Fixture(self)
        fx.fields["n_mtp"] = fx.n_mtp + 1
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: the range holds 3 blk\.40 tensors")

    def test_another_header_length_is_refused(self):
        fx = Fixture(self)
        fx.fields["data_start"] = fx.data_start + 32
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: the header is \[0, ")


class TheBuiltSha(unittest.TestCase):
    def test_a_fetched_range_of_another_sha_is_refused_and_leaves_no_file(self):
        fx = Fixture(self)
        remote = bytearray(fx.remote)
        remote[fx.lo + 5] ^= 0xFF
        fx.remote = bytes(remote)
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: the built file has sha256 [0-9a-f]{64}, not the registered")
        self.assertEqual(fx.new_dir_files(), [])


class TheOldFile(unittest.TestCase):
    def test_an_old_file_of_another_sha_is_refused(self):
        fx = Fixture(self)
        # changed inside the range, which the build replaces: only the old file's check stands
        old = bytearray(fx.old_bytes)
        old[fx.lo + 3] ^= 0xFF
        fx.old.write_bytes(bytes(old))
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: .* has sha256 [0-9a-f]{64}, the registered old file")
        self.assertEqual(fx.calls, [])
        self.assertEqual(fx.new_dir_files(), [])

    def test_an_old_file_of_another_size_is_refused_from_the_command_line(self):
        fx = Fixture(self)
        fx.old.write_bytes(fx.old_bytes + b"x")
        reg = fx.write_registration()
        p = subprocess.run([sys.executable, str(ROOT / "bench" / "fetch_mtp1207.py"), "--old", str(fx.old),
                            "--new-dir", str(fx.new_dir), "--registration", str(reg)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertRegex(p.stderr, r"^REFUSED: .* is %d bytes, the registered old file %d\n$"
                         % (len(fx.old_bytes) + 1, len(fx.old_bytes)))


class TheSecondFile(unittest.TestCase):
    def test_a_second_file_of_another_sha_is_refused(self):
        fx = Fixture(self)
        other = bytearray(fx.shard2_bytes)
        other[10] ^= 0xFF
        (fx.old_dir / NAME2).write_bytes(bytes(other))
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: .* has sha256 [0-9a-f]{64}, the registered second file")
        self.assertEqual(fx.new_dir_files(), [])

    def test_a_different_file_at_the_link_path_is_refused(self):
        fx = Fixture(self)
        fx.new_dir.mkdir()
        (fx.new_dir / NAME2).write_bytes(fx.shard2_bytes)  # same bytes, another inode
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: .* exists and is not .* \(another inode\)")
        self.assertEqual(fx.new_dir_files(), [NAME2])
        self.assertEqual(fx.calls, [])


class TheFetch(unittest.TestCase):
    def test_a_short_body_is_refused(self):
        fx = Fixture(self)
        rc, out, err = fx.run(lambda u, a, b: fx.opener(u, a, b, body=lambda s, e: fx.remote[s:e - 1]))
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: bytes \[0, %d\) of .*: expected %d bytes, got %d\n$"
                         % (fx.data_start, fx.data_start, fx.data_start - 1))
        self.assertEqual(fx.new_dir_files(), [])

    def test_a_short_range_body_is_refused(self):
        fx = Fixture(self)
        rc, out, err = fx.run(lambda u, a, b: fx.opener(u, a, b, body=lambda s, e: fx.remote[s:e - (s > 0)]))
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: bytes \[%d, %d\) of .*: expected %d bytes, got %d\n$"
                         % (fx.lo, fx.hi, fx.hi - fx.lo, fx.hi - fx.lo - 1))
        self.assertEqual(fx.new_dir_files(), [])

    def test_a_long_body_is_refused(self):
        fx = Fixture(self)
        rc, out, err = fx.run(lambda u, a, b: fx.opener(u, a, b, body=lambda s, e: fx.remote[s:e + 1]))
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: bytes \[0, %d\) of .*: expected %d bytes, got more\n$"
                         % (fx.data_start, fx.data_start))

    def test_a_range_not_served_is_refused(self):
        fx = Fixture(self)
        rc, out, err = fx.run(lambda u, a, b: fx.opener(u, a, b, status=200))
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: bytes \[0, %d\) of .*: HTTP 200, not 206" % fx.data_start)


class TheRegistration(unittest.TestCase):
    def test_the_real_section_gives_the_registered_values(self):
        got = FM.registered((ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))
        self.assertEqual(got, REAL)

    def test_the_fixture_section_is_read_as_written(self):
        fx = Fixture(self)
        got = FM.registered(fx.write_registration().read_text())
        self.assertEqual((got["rev"], got["new_sha"], got["lo"], got["hi"], got["old_size"]),
                         (REV, fx.fields["new_sha"], fx.lo, fx.hi, len(fx.old_bytes)))

    def test_a_value_stated_twice_is_refused(self):
        sentence = ("Hugging Face's listing gives that revision's second file the same size and sha256 as the "
                    "old revision's, {size2} bytes, sha256 {sha2}, and the new directory holds it as a hard link "
                    "to the old one.\n")
        fx = Fixture(self)
        fx.section_text = SECTION.format(**fx.fields) + "\n" + sentence.format(**fx.fields)
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: Phase M's section states the second file's size and sha256 at the new "
                         r"revision 2 times in the form read, not once\n$")
        self.assertEqual(fx.calls, [])

    def test_a_value_not_stated_is_refused(self):
        fx = Fixture(self)
        text = SECTION.format(**fx.fields)
        fx.section_text = text.replace(f"`{fx.fields['new_sha']}`", fx.fields["new_sha"])
        self.assertNotEqual(fx.section_text, text)
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: Phase M's section states the new file's revision, path, sha256 and size "
                         r"0 times in the form read, not once\n$")

    def test_revisions_that_disagree_are_refused(self):
        fx = Fixture(self)
        text = SECTION.format(**fx.fields)
        fx.section_text = text.replace(f"{REV}, and refuses", f"{'a' * 40}, and refuses")
        self.assertNotEqual(fx.section_text, text)
        rc, out, err = fx.run()
        self.assertEqual(rc, 2, out + err)
        self.assertRegex(err, r"^REFUSED: Phase M's section names three new revisions")


if __name__ == "__main__":
    unittest.main()
