"""Where the text that README.md held before the front page was printed whole now stands: the documents
analysis/layout.py lists. The result scripts print their parts into them. What no script prints is written by
hand, and it is frozen here, in one place."""
from __future__ import annotations

import functools
import posixpath
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import layout as LY  # noqa: E402

FRONT = "README.md"
DOCS = LY.DOCS
H_MORE = "docs/phases/h.md"
XID = "docs/xid_findings.md"
# sha256 of the hand-written text (`hand_text`): every document with its printed parts taken out, and the front
# page's licence section. It replaces README_OUTSIDE_SHA, which froze the same words while they stood in
# README.md.
HAND_SHA = "c690fa44bd16cf8e0a97e204d18e5e675aae746bf9159d56e6c35b6865dd6720"
# sha256 of docs/xid_findings.md with its printed parts taken out. It takes in the two line ends that Phase R's
# printed paragraph left behind when it was added: without them the text gives the digest frozen before it,
# 3a768a40d7c926b83114b6eea1a14e175212589987c5228b0d1c24eb7dbe171b.
XID_SHA = "ccf4f995df48bb54f4aae58ef3f75d1a5a41d17ecbb6a5e7b4acc800dd785ce2"


def read(name: str) -> str:
    return (ROOT / name).read_bytes().decode("utf-8")


def framed(name: str) -> str:
    """The document with a blank line before and after it, so that a paragraph at either end of it stands
    between blank lines as the others do."""
    return "\n\n" + read(name) + "\n"


def everywhere() -> str:
    """The front page and every document, one after another."""
    return "".join(framed(n) for n in (FRONT, *DOCS))


def as_written(text: str, dest: str) -> str:
    """A document's text with its link targets as the scripts write them, from the repository's root and,
    for a heading the README had, the anchor alone: what analysis/layout.py's relink started from, for the
    checks of line width."""
    def back(m):
        lead, target, close = m.group(1, 2, 3) if m.group(1) else m.group(4, 5, 6)
        if "://" not in target:
            path, sep, frag = target.partition("#")
            full = posixpath.normpath(posixpath.join(posixpath.dirname(dest), path)) if path else dest
            target = "#" + frag if frag and LY.ANCHORS.get(frag) == full else full + sep + frag
        return lead + target + close
    return LY.LINK.sub(back, text)


def docs_and_licence() -> str:
    """Every document and the front page's licence section: all the text but what analysis/front_page.py
    prints about the results."""
    front = read(FRONT)
    return "".join(framed(n) for n in DOCS) + front[front.index("\n## Licence\n"):]


def h_more_paragraph() -> str:
    """The paragraph analysis/h_more.py prints, as its committed description holds it
    (tests/test_h_predictions.py holds the two together), its link written from Phase H's page."""
    text = read("analysis/h_more_h1_20261209_021336.md")
    return LY.relink(text.split("## Text for README.md, Phase H section")[1].strip("\n"), H_MORE)


@functools.cache
def printed() -> tuple:
    """(document, text) for every part a script prints into a document or into docs/xid_findings.md."""
    import disclosures as DS
    import i_results as IR
    import j_results as JRS
    import k_results as KRS
    import m_results as MR
    import n_results as NRS
    import p_results as PRS
    import q_results as QR
    import r_results as RRS
    import summary as SUM

    run = ROOT / "results"
    out = []
    for parts in (DS.texts(), MR.texts(run / "m1_20261210_164550"), IR.texts(run / "i1_20261212_075103"),
                  JRS.texts(run / "j1_20261213_055404"), KRS.texts(run / "k1_20261214_155230"),
                  NRS.texts(run / "n1_20261216_103002"), PRS.printed(run / "p1_20261218_092059"),
                  QR.texts(run / "q1_20261224_162816"), RRS.texts(), SUM.texts()):
        for key, block in parts.items():
            dest = key.split(", ", 1)[0]
            if dest in DOCS or dest == XID:
                out.append((dest, block))
    out.append((H_MORE, h_more_paragraph()))
    return tuple(out)


def outside(name: str, parts: tuple) -> str:
    """A document with every part a script prints into it taken out."""
    text = "\n" + read(name)
    for dest, block in parts:
        if dest == name:
            text = text.replace("\n" + block + "\n", "\n\n")
    return text[1:]


def hand_text(parts: tuple | None = None) -> str:
    """Everything no script prints: the documents outside their printed parts, then the front page's licence
    section, which analysis/front_page.py holds as written."""
    parts = printed() if parts is None else parts
    front = read(FRONT)
    # each file's text under its name, so that a sentence moved to another file is seen; written with " > ", not
    # "/", so that no name reads as a link to a phase's page
    return ("".join(f"<!-- {n.replace('/', ' > ')} -->\n{outside(n, parts)}" for n in DOCS)
            + front[front.index("\n## Licence\n"):])
