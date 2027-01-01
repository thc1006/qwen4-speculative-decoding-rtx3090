"""Where the README's detail stands, and each part's links rewritten for its file.

README.md is the front page, which analysis/front_page.py prints whole. The detail it held is in DOCS: parts
that the results scripts print, and text written by hand around them. A part is keyed "<file>, <name>". A
part of one of DOCS writes its links as from the repository root, as the README did, and place() rewrites
them for the file it stands in; a part of any other file writes its links for that file."""
from __future__ import annotations

import posixpath
import re

PHASES = ("l1", "l2", "l3", "a", "b", "d", "e", "f", "g", "h", "m", "i", "j", "k", "n", "p", "q", "r", "s", "t", "v")
PHASE_FILES = tuple(f"docs/phases/{x}.md" for x in PHASES)
DOCS = ("docs/findings.md", "docs/settings.md", "docs/phases/README.md", *PHASE_FILES, "docs/crashes.md",
        "docs/limitations.md", "docs/upstream.md", "docs/methods.md", "docs/reproduce.md", "docs/host.md",
        "docs/related.md", "docs/ci.md")

# the README's anchors before it was split, and the file each one's text stands in now
ANCHORS = {
    "what-to-run": "docs/settings.md",
    "what-it-found": "docs/findings.md",
    "phases": "docs/phases/README.md",
    **{a: "docs/phases/l1.md" for a in ("phase-l1", "l1-results", "l1-baseline-no-speculation")},
    **{a: "docs/phases/l2.md" for a in ("l2-results", "l2-where-the-n-gram-table-is-read-from")},
    **{a: "docs/phases/l3.md" for a in ("l3-results", "l3-can-other-work-share-the-host")},
    **{a: "docs/phases/a.md" for a in ("phase-a-results", "a-mtp-speculative-decoding-by-draft-depth")},
    **{a: "docs/phases/b.md" for a in ("phase-b-results", "b-decode-by-context-depth-and-kv-cache-type")},
    **{a: "docs/phases/d.md" for a in ("phase-d-results", "d-qwen36s-speculation-conditions-run-on-qwen4")},
    "e-truncating-mtp-drafts-with-p_min": "docs/phases/e.md",
    "f-cuda-graphs-and-truncated-mtp-drafts": "docs/phases/f.md",
    **{a: "docs/phases/g.md" for a in ("phase-g-results", "g-mtp-at-long-context")},
    "h-33778-and-the-draft-depth-on-new-prompts": "docs/phases/h.md",
    "m-the-mtp-head-of-2026-12-07": "docs/phases/m.md",
    "i-mtp-depth-on-responses-of-up-to-2048-tokens": "docs/phases/i.md",
    "j-the-old-file-at-depth-1-against-the-new-file-at-long-context": "docs/phases/j.md",
    "k-the-power-limit-decode-rate-and-board-energy": "docs/phases/k.md",
    "n-qwen4-against-qwen36-on-one-build": "docs/phases/n.md",
    "p-thinking-off-and-requests-in-flight-on-phase-ns-build": "docs/phases/p.md",
    "q-mtp-at-the-files-default-sampling-on-phase-ns-build": "docs/phases/q.md",
    "r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks": "docs/phases/r.md",
    "s-the-draft-depth-on-100-prompts-not-used-to-choose-it": "docs/phases/s.md",
    "t-phase-ss-single-request-conditions-on-a-second-host": "docs/phases/t.md",
    "v-the-draft-depth-with-two-and-four-requests-in-flight": "docs/phases/v.md",
    "the-crashes": "docs/crashes.md",
    "what-these-results-do-not-cover": "docs/limitations.md",
    "upstream-llamacpp": "docs/upstream.md",
    "how-the-measurements-are-made": "docs/methods.md",
    "the-order-of-registrations-and-runs": "docs/methods.md",
    "how-to-recompute": "docs/reproduce.md",
    "host-build-and-weights": "docs/host.md",
    "other-measurements": "docs/related.md",
    "continuous-integration": "docs/ci.md",
    "licence": "README.md",
}

# a markdown link's target, or that of an HTML attribute
LINK = re.compile(r'(\]\()([^()\s]+)(\))|((?:\bhref|\bsrc|\bsrcset)=")([^"\s]+)(")')
SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:")


def retarget(target: str, dest: str) -> str:
    """`target`, a link written from the repository root, as the file `dest` writes it."""
    if SCHEME.match(target):
        return target
    path, mark, fragment = target.partition("#")
    if not path:
        if fragment not in ANCHORS:
            raise SystemExit(f"layout.py: no file holds the anchor #{fragment}")
        path = ANCHORS[fragment]
        if path == dest:
            return "#" + fragment
    return posixpath.relpath(path, posixpath.dirname(dest) or ".") + mark + fragment


def relink(text: str, dest: str) -> str:
    """`text` with every link outside a fenced block retargeted for `dest`."""
    def one(m: re.Match) -> str:
        a, b, c = m.group(1, 2, 3) if m.group(1) else m.group(4, 5, 6)
        return a + retarget(b, dest) + c

    out, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        out.append(line if fenced else LINK.sub(one, line))
    return "\n".join(out)


def place(parts: dict) -> dict:
    """`parts` with each part of one of DOCS relinked for that file."""
    return {name: relink(text, dest) if (dest := name.split(", ", 1)[0]) in DOCS else text
            for name, text in parts.items()}
