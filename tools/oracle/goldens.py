#!/usr/bin/env python3
"""Regenerates every checked-in llama.cpp golden from libllama, in place.

    tools/oracle/goldens.py <work-dir> [--tol T] [--summary FILE]

<work-dir> is what `tools/oracle/llama_build.sh` built (its
`ref_logits`, `llama_logits`, `diffusion_ref`, `dflash_ref`, `eagle3_ref`, `mtp_ref`, `mtmd_embd`, `mtmd_decode` and
`image_rgb`).
`tools/oracle/goldens.tsv` says which dumper invocation answers each
golden. A golden whose fresh answer differs
from the checked-in one by more than `--tol` (max abs) is REWRITTEN,
so `git diff` afterwards is the list of goldens that are not libllama's
current answer. Exit status is 1 only when a dumper could not answer
at all; a rewrite is left for the caller's diff to report.

A `tokenize` golden is libllama's ids of each text of a JSON list, one line a
text: without the special tokens' names read as such, a bar, and with.

A `diffusion` golden is whole runs of llama.cpp's masked-diffusion loop, and
what it draws with: tokens and bits, compared exactly. `diffusion_rows` is the
logits of every row of one pass, or of every n-th. `diffusion_cli` is what
`llama-diffusion-cli` itself prints for each of `DIFFUSION_COMMANDS`.

A `metal` golden is a `decode` or an `--embed` one answered by the same
dumper over a libllama at the pin built with Metal. No CI host has that build, so the
row records the invocation and is skipped here.

Why a tolerance and not bit equality: the checked-in goldens are CI's
answer (the portable, fixed-ISA libllama of tools/oracle/llama_build.sh
on a GitHub ubuntu runner), and the tolerance leaves room for a printed
literal's rounding. The default is a tenth of `GRAPH_TOL` (3e-5), the
line every graph test holds frink to: a golden within it of libllama's
answer cannot move any of those verdicts. Another host's libllama
answers differently in the last bits (up to ~4e-4 here), so a local run
passes a looser `--tol` and never commits its own rewrite.
"""

import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "crates/frink-models/tests")
FIXTURES = os.path.join(TESTS, "fixtures")
MANIFEST = os.path.join(ROOT, "tools/oracle/goldens.tsv")

GRAPH_PROMPT = "3 7 11 19 23 5"


def llama4_long_prompt():
    # `long_prompt()` in tests/llama4_graphs.rs.
    return " ".join(str(3 + (i * 7919 + 13) % 45) for i in range(8200))


def long_prompt():
    # `long_prompt()` in tests/common/engine_golden.rs.
    return " ".join(str(3 + (i * 7919 + 13) % 45) for i in range(230))


def aperiodic_prompt(seed=1, n=230):
    # `aperiodic_prompt()` in tests/common/engine_golden.rs. `long_prompt`
    # repeats after 45 tokens.
    out, x = [], seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2**31
        out.append(str(3 + (x >> 16) % 45))
    return " ".join(out)


def diffusion_runs():
    # Both schedules, every algorithm, greedy and drawn. The first is long
    # enough for ggml's tiled attention, the second cuts its last block off.
    schedules = ["steps=12,length=96,eps=0.001", "steps=12,length=48,block=16"]
    chains = ["top_k=1", "top_k=40,top_p=0.95,temp=0.8"]
    return ";".join(
        f"{s},algorithm={a},{c},seed=1261" for s in schedules for a in range(5) for c in chains
    )


# One of each kind of thing the command does before and after the loop: its
# defaults, a system prompt and an escape, each schedule, a prompt that holds
# special tokens, and the noise.
DIFFUSION_COMMANDS = [
    ["-p", "Say hi", "-ub", "64", "--diffusion-block-length", "16", "--diffusion-steps", "16", "--seed", "7"],
    ["-p", "two\\nlines  here", "-sys", "Be brief", "-ub", "96", "--diffusion-eps", "0.001",
     "--diffusion-steps", "32", "--seed", "9", "--diffusion-algorithm", "1", "--temp", "0.6", "--top-k", "5",
     "--top-p", "0.8"],
    ["-p", "a</s>b<mask>c", "-ub", "48", "--diffusion-eps", "0.1", "--diffusion-steps", "9", "--seed", "3",
     "--diffusion-algorithm", "0", "--top-k", "0", "--top-p", "1"],
    ["-p", "x", "-ub", "512", "--diffusion-eps", "0.001", "--top-k", "1", "--seed", "1"],
    ["-p", "noise", "-ub", "64", "--diffusion-block-length", "64", "--diffusion-steps", "8", "--seed", "5",
     "--diffusion-algorithm", "3", "--diffusion-add-gumbel-noise", "1"],
]


def diffusion_cli(work, model):
    """The answer is what stands after the loop's closing line in its log."""
    told = []
    for args in DIFFUSION_COMMANDS:
        cmd = [os.path.join(work, "diffusion_cli"), "-m", model, "--no-log-prefix", "-t", "1"] + args
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        answer = re.split(r"sampling time per step: [\d.]+ms\n\n", out.stderr)
        if out.returncode != 0 or len(answer) != 2:
            return None, out.stderr.strip().splitlines()[-1:] or [f"exit {out.returncode}"]
        told.append({"args": args, "answer": answer[1].removesuffix("\n")})
    return json.dumps(told, indent=1) + "\n", None


MACROS = {
    "@DIFFUSION_RUNS": diffusion_runs,
    # 47 is the fixtures' mask.
    "@MASKED_24": lambda: GRAPH_PROMPT + " 47" * 18,
    "@APERIODIC1_300": lambda: aperiodic_prompt(1, 300),
    "@GRAPH": lambda: GRAPH_PROMPT,
    "@LLAMA4_LONG": llama4_long_prompt,
    "@LONG": long_prompt,
    "@APERIODIC": aperiodic_prompt,
    # For DeepSeek-V4; goldens.tsv says why, beside the rows.
    "@APERIODIC_8": lambda: aperiodic_prompt(8),
    # Past one ubatch, for the wide Gemma 4 and Gemma 3n files.
    "@APERIODIC1_600": lambda: aperiodic_prompt(1, 600),
    "@APERIODIC2_600": lambda: aperiodic_prompt(2, 600),
    # For minimax_m3_wide, as its script says.
    "@APERIODIC4_600": lambda: aperiodic_prompt(4, 600),
    "@APERIODIC_16": lambda: aperiodic_prompt(16),
    "@APERIODIC_4": lambda: aperiodic_prompt(4),
    # For Metal goldens on which `prompt_margin.py` finds @APERIODIC a tie.
    "@APERIODIC_2": lambda: aperiodic_prompt(2),
    "@APERIODIC_9": lambda: aperiodic_prompt(9),
    # Two ubatches, for inkling2_loop_wide.
    "@APERIODIC3_600": lambda: aperiodic_prompt(3, 600),
    # 1280 cells, past the first step of ggml-metal's tuning table, for metis16_gpu.
    "@APERIODIC1_1100": lambda: aperiodic_prompt(1, 1100),
    # 60 tokens, for mistral_large4_wide.
    "@APERIODIC_60_127": lambda: aperiodic_prompt(127, 60),
}


def expand(arg):
    if arg in MACROS:
        return MACROS[arg]().split()
    if arg.startswith("@"):
        # The dumper would read it as one token, 0.
        sys.exit(f"goldens.tsv names the prompt {arg}, which goldens.py does not define")
    return [arg.replace("$F", FIXTURES)]


def read_manifest():
    rows = []
    with open(MANIFEST) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            words = shlex.split(line)
            rows.append((n, words))
    return rows


def run(work, words):
    """words: <kind> [ENV=V ...] <dumper args...>. Returns stdout."""
    kind, rest = words[0], words[1:]
    env = dict(os.environ)
    while rest and re.match(r"^[A-Z0-9_]+=", rest[0]):
        k, v = rest.pop(0).split("=", 1)
        env[k] = v.replace("$F", FIXTURES)
    args = [a for w in rest for a in expand(w)]
    if kind == "logits" or kind == "decode":
        cmd = [os.path.join(work, "ref_logits")] + args
    elif kind in ("diffusion", "diffusion_rows"):
        cmd = [os.path.join(work, "diffusion_ref")] + args
    elif kind == "diffusion_cli":
        return diffusion_cli(work, *args)
    elif kind == "dflash":
        cmd = [os.path.join(work, "dflash_ref")] + args
    elif kind == "eagle3":
        cmd = [os.path.join(work, "eagle3_ref")] + args
    elif kind == "mtp":
        cmd = [os.path.join(work, "mtp_ref")] + args
    elif kind == "embed":
        cmd = [os.path.join(work, "llama_logits"), "--embed"] + args
    elif kind == "mtmd":
        # libmtmd's image embeddings: <mmproj> <text model> <image.ppm>.
        cmd = [os.path.join(work, "mtmd_embd")] + args
    elif kind == "mtmd_decode":
        # A greedy decode through one or more images:
        # <mmproj> <text model> <image.ppm>... <prompt holding one
        # <__media__> per image>.
        cmd = [os.path.join(work, "mtmd_decode")] + args
    elif kind == "rgb":
        # libmtmd's decoded RGB for one image file (Wuffs), as a binary PPM.
        cmd = [os.path.join(work, "image_rgb")] + args
    else:
        raise SystemExit(f"{MANIFEST}: unknown dumper kind {kind!r}")
    # libllama's log cuts a long token list by bytes, so it may not decode.
    text = {} if kind == "rgb" else {"text": True, "errors": "replace"}
    out = subprocess.run(cmd, env=env, capture_output=True, **text)
    if out.returncode != 0:
        err = out.stderr if isinstance(out.stderr, str) else out.stderr.decode(errors="replace")
        return None, err.strip().splitlines()[-1:] or ["exit %d" % out.returncode]
    return out.stdout, None


def tokenize(work, model, cases):
    """`llama_logits --tokenize` over its FXTK files (tools/llama_logits.c)."""
    with open(cases, encoding="utf-8") as f:
        texts = [t.encode() for t in json.load(f)]
    with tempfile.TemporaryDirectory() as tmp:
        asked, told = os.path.join(tmp, "cases"), os.path.join(tmp, "ids")
        with open(asked, "wb") as f:
            f.write(b"FXTK" + struct.pack("<I", len(texts)))
            for t in texts:
                f.write(struct.pack("<I", len(t)) + t)
        cmd = [os.path.join(work, "llama_logits"), "--tokenize", model, asked, told]
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if out.returncode != 0:
            return None, out.stderr.strip().splitlines()[-1:] or [f"exit {out.returncode}"]
        with open(told, "rb") as f:
            raw = f.read()
    words, at, lines = struct.unpack(f"<{len(raw) // 4 - 1}i", raw[4:]), 4, []
    assert raw[:4] == b"FXTK" and words[0] == 2 and words[3] == len(texts)
    for _ in texts:
        runs = []
        for _ in range(2):
            runs.append(" ".join(map(str, words[at + 1 : at + 1 + words[at]])))
            at += 1 + words[at]
        lines.append(" | ".join(runs).strip() + "\n")
    return "".join(lines), None


def f32_literal(v):
    import numpy as np

    x = np.float32(v)
    a = abs(float(x))
    if a != 0.0 and (a < 1e-4 or a >= 1e16):
        return np.format_float_scientific(x, unique=True, trim="-", exp_digits=1).replace("e+", "e")
    s = np.format_float_positional(x, unique=True, trim="-")
    return s if "." in s else s + ".0"


ARRAY = r"(const {name}: \[f32; (\d+)\] = \[)([^\]]*)(\];)"


def rust_golden(path, name):
    with open(path) as f:
        text = f.read()
    m = re.search(ARRAY.format(name=re.escape(name)), text)
    if not m:
        raise SystemExit(f"{path}: no `const {name}: [f32; N]`")
    values = [float(v) for v in re.findall(r"-?[0-9][0-9.eE+-]*", m.group(3))]
    return text, m, values


def rewrite_rust(path, text, m, fresh):
    body = m.group(3)
    if "\n" in body:
        inner = "\n" + "".join(f"    {f32_literal(v)},\n" for v in fresh)
    else:
        inner = ", ".join(f32_literal(v) for v in fresh)
    with open(path, "w") as f:
        f.write(text[: m.start(3)] + inner + text[m.end(3) :])


def parse_decode(text):
    """The decoded tokens, with the prompt and an image decode's batch
    size, chunk layout and position in front of them, and every logit."""
    tokens, logits, layout = None, [], []
    for line in text.splitlines():
        if line.startswith(("prompt", "n_batch", "chunk", "n_past")):
            layout.append(line)
        elif line.startswith("tokens"):
            tokens = layout + line.split()[1:]
        elif line.startswith("logits"):
            logits.extend(float(v) for v in line.split()[1:])
    return tokens, logits


def parse_rounds(text):
    """`round <r> anchor <a> draft <ids...> scores <f32...>` lines:
    the token ids of every round, and every score."""
    ids, scores = [], []
    for line in text.splitlines():
        if not line.startswith("round"):
            continue
        head, tail = line.split(" scores", 1)
        ids.append(head)
        scores.extend(float(v) for v in tail.split())
    return ids, scores


def diff(a, b):
    """|a - b|, and 0 for two spellings of one f32: a golden padded with
    -FLT_MAX (`apertus` past `vocab_size_out`) prints as `-3.4028235e38`,
    which parses to an f64 3e30 away from libllama's `-3.40282347e38`."""
    import numpy as np

    return 0.0 if np.float32(a) == np.float32(b) else abs(a - b)


def check(work, words, tol):
    """Returns (label, verdict, max_delta, note)."""
    target, kind = words[0], words[1]
    if kind == "numpy":
        return target, "SKIP", None, " ".join(words[2:])
    if kind == "metal":
        return target, "SKIP", None, "libllama's Metal build answers it, which CI does not have"
    if kind == "tokenize":
        out, err = tokenize(work, *(w.replace("$F", FIXTURES) for w in words[2:]))
    else:
        out, err = run(work, words[1:])
    if out is None:
        return target, "FAIL", None, "dumper: " + " ".join(err)
    if kind == "rgb":
        # Bytes, compared exactly: a decoded image has no tolerance.
        path = os.path.join(TESTS, target)
        old = open(path, "rb").read() if os.path.exists(path) else b""
        if old != out:
            with open(path, "wb") as f:
                f.write(out)
            return target, "REWRITTEN", None, "decoded bytes differ"
        return target, "SAME", 0.0, ""
    if kind in ("tokenize", "diffusion", "diffusion_cli"):
        path = os.path.join(TESTS, target)
        old = open(path).read() if os.path.exists(path) else ""
        if old != out:
            with open(path, "w") as f:
                f.write(out)
            return target, "REWRITTEN", None, "the text differs"
        return target, "SAME", 0.0, ""
    if kind in ("dflash", "eagle3", "mtp"):
        path = os.path.join(TESTS, target)
        with open(path) as f:
            old = f.read()
        header = "".join(line + "\n" for line in old.splitlines() if line.startswith("#"))
        t0, s0 = parse_rounds(old)
        t1, s1 = parse_rounds(out)
        delta = max(diff(a, b) for a, b in zip(s0, s1)) if len(s0) == len(s1) else float("inf")
        if t0 != t1 or delta > tol:
            with open(path, "w") as f:
                f.write(header + out)
            return target, "REWRITTEN", delta, "tokens differ" if t0 != t1 else ""
        return target, "SAME", delta, ""
    if kind == "diffusion_rows":
        path = os.path.join(TESTS, target)
        old = open(path).read() if os.path.exists(path) else ""
        t0, t1 = ([[float(v) for v in row.split()] for row in text.splitlines()] for text in (old, out))
        delta = float("inf")
        if [len(r) for r in t0] == [len(r) for r in t1]:
            delta = max(diff(a, b) for r0, r1 in zip(t0, t1) for a, b in zip(r0, r1))
        if any(v != v for row in t1 for v in row):
            return target, "FAIL", None, "libllama gave a NaN"
        if delta > tol:
            with open(path, "w") as f:
                f.write(out)
            return target, "REWRITTEN", delta, ""
        return target, "SAME", delta, ""
    if kind in ("decode", "mtmd_decode"):
        path = os.path.join(TESTS, target)
        with open(path) as f:
            old = f.read()
        t0, l0 = parse_decode(old)
        t1, l1 = parse_decode(out)
        delta = max(diff(a, b) for a, b in zip(l0, l1)) if len(l0) == len(l1) else float("inf")
        if t0 != t1 or delta > tol:
            with open(path, "w") as f:
                f.write(out)
            return target, "REWRITTEN", delta, "tokens differ" if t0 != t1 else ""
        return target, "SAME", delta, ""
    rs, name = target.split(":")
    path = os.path.join(TESTS, rs)
    text, m, old = rust_golden(path, name)
    fresh = [float(v) for v in out.split()]
    if name.endswith("_HEAD"):
        # A golden that pins only the leading values of a longer vector.
        fresh = fresh[: len(old)]
    if len(fresh) != len(old):
        return target, "FAIL", None, f"dumper printed {len(fresh)} values, golden has {len(old)}"
    delta = max(diff(a, b) for a, b in zip(old, fresh))
    if delta > tol:
        rewrite_rust(path, text, m, fresh)
        return target, "REWRITTEN", delta, ""
    return target, "SAME", delta, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--tol", type=float, default=3e-6)
    ap.add_argument("--summary")
    a = ap.parse_args()
    lines = []
    bad = failed = 0
    for _, words in read_manifest():
        label, verdict, delta, note = check(a.work, words, a.tol)
        d = "-" if delta is None else f"{delta:.2e}"
        lines.append(f"| `{label}` | {verdict} | {d} | {note} |")
        bad += verdict in ("REWRITTEN", "FAIL")
        failed += verdict == "FAIL"
        print(f"golden {verdict:9} {d:>9}  {label}  {note}", flush=True)
    if a.summary:
        with open(a.summary, "a") as f:
            f.write(f"### Goldens ({bad} not libllama's answer at tol {a.tol:g})\n\n")
            f.write("| golden | verdict | max abs delta | note |\n|---|---|---|---|\n")
            f.write("\n".join(lines) + "\n\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
