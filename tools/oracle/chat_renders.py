#!/usr/bin/env python3
"""libllama's prompt for each (chat template, request), the answer
frink-server's render is held to.

  tools/oracle/chat_renders.py <chat_render> <templates-dir> <out-dir> [--all]

For each template, copies <templates-dir>/<name>.jinja to
<out-dir>/<name>.jinja and writes <out-dir>/<name>/<shape>.prompt with
the bytes llama-server would render, or <shape>.error with llama.cpp's
refusal, and <out-dir>/<name>/supports_thinking with whether llama.cpp
finds the template thinking-capable, which is enable_thinking's
default, and <out-dir>/<name>/reasoning_effort_levels with the
reasoning_effort values it renders distinctly (common/jinja/caps.cpp),
and <out-dir>/<name>/content with what it reads a message's content as:
text, parts, or either. The shapes, and the bos/eos every render uses, are in
crates/frink-server/tests/llama_renders/shapes.json, which frink's side
reads too, so the two cannot drift apart.

Without --all the templates are the ones already in <out-dir>: the
checked-in set (crates/frink-server/tests/llama_renders), regenerated
from the pin by scripts/oracle.sh, which fails if a file moved. With
--all it is every template in <templates-dir>, the census that
`llama_renders::census` reads from FRINK_LLAMA_RENDERS.

A template that prints the date (strftime_now, date_string, datetime)
renders today's, in local time, so the renders run under TZ=UTC and
<out-dir>/rendered_at holds the Unix time they ran at, which frink's
side pins its clock to. The checked-in set refuses such a template: its answer would
move every day.

<chat_render> is built by tools/oracle/llama_build.sh from
tools/oracle/chat_render.cpp.
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

SHAPES = pathlib.Path(__file__).resolve().parents[2] / "crates/frink-server/tests/llama_renders/shapes.json"


def render(binary, template, spec, shape):
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "prompt"
        args = [binary, str(out), spec["bos_token"], spec["eos_token"],
                "--chat-template-file", str(template), *shape["flags"]]
        env = dict(os.environ, TZ="UTC")
        run = subprocess.run(args, input=json.dumps(shape["body"]).encode(), capture_output=True, env=env)
        if run.returncode == 0:
            caps = (pathlib.Path(f"{out}.supports_thinking").read_text(),
                    pathlib.Path(f"{out}.reasoning_effort_levels").read_text(),
                    pathlib.Path(f"{out}.content").read_text())
            return out.read_bytes(), (caps, None)
        lines = [l for l in run.stderr.decode(errors="replace").splitlines() if l.startswith("chat_render:")]
        return None, (None, (lines[-1] if lines else run.stderr.decode(errors="replace").strip()[-400:]) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chat_render")
    ap.add_argument("templates", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    spec = json.loads(SHAPES.read_text())
    if args.all:
        names = sorted(p.stem for p in args.templates.glob("*.jinja"))
    else:
        names = sorted(p.stem for p in args.out.glob("*.jinja"))
    if not names:
        sys.exit(f"no templates to render in {args.templates if args.all else args.out}")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.all:
        (args.out / "rendered_at").write_text(f"{int(time.time())}\n")
    refused = 0
    for name in names:
        source = args.templates / f"{name}.jinja"
        if not source.exists():
            sys.exit(f"{name}.jinja is not in {args.templates}: llama.cpp no longer bundles it")
        dated = [v for v in ("strftime_now", "date_string", "datetime") if v in source.read_text()]
        if not args.all and dated:
            sys.exit(f"{name}.jinja prints today's date ({dated[0]}), so its render cannot be checked in")
        shutil.copyfile(source, args.out / f"{name}.jinja")
        rendered = args.out / name
        if rendered.exists():
            shutil.rmtree(rendered)
        rendered.mkdir()
        template_caps = None
        for shape in spec["shapes"]:
            # A request only some templates are asked, by name.
            if name not in shape.get("templates", [name]):
                continue
            prompt, (caps, error) = render(args.chat_render, source, spec, shape)
            if prompt is not None:
                (rendered / f"{shape['name']}.prompt").write_bytes(prompt)
                if template_caps is not None and caps != template_caps:
                    sys.exit(f"{name}: supports_thinking, reasoning_effort_levels or content differs between requests")
                template_caps = caps
            else:
                refused += 1
                (rendered / f"{shape['name']}.error").write_text(error)
        if template_caps is not None:
            (rendered / "supports_thinking").write_text(template_caps[0])
            (rendered / "reasoning_effort_levels").write_text(template_caps[1])
            (rendered / "content").write_text(template_caps[2])
    print(f"{len(names)} templates x {len(spec['shapes'])} requests rendered by libllama "
          f"into {args.out}, {refused} refused")


if __name__ == "__main__":
    main()
