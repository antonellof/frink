#!/usr/bin/env python3
"""Extract the request fields of llama-server's native `/completion` into
crates/frink-server/tests/llama_cpp_native_fields.txt.

Reads `make_llama_cmpl_schema` in `tools/server/server-schema.cpp`: every
field, its other names in the order upstream tries them, and the subfields
of a nested one. What is commented out or under `#if 0` is not a field.

Committed output rather than a parse at test time, because CI's test jobs
have no llama.cpp checkout. `completion::schema_tests` holds every name to
a decision, and the file to the commit in `tools/llama_cpp_pin`.

    P=$(cat tools/llama_cpp_pin)
    python3 scripts/llama_cpp_native_fields.py target/oracle/$P/src --commit $P \
        > crates/frink-server/tests/llama_cpp_native_fields.txt
"""

import argparse
import re
import sys
from pathlib import Path

SOURCE = "tools/server/server-schema.cpp"
TOKEN = re.compile(
    r'(?P<open>new\s+field_\w+(?:<[^>]*>)?\(\s*"(?P<name>[^"]+)")'
    r'|->add_alias\(\s*"(?P<alias>[^"]+)"\s*\)'
    r"|(?P<sub>->add_subfield\()"
)


def live_code(src: str) -> str:
    """`src` without comments and without `#if 0` blocks."""
    src = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda m: m[1] or " ", src, flags=re.S)
    out, dead = [], 0
    for line in src.splitlines():
        directive = line.strip()
        if dead:
            if re.match(r"#\s*if", directive):
                dead += 1
            elif re.match(r"#\s*endif", directive):
                dead -= 1
            elif re.match(r"#\s*(else|elif)", directive) and dead == 1:
                sys.exit(f"an #else under #if 0 in {SOURCE}: read it by hand")
        elif re.match(r"#\s*if\s+0\b", directive):
            dead = 1
        else:
            out.append(line)
    return "\n".join(out)


def fields(src: str) -> list[list[str]]:
    start = src.index("make_llama_cmpl_schema(")
    body = src[start : src.index("return fields;", start)]
    rows: list[list[str]] = []
    parent, nested = "", False
    for m in TOKEN.finditer(body):
        if m["sub"]:
            nested = True
        elif m["name"]:
            parent = parent if nested else m["name"]
            rows.append([f"{parent}.{m['name']}" if nested else m["name"]])
            nested = False
        else:
            rows[-1].append(m["alias"])
    # Every constructor must have been read: a field written another way
    # would be missing without a word.
    made = len(re.findall(r"new\s+field_", body))
    if made != len(rows):
        sys.exit(f"{made} fields are constructed and {len(rows)} were read")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        sys.exit("--commit must be a full SHA")
    rows = fields(live_code((args.tree / SOURCE).read_text()))
    print("# The fields llama-server's native /completion reads, pinned.")
    print("#")
    print(f"# Source: {SOURCE} at {args.commit}")
    print("# Regenerate with scripts/llama_cpp_native_fields.py; the command is in its")
    print("# docstring. Read by crates/frink-server/src/completion/schema_tests.rs.")
    print("#")
    print("# One field per line: its name, then its other names in the order upstream")
    print("# tries them.")
    for row in rows:
        print(",".join(row))


if __name__ == "__main__":
    main()
