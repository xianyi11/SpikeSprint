#!/usr/bin/env python3
"""Extract S7.4/S7.5 SASS instruction counts and kernel resources."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from torch_extension.native_bgemm import load_native_extension


CUOBJDUMP = Path("/usr/local/cuda/bin/cuobjdump")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def signature(kind: str, s75: bool) -> list[str]:
    tail = [
        "false",  # S8 segment pack
        "false",  # S8.1 K64 flags
        "false",  # K256 zero skip
        "false",  # S8 row-slab pack
        "0",      # activation mode
        "false",  # S9 FC1 schedule
        "64",     # CTA columns
        "true",   # S9 rollback template default
        "false",  # S9 next-FC1 rollback
        "false",  # S9 deferred state commit
        "false",  # S9 lazy retained commit
        "false",  # S8.3 row-slab pack
    ]
    if kind == "qkv_projection":
        prefix = [
            "4", "0", "32", "false", "false", "false", "false",
            "true", "true", "0", "true", "2", "true",
        ]
        suffix = ["true", "false", "false", str(s75).lower()]
    elif kind == "fc2_candidate":
        prefix = [
            "4", "0", "32", "false", "false", "false", "false",
            "true", "false", "0", "true", "6", "true",
        ]
        suffix = ["false", "false", "false", str(s75).lower()]
    elif kind in {"fc1_init", "fc1_steady"}:
        state_mode = "1" if kind == "fc1_init" else "0"
        prefix = [
            "4", "0", "32", "true", "false", "true", "true",
            "false", "false", state_mode, "true", "2", "false",
        ]
        suffix = ["true", "false", "false", str(s75).lower()]
    else:
        raise ValueError(f"unknown kernel kind {kind!r}")
    return prefix + tail + suffix


def main() -> None:
    args = parse_args()
    if not CUOBJDUMP.is_file():
        raise FileNotFoundError(CUOBJDUMP)
    extension = args.extension
    if extension is None:
        extension = Path(load_native_extension().__file__)
    if not extension.is_file():
        raise FileNotFoundError(extension)

    resource_text = subprocess.check_output(
        [str(CUOBJDUMP), "--dump-resource-usage", str(extension)],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    names = re.findall(r"^ Function (\S+):$", resource_text, re.MULTILINE)
    demangled = subprocess.run(
        ["c++filt"],
        input="\n".join(names),
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    template_args = {}
    for name, demangled_name in zip(names, demangled):
        match = re.search(
            r"wna2_fused_linear_kernel<([^>]*)>", demangled_name
        )
        if match is not None:
            template_args[name] = [
                value.strip() for value in match.group(1).split(",")
            ]

    sass_text = subprocess.check_output(
        [str(CUOBJDUMP), "--dump-sass", str(extension)],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    parts = re.split(r"\n\s*Function : (\S+)\n", sass_text)
    sass_bodies = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}

    kernels = {}
    for kind in ("qkv_projection", "fc2_candidate", "fc1_init", "fc1_steady"):
        kernels[kind] = {}
        for variant, s75 in (("S7.4", False), ("S7.5", True)):
            expected = signature(kind, s75)
            matches = [
                name for name, values in template_args.items()
                if values == expected
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"expected one {kind} {variant} specialization, got {len(matches)}"
                )
            name = matches[0]
            resource_match = re.search(
                rf" Function {re.escape(name)}:\n"
                r"  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
                resource_text,
            )
            if resource_match is None:
                raise RuntimeError(f"missing resources for {name}")
            body = sass_bodies[name]
            kernels[kind][variant] = {
                "registers_per_thread": int(resource_match.group(1)),
                "stack_bytes_per_thread": int(resource_match.group(2)),
                "static_shared_bytes": int(resource_match.group(3)),
                "local_bytes_per_thread": int(resource_match.group(4)),
                "sass_instructions": len(
                    re.findall(r"/\*[0-9a-f]+\*/", body)
                ),
                "lds_128": body.count("LDS.128"),
                "lds_64": body.count("LDS.64"),
                "bmma": body.count("BMMA"),
            }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_cuobjdump_resource_and_sass_audit",
        "extension": str(extension.resolve()),
        "cuobjdump": str(CUOBJDUMP),
        "kernels": kernels,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for kind, variants in kernels.items():
        print(
            kind,
            " ".join(
                f"{variant}: reg={row['registers_per_thread']} "
                f"LDS.128={row['lds_128']} BMMA={row['bmma']}"
                for variant, row in variants.items()
            ),
        )


if __name__ == "__main__":
    main()
