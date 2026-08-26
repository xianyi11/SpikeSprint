from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def inspect(root: Path) -> str:
    files = sorted(root.rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"no .h5 files under {root}")
    lines: list[str] = []
    for path in files:
        lines.append(f"FILE {path}")
        with h5py.File(path, "r") as handle:
            def visitor(name, value):
                if isinstance(value, h5py.Dataset):
                    lines.append(
                        f"  {name}: shape={value.shape} dtype={value.dtype}"
                    )
            handle.visititems(visitor)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/robot_collision/h5_schema.txt"),
    )
    args = parser.parse_args()
    report = inspect(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
