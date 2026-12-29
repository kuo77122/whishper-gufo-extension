"""Adapt the launchlib packager to current aiecc artifact names and BFP memrefs."""

import importlib.util
import re
import sys
from math import prod
from pathlib import Path


def main():
    tool, output, mm, attention = (Path(arg).resolve() for arg in sys.argv[1:])
    spec = importlib.util.spec_from_file_location("launch_package", tool)
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    regular_bytes = launch.memref_bytes

    def bytes_with_bfp(ty):
        match = re.match(r'memref<([\d+x]+)x!aiex\.bfp<"v8bfp16ebs8">(?:[,>])', ty)
        if match:
            return 9 * prod(map(int, match[1].split("x")))
        return regular_bytes(ty)

    launch.memref_bytes = bytes_with_bfp
    find_configure = launch.txn_mlir

    def configure_main(folder):
        original = Path(find_configure(folder))
        text = original.read_text()
        normalized = re.sub(r"(aie\.device\(npu2\)) @(whisper_encoder_attention|attn_seg)\b",
                            r"\1 @main", text, count=1)
        if text == normalized:
            return str(original)
        path = output / "attention_configure_main.mlir"
        path.write_text(normalized)
        return str(path)

    launch.txn_mlir = configure_main
    for name, folder in (("mm", mm), ("attn", attention)):
        project = Path(launch.one("*.prj", "aiecc project folder", str(folder)))
        placed = project / "input_with_addresses.mlir"
        if not placed.exists():
            placed.symlink_to(folder / placed.name)
        for elf in project.glob("elfs_*_core_*_*"):
            tile = re.fullmatch(r"elfs_.+_core_(\d+)_(\d+)", elf.name)
            if tile:
                binary = elf / (elf.name + ".elf")
                if not binary.is_file():
                    raise ValueError(f"missing compiled ELF: {binary}")
                alias = elf.with_name(f"core_{tile[1]}_{tile[2]}.elf")
                if alias.is_symlink() and alias.resolve() != binary:
                    alias.unlink()
                if not alias.exists():
                    alias.symlink_to(binary)
        launch.package(name, str(folder), str(output))


if __name__ == "__main__":
    main()
