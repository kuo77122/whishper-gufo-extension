"""Generate the Gufo BFP graph on four physical columns, preserving its host ABI."""

import runpy
import sys
import tempfile
from pathlib import Path


def main():
    source, output = map(Path, sys.argv[1:])
    path = source.resolve() / "src/platform/npu/kernels/bfpgemm/bfpgemm.py"
    text = path.read_text()
    for before, after in (
        ("COLS, ROWS = 8, 4", "COLS, ROWS = 4, 4"),
        ('from_name("npu2", n_cols=None)', 'from_name("npu2", n_cols=COLS)'),
        ('HERE = os.path.dirname(os.path.abspath(__file__))', f'HERE = {str(path.parent)!r}'),
    ):
        if before not in text:
            raise ValueError(f"expected Gufo v0.45.0 BFP source: {before}")
        text = text.replace(before, after)
    start = text.index("            for k in keys:\n                rtps[k][0]")
    end = text.index("\n\n        rt = Runtime", start)
    # Keep all eight logical W/C planes. Run the upper and lower sets on the
    # same four cores in sequence; the host's jobs and packing remain intact.
    text = text[:start] + '''            for half in range(2):
                for r, c in keys:
                    logical = half * COLS + c
                    rtps[(r, c)][0] = active[logical]
                    rtps[(r, c)][1] = kb
                    rtps[(r, c)][2] = tiles - active[logical] if logical >= 2 else 0
                    barriers[(r, c)].set(1)
                tg = TaskGroup()
                for r in range(ROWS):
                    ah[r].fill(A, tap(A_WORDS, a_base + a_row * r, [ng, nbkc, A_CHUNK_WORDS // 256, 256],
                                     [0, A_CHUNK_WORDS, 256, 1]), group=tg)
                for c in range(COLS):
                    logical = half * COLS + c
                    bh[c].fill(W, tap(W_WORDS, b_base + b_col * logical, [nb, ngkb, 9, B_TILE_WORDS // 9],
                                     [b_rep, B_TILE_WORDS, B_TILE_WORDS // 9, 1]), group=tg)
                for c in range(COLS):
                    logical = half * COLS + c
                    ch[c].drain(C, tap(C_WORDS, c_base + c_col * logical,
                                       [1, active[logical], ROWS * M_T, N_T // 2],
                                       [0, ROWS * M_T * N_T // 2, N_T // 2, 1]), wait=True, group=tg)
                tg.finish()''' + text[end:]
    with tempfile.TemporaryDirectory() as scratch:
        gen = Path(scratch) / path.name
        gen.write_text(text)
        sys.argv = [str(gen), str(output.resolve()), "bfpgemm"]
        runpy.run_path(str(gen), run_name="__main__")


if __name__ == "__main__":
    main()
