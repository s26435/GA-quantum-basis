#!/usr/bin/env python3
import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

# Regex objects for searching headers and exponent place in INPUT template
RE_NPRIM_NCONTR = re.compile(r"^(\s*)(\d+)\s+(\d+)\s*$")
RE_NEW = re.compile(r"^\s*NEW(\d+)\s*$", re.I)


def number(value):
    if isinstance(value, bool):
        raise ValueError("Boolean exponent or coefficient")
    result = float(str(value).replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError(f"Non-finite number: {value}")
    return result


def load_params(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty file: {path}")
    data = json.loads(text) if text[0] in "[{" else text.split()
    mask = None
    if isinstance(data, dict):
        mask = data.get("mask")
        data = data.get("alphas", data.get("alpha"))
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty list of alphas")
    if mask is not None:
        if not isinstance(mask, list) or len(mask) != len(data):
            raise ValueError("Mask length must match alphas")
        if any(m not in (0, 1) for m in mask):
            raise ValueError("Mask accepts only booleans or numeric 0/1")
        mask = [bool(m) for m in mask]
    return [number(x) for x in data], mask


@dataclass
class Block:
    start: int
    end: int
    size: int
    exponents: list[float] | None
    matrix: list[list[float]]


def parse_basis(lines):
    """Read one inline basis or a standalone sequence of shell blocks."""
    inline = [
        i
        for i, line in enumerate(lines)
        if not line.lstrip().startswith("*") and re.search(r"/\s*inline\b", line, re.I)
    ]
    if len(inline) > 1:
        raise ValueError("Multiple inline bases are ambiguous")
    cursor = inline[0] + 1 if inline else 0

    def skip():
        nonlocal cursor
        while cursor < len(lines) and (
            not lines[cursor].strip() or lines[cursor].lstrip().startswith("*")
        ):
            cursor += 1

    def take():
        nonlocal cursor
        skip()
        if cursor == len(lines):
            raise ValueError("Unexpected end of basis")
        cursor += 1
        return lines[cursor - 1].strip()

    def numbers(count):
        result = []
        while len(result) < count:
            row = take()
            try:
                result.extend(number(x) for x in row.split())
            except ValueError as exc:
                raise ValueError(f"Expected numeric data on line {cursor}: {row}") from exc
        if len(result) != count:
            raise ValueError(f"Too many values on line {cursor}, expected {count} in block")
        return result

    count = None
    if inline:
        header = take().split()
        if len(header) != 2:
            raise ValueError("Expected nuclear charge and maximum angular momentum")
        number(header[0])
        count = int(header[1]) + 1
    else:
        # Legacy fragments can have a preamble before the first NEW marker.
        first = next((i for i, line in enumerate(lines) if RE_NEW.fullmatch(line)), None)
        if first is not None:
            cursor = first - 1
            while cursor > 0 and not lines[cursor].strip():
                cursor -= 1
            if cursor < 0:
                raise ValueError("Missing header before NEW")

    blocks = []
    while count is None or len(blocks) < count:
        skip()
        start = cursor
        if count is None and (cursor == len(lines) or not RE_NPRIM_NCONTR.match(lines[cursor])):
            break
        match = RE_NPRIM_NCONTR.fullmatch(take())
        if not match:
            raise ValueError(f"Expected basis block header on line {cursor}")
        n, k = map(int, match.groups()[1:])
        if min(n, k) < 1 or k > n:
            raise ValueError(f"Invalid basis dimensions {n} x {k} on line {cursor}")
        skip()
        marker = RE_NEW.fullmatch(lines[cursor]) if cursor < len(lines) else None
        if marker:
            if int(marker[1]) != len(blocks) + 1:
                raise ValueError(f"Expected NEW{len(blocks) + 1} on line {cursor + 1}")
            cursor += 1
            exponents = None
        else:
            exponents = numbers(n)
            if min(exponents) <= 0:
                raise ValueError("Basis exponents must be positive")
        coefficients = numbers(n * k)
        matrix = [coefficients[i : i + k] for i in range(0, n * k, k)]
        blocks.append(Block(start, cursor, n, exponents, matrix))

    if not blocks:
        raise ValueError("No inline basis blocks found")
    if any(b.exponents is None for b in blocks) and any(b.exponents is not None for b in blocks):
        raise ValueError("Do not mix NEW markers and inline exponents")
    skip()
    if cursor < len(lines) and re.match(r"^\s*[+.-]?\d", lines[cursor]):
        raise ValueError(f"Unexpected numeric data after basis on line {cursor + 1}")
    if any(RE_NEW.fullmatch(line) for line in lines[cursor:]):
        raise ValueError("Unexpected NEW marker after basis")
    return blocks


def resolve_seed(blocks, supplied=None):
    if supplied is None:
        if any(b.exponents is None for b in blocks):
            raise ValueError("NEW placeholders require an explicit --seed file")
        supplied = [x for b in blocks for x in b.exponents]
    if len(supplied) != sum(b.size for b in blocks):
        raise ValueError("Seed length does not match the basis")
    if any(not math.isfinite(x) or x <= 0 for x in supplied):
        raise ValueError("Seed exponents must be finite and positive")
    return supplied


def format_row(values):
    return " ".join(str(float(x)) for x in values) + "\n"


def submatrix_or_identity(orig, idx):
    if orig is None:
        return [[float(i == j) for j in idx] for i in idx]
    return [[orig[i][j] for j in idx] for i in idx]


def inject(template_lines, alphas, mask, use_mask, min_alpha, expected_blocks=None):
    blocks = parse_basis(template_lines)
    sizes = [b.size for b in blocks]
    if expected_blocks is not None and sizes != list(expected_blocks):
        raise ValueError(f"Basis blocks {sizes} differ from configured {expected_blocks}")
    if len(alphas) != sum(sizes):
        raise ValueError(f"Expected {sum(sizes)} exponents, got {len(alphas)}")
    if use_mask and (
        mask is None or len(mask) != len(alphas) or any(x not in (0, 1) for x in mask)
    ):
        raise ValueError("Invalid mask")
    if not math.isfinite(min_alpha) or min_alpha <= 0:
        raise ValueError("Invalid minimum exponent")
    out = []
    last = offset = 0
    for block in blocks:
        n = block.size
        active = [i for i in range(n) if not use_mask or mask[offset + i]]
        if not active:
            active = [max(range(n), key=lambda i: alphas[offset + i])]
        values = [max(number(alphas[offset + i]), min_alpha) for i in active]
        matrix = block.matrix
        # A contracted column may depend on several primitives. Remove only
        # columns that become identically zero after selecting primitive rows.
        columns = [j for j in range(len(matrix[0])) if any(matrix[i][j] for i in active)]
        if not columns or len(columns) > len(active):
            raise ValueError("Mask leaves an invalid contraction matrix")
        out.extend(template_lines[last : block.start])
        out.extend(
            line
            for line in template_lines[block.start + 1 : block.end]
            if not line.strip() or line.lstrip().startswith("*")
        )
        indent = RE_NPRIM_NCONTR.match(template_lines[block.start])[1]
        out.append(f"{indent}{len(active):5d} {len(columns):5d}\n")
        out.append(format_row(values))
        out.extend(format_row(matrix[i][j] for j in columns) for i in active)
        last = block.end
        offset += n
    out.extend(template_lines[last:])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "params_file",
        type=Path,
        help="JSON: list of alphas or dict {alphas:[...], mask:[...]}",
    )
    ap.add_argument("out_inp", type=Path, help="path for saving OUTPUT INPUT")
    ap.add_argument("--template", type=Path, required=True, help="INPUT.template")
    ap.add_argument(
        "--use-mask",
        action="store_true",
        help="force using mask",
    )
    ap.add_argument(
        "--min-alpha",
        type=float,
        default=1e-12,
        help="min alpha for active exponents",
    )
    args = ap.parse_args()

    alphas, mask = load_params(args.params_file)
    tmpl_lines = args.template.read_text(encoding="utf-8", errors="strict").splitlines(
        keepends=True
    )

    use_mask = args.use_mask or (mask is not None)

    new_lines = inject(
        tmpl_lines,
        alphas=alphas,
        mask=mask,
        use_mask=use_mask,
        min_alpha=float(args.min_alpha),
    )

    args.out_inp.parent.mkdir(parents=True, exist_ok=True)
    args.out_inp.write_text("".join(new_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
