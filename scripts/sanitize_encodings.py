#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Carlos Augusto Sanchez Sanchez
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Sanitize and audit repository files for invisible LLM tracking encodings.

Detects, reports, and strips zero-width characters, invisible formatting,
steganographic Unicode tags, variation selectors, and directional markers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Targeted Unicode ranges for LLM tracking, steganography, and invisible artifacts
LLM_TRACKING_RANGES: List[Tuple[int, int]] = [
    (0x200B, 0x200D),  # Zero-Width Space, Non-Joiner, Joiner
    (0x2060, 0x2060),  # Word Joiner
    (0xFEFF, 0xFEFF),  # Zero-Width No-Break Space / BOM
    (0x00AD, 0x00AD),  # Soft Hyphen
    (0x2061, 0x2064),  # Invisible Operators
    (0x200E, 0x200F),  # LRM, RLM
    (0x202A, 0x202E),  # Bidirectional embedding and override
    (0x2066, 0x2069),  # Directional isolates
    (0xFE00, 0xFE0F),  # Variation Selectors (VS1-VS16)
    (0xE0001, 0xE0001),  # Language Tag
    (0xE0020, 0xE007F),  # Unicode Tag Characters (Steganography / Watermarking)
    (0xE0100, 0xE01EF),  # Variation Selectors Supplement (VS17-VS256)
]

# Compile pattern matching any targeted tracking codepoint
_REGEX_PARTS = []
for start, end in LLM_TRACKING_RANGES:
    if start == end:
        _REGEX_PARTS.append(re.escape(chr(start)))
    else:
        _REGEX_PARTS.append(f"{re.escape(chr(start))}-{re.escape(chr(end))}")
TRACKING_PATTERN = re.compile(f"[{''.join(_REGEX_PARTS)}]")

DEFAULT_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".idea",
    ".ipynb_checkpoints",
    "outputs",
    "models",
}

DEFAULT_IGNORED_EXTENSIONS = {
    ".pt",
    ".pkl",
    ".onnx",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".coverage",
    ".DS_Store",
}


def format_codepoint(char: str) -> str:
    """Format character codepoint and Unicode name."""
    code = ord(char)
    hex_code = f"U+{code:04X}" if code <= 0xFFFF else f"U+{code:06X}"
    name = unicodedata.name(char, "UNKNOWN")
    return f"{hex_code} ({name})"


def find_tracking_occurrences(text: str) -> List[Dict[str, Any]]:
    """Find all tracking characters in text with line and column positions."""
    occurrences = []
    lines = text.split("\n")
    for line_idx, line in enumerate(lines, start=1):
        for col_idx, char in enumerate(line, start=1):
            if TRACKING_PATTERN.match(char):
                occurrences.append(
                    {
                        "line": line_idx,
                        "column": col_idx,
                        "char": char,
                        "codepoint": f"U+{ord(char):04X}"
                        if ord(char) <= 0xFFFF
                        else f"U+{ord(char):06X}",
                        "name": unicodedata.name(char, "UNKNOWN"),
                        "description": format_codepoint(char),
                    }
                )
    return occurrences


def sanitize_text(text: str) -> Tuple[str, int]:
    """Strip all LLM tracking characters from text.

    Returns sanitized text and the count of removed characters.
    """
    sanitized, count = TRACKING_PATTERN.subn("", text)
    return sanitized, count


def _sanitize_json_obj(obj: Any) -> Tuple[Any, int]:
    """Recursively sanitize string values in a JSON structure."""
    total_stripped = 0
    if isinstance(obj, str):
        sanitized, count = sanitize_text(obj)
        return sanitized, count
    elif isinstance(obj, list):
        new_list = []
        for item in obj:
            sanitized_item, count = _sanitize_json_obj(item)
            new_list.append(sanitized_item)
            total_stripped += count
        return new_list, total_stripped
    elif isinstance(obj, dict):
        new_dict = {}
        for key, value in obj.items():
            sanitized_key, key_count = sanitize_text(key)
            sanitized_val, val_count = _sanitize_json_obj(value)
            new_dict[sanitized_key] = sanitized_val
            total_stripped += key_count + val_count
        return new_dict, total_stripped
    return obj, 0


def scan_file(file_path: Path) -> List[Dict[str, Any]]:
    """Scan a single file for tracking characters without modifying it."""
    if not file_path.is_file():
        return []

    try:
        content = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []

    if "\x00" in content:
        # Binary file
        return []

    return find_tracking_occurrences(content)


def sanitize_file(file_path: Path, fix: bool = False) -> Tuple[int, List[Dict[str, Any]]]:
    """Scan and optionally sanitize a file in-place.

    Returns (removed_count, occurrences).
    """
    if not file_path.is_file():
        return 0, []

    try:
        content = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return 0, []

    if "\x00" in content:
        # Binary file
        return 0, []

    occurrences = find_tracking_occurrences(content)
    if not occurrences or not fix:
        return 0, occurrences

    if file_path.suffix == ".ipynb":
        try:
            notebook_data = json.loads(content)
            cleaned_data, removed_count = _sanitize_json_obj(notebook_data)
            cleaned_content = json.dumps(cleaned_data, indent=1, ensure_ascii=False) + "\n"
            file_path.write_text(cleaned_content, encoding="utf-8")
            return removed_count, occurrences
        except json.JSONDecodeError:
            pass

    sanitized_content, removed_count = sanitize_text(content)
    file_path.write_text(sanitized_content, encoding="utf-8")
    return removed_count, occurrences


def collect_target_files(
    paths: Optional[List[str]] = None,
    ignored_dirs: Optional[set[str]] = None,
    ignored_extensions: Optional[set[str]] = None,
) -> List[Path]:
    """Collect all relevant target files in the repository or given paths."""
    if ignored_dirs is None:
        ignored_dirs = DEFAULT_IGNORED_DIRS
    if ignored_extensions is None:
        ignored_extensions = DEFAULT_IGNORED_EXTENSIONS

    target_paths = [Path(p) for p in (paths or ["."])]
    collected_files: List[Path] = []

    for path in target_paths:
        if path.is_file():
            if path.suffix not in ignored_extensions:
                collected_files.append(path)
        elif path.is_dir():
            for root, dirs, files in os.walk(path):
                # Filter out ignored directories in-place
                dirs[:] = [d for d in dirs if d not in ignored_dirs and not d.startswith(".git")]
                for file_name in files:
                    file_path = Path(root) / file_name
                    if file_path.suffix in ignored_extensions:
                        continue
                    if file_name.startswith("."):
                        continue
                    collected_files.append(file_path)

    return sorted(set(collected_files))


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for sanitizing and auditing repository encodings."""
    parser = argparse.ArgumentParser(
        description="Scan and sanitize repository files for LLM tracking Unicode artifacts."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--check",
        action="store_true",
        help="Check files for tracking characters and exit with status 1 if any found.",
    )
    group.add_argument(
        "--fix",
        action="store_true",
        help="Sanitize tracking characters in-place.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=[],
        help="Optional specific file or directory paths to inspect.",
    )

    args = parser.parse_args(argv)

    target_files = collect_target_files(args.paths if args.paths else None)

    total_violations = 0
    total_files_with_issues = 0
    fixed_files_count = 0

    for file_path in target_files:
        if args.fix:
            removed_count, occurrences = sanitize_file(file_path, fix=True)
            if occurrences:
                total_files_with_issues += 1
                total_violations += len(occurrences)
                fixed_files_count += 1
                print(f"[FIXED] {file_path}: removed {len(occurrences)} tracking character(s)")
        else:
            occurrences = scan_file(file_path)
            if occurrences:
                total_files_with_issues += 1
                total_violations += len(occurrences)
                print(f"[VIOLATION] {file_path} ({len(occurrences)} issues found):")
                for occ in occurrences:
                    print(f"  Line {occ['line']}, Col {occ['column']}: {occ['description']}")

    if args.check:
        if total_violations > 0:
            print(
                f"\n❌ Encoding check failed: {total_violations} tracking character(s) "
                f"found across {total_files_with_issues} file(s)."
            )
            print("Run 'python scripts/sanitize_encodings.py --fix' to clean them automatically.")
            return 1
        else:
            print(f"✅ All {len(target_files)} scanned files are clean of LLM tracking encodings.")
            return 0
    else:
        if fixed_files_count > 0:
            print(
                f"\n✨ Successfully sanitized {total_violations} tracking character(s) "
                f"across {fixed_files_count} file(s)."
            )
        else:
            print(f"✅ All {len(target_files)} scanned files were already clean.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
