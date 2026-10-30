"""Unit and integration tests for LLM tracking encoding sanitizer."""

import json
from pathlib import Path

from scripts.sanitize_encodings import (
    collect_target_files,
    find_tracking_occurrences,
    main,
    sanitize_file,
    sanitize_text,
    scan_file,
)


def test_sanitize_text_zero_width_chars():
    """Verify zero-width space and joiner characters are detected and removed."""
    # U+200B (Zero-Width Space), U+200C (ZWNJ), U+200D (ZWJ), U+2060 (Word Joiner), U+FEFF (BOM)
    contaminated = "Hello\u200bWorld\u200c!\u200d Test\u2060string\ufeff."
    expected = "HelloWorld! Teststring."

    occurrences = find_tracking_occurrences(contaminated)
    assert len(occurrences) == 5

    sanitized, count = sanitize_text(contaminated)
    assert sanitized == expected
    assert count == 5


def test_sanitize_text_unicode_tags():
    """Verify steganographic Unicode tag code points are removed."""
    # Tag Space (U+E0020), Tag Latin Capital A (U+E0041), Language Tag (U+E0001)
    watermark = "\U000e0001\U000e0020\U000e0041\U000e007f"
    contaminated = f"Secret{watermark}Payload"
    expected = "SecretPayload"

    occurrences = find_tracking_occurrences(contaminated)
    assert len(occurrences) == 4

    sanitized, count = sanitize_text(contaminated)
    assert sanitized == expected
    assert count == 4


def test_sanitize_text_variation_selectors():
    """Verify variation selectors are detected and stripped."""
    # U+FE00 (VS1), U+FE0F (VS16), U+E0100 (VS17), U+E01EF (VS256)
    contaminated = "Text\ufe00With\ufe0fVariation\U000e0100Selectors\U000e01ef"
    expected = "TextWithVariationSelectors"

    occurrences = find_tracking_occurrences(contaminated)
    assert len(occurrences) == 4

    sanitized, count = sanitize_text(contaminated)
    assert sanitized == expected
    assert count == 4


def test_sanitize_text_directional_and_invisible():
    """Verify directional overrides, isolates, and invisible operators are stripped."""
    # U+200E (LRM), U+200F (RLM), U+202A (LRE), U+202E (RLO), U+2066 (LRI), U+2061 (Func App), U+00AD (Soft Hyphen)
    contaminated = (
        "Alpha\u200eBeta\u200fGamma\u202aDelta\u202eEpsilon\u2066Zeta\u2061Eta\u00adTheta"
    )
    expected = "AlphaBetaGammaDeltaEpsilonZetaEtaTheta"

    occurrences = find_tracking_occurrences(contaminated)
    assert len(occurrences) == 7

    sanitized, count = sanitize_text(contaminated)
    assert sanitized == expected
    assert count == 7


def test_preserve_valid_unicode():
    """Ensure legitimate international characters, math symbols, box drawing glyphs, and emojis are preserved."""
    legitimate_text = (
        "German umlauts: ä, ö, ü, Ä, Ö, Ü, ß. "
        "French/Spanish accents: é, è, ê, à, ñ, ç. "
        "Math & Greek symbols: π, ∑, ≥, ≤, ², ̂. "
        "Box drawing glyphs: ┌─┬─┐ │ ├─┼─┤ └─┴─┘ █ ▼. "
        "CLI Emojis: 🚨 ✅ ✨ ❌."
    )

    occurrences = find_tracking_occurrences(legitimate_text)
    assert len(occurrences) == 0

    sanitized, count = sanitize_text(legitimate_text)
    assert sanitized == legitimate_text
    assert count == 0


def test_sanitize_ipynb_file(tmp_path: Path):
    """Verify Jupyter notebooks are safely parsed, scanned, and sanitized without schema corruption."""
    notebook_dict = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Title with hidden\u200b space\n", "Paragraph with tag\U000e0041."],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {"custom_meta": "valid"},
                "source": ["x = 10\ufe00\n", "print(x\u200c)\n"],
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["10\u2060\n"]}],
            },
        ],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    nb_file = tmp_path / "test_notebook.ipynb"
    nb_file.write_text(json.dumps(notebook_dict, indent=1, ensure_ascii=False), encoding="utf-8")

    # Scan mode
    occurrences = scan_file(nb_file)
    assert len(occurrences) == 5

    # Fix mode
    removed_count, occurrences_fixed = sanitize_file(nb_file, fix=True)
    assert removed_count == 5
    assert len(occurrences_fixed) == 5

    # Re-verify clean
    occurrences_after = scan_file(nb_file)
    assert len(occurrences_after) == 0

    # Ensure JSON schema integrity
    cleaned_nb = json.loads(nb_file.read_text(encoding="utf-8"))
    assert cleaned_nb["cells"][0]["source"] == [
        "# Title with hidden space\n",
        "Paragraph with tag.",
    ]
    assert cleaned_nb["cells"][1]["source"] == ["x = 10\n", "print(x)\n"]
    assert cleaned_nb["cells"][1]["outputs"][0]["text"] == ["10\n"]
    assert cleaned_nb["cells"][1]["metadata"] == {"custom_meta": "valid"}


def test_cli_check_and_fix_modes(tmp_path: Path, capsys):
    """Test CLI behavior for --check and --fix on clean and contaminated files."""
    dirty_file = tmp_path / "dirty.md"
    dirty_file.write_text("Hello\u200b world with \U000e0020 tag.", encoding="utf-8")

    clean_file = tmp_path / "clean.md"
    clean_file.write_text("Pure clean text without tracking.", encoding="utf-8")

    # 1. Run check on clean file -> exit code 0
    exit_code = main(["--check", str(clean_file)])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "clean" in captured.out.lower()

    # 2. Run check on dirty file -> exit code 1
    exit_code = main(["--check", str(dirty_file)])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "VIOLATION" in captured.out
    assert "Encoding check failed" in captured.out

    # 3. Run fix on dirty file -> exit code 0
    exit_code = main(["--fix", str(dirty_file)])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "FIXED" in captured.out

    # 4. Run check again on fixed file -> exit code 0
    exit_code = main(["--check", str(dirty_file)])
    assert exit_code == 0


def test_collect_target_files_ignores_system_and_binary(tmp_path: Path):
    """Verify target file collector ignores hidden directories and binary files."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "git_file.txt").write_text("should be ignored", encoding="utf-8")

    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "venv_file.py").write_text("should be ignored", encoding="utf-8")

    (tmp_path / "model.pt").write_bytes(b"\x00\x01\x02\x03")
    (tmp_path / "data.pkl").write_bytes(b"\x80\x04\x95")

    valid_file = tmp_path / "valid.py"
    valid_file.write_text("x = 1\n", encoding="utf-8")

    files = collect_target_files([str(tmp_path)])
    assert valid_file in files
    assert (tmp_path / ".git" / "git_file.txt") not in files
    assert (tmp_path / ".venv" / "venv_file.py") not in files
    assert (tmp_path / "model.pt") not in files
    assert (tmp_path / "data.pkl") not in files
