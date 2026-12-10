from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Tuple

from tokenizers import Tokenizer


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tokenizer_matching_vocab(
    repo_root: Path,
    tokenizer_path: Optional[str],
    want_vocab: Optional[int],
    checkpoint_meta: Optional[dict] = None,
) -> Tuple[Tokenizer, str]:
    meta = checkpoint_meta or {}
    expected_sha = str(meta.get("tokenizer_sha256") or meta.get("tokenizer_hash") or "").strip().lower()
    expected_special_ids = meta.get("tokenizer_special_ids") or {}
    expected_vocab = meta.get("tokenizer_vocab_size")
    if expected_vocab is not None:
        if want_vocab is not None and int(expected_vocab) != int(want_vocab):
            raise ValueError(f"Checkpoint expects tokenizer vocab={expected_vocab} but model vocab={want_vocab}")
        want_vocab = int(expected_vocab)

    def read_compatible(path: str) -> Tokenizer:
        data = Path(path).read_bytes()
        if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
            # Git checkouts may use a different line ending for the same JSON.
            lf = data.replace(b"\r\n", b"\n")
            alternate = lf if lf != data else lf.replace(b"\n", b"\r\n")
            if hashlib.sha256(alternate).hexdigest() != expected_sha:
                raise ValueError(f"Tokenizer SHA-256 mismatch for {path}. Expected {expected_sha}")
        try:
            tok = Tokenizer.from_str(data.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Cannot load tokenizer {path}: {exc}") from exc
        if want_vocab is not None and tok.get_vocab_size() != int(want_vocab):
            raise ValueError(f"Tokenizer vocab mismatch for {path}: expected {want_vocab}, got {tok.get_vocab_size()}")
        for token, expected in expected_special_ids.items():
            actual = tok.token_to_id(token)
            if actual != expected:
                raise ValueError(f"Tokenizer special-token ID mismatch for {token} in {path}: expected {expected}, got {actual}")
        return tok

    if tokenizer_path:
        path = str(Path(tokenizer_path).expanduser().resolve())
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Native tokenizer not found: {path}")
        return read_compatible(path), path

    recorded = meta.get("tokenizer_path")
    preferred = Path(recorded).expanduser().resolve() if isinstance(recorded, str) and recorded else None
    candidates = generic_tokenizer_candidates(repo_root, (preferred.parent,) if preferred else ())
    if preferred is not None and preferred.is_file():
        candidates.insert(0, str(preferred))
    for path in dict.fromkeys(candidates):
        try:
            return read_compatible(path), path
        except (OSError, ValueError):
            continue

    digest_hint = f" and SHA-256 {expected_sha}" if expected_sha else ""
    raise FileNotFoundError(f"No compatible tokenizer JSON found for vocab {want_vocab}{digest_hint}. Set ARDOR_TOKENIZER_PATH.")


def generic_tokenizer_candidates(repo_root: Path, extra_roots: tuple[Path, ...] = ()) -> List[str]:
    roots = [
        repo_root / "Cerebrum" / "ProjectTokenizer" / "ardor_tokenizer",
        repo_root / "ProjectTokenizer" / "ardor_tokenizer",
        repo_root,
        Path(os.getcwd()),
        *extra_roots,
    ]
    seen: set[str] = set()
    out: List[str] = []
    for root in roots:
        rr = root.resolve() if root.exists() else root
        if not rr.exists() or not rr.is_dir():
            continue
        for patt in ("tokenizer*.json", "tokenizer.json"):
            for fp in rr.glob(patt):
                ap = str(fp.resolve())
                if ap not in seen:
                    seen.add(ap)
                    out.append(ap)
    out.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return out
