"""SHA-256 policy for scientific files. Only line endings are canonicalized."""
from hashlib import sha256
from pathlib import Path

POLICY = "sha256-lf-v1"
TEXT = {".csv", ".txt", ".json", ".py", ".md", ".tex", ".tsv", ".yaml", ".yml"}


def canonical(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT:
        return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return data


def digest(path: Path) -> str:
    return sha256(canonical(path)).hexdigest()


def matches(path: Path, expected: str, policy: str | None = None) -> bool:
    """Untagged archives must match a previously recorded byte digest."""
    if policy not in (None, POLICY):
        raise ValueError(f"Unknown hash policy: {policy}")
    if policy == POLICY or path.suffix.lower() not in TEXT:
        return digest(path) == expected
    raw = path.read_bytes()
    if sha256(raw).hexdigest() == expected:
        return True
    lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return any(sha256(data).hexdigest() == expected for data in (lf, lf.replace(b"\n", b"\r\n")))


def verify(path: Path, expected: str, policy: str | None = None) -> None:
    if not matches(path, expected, policy):
        raise ValueError(f"SHA-256 mismatch: {path.name}")
