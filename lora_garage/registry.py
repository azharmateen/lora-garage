"""Local adapter registry: version with semver, store metadata, export model cards."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AdapterEntry:
    """A registered adapter with full metadata."""
    name: str
    version: str
    base_model: str
    description: str = ""
    dataset: str = ""
    method: str = "qlora"
    metrics: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: str = ""
    adapter_path: str = ""
    config_path: str = ""
    training_args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse semver string into (major, minor, patch)."""
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)$", version)
    if not match:
        raise ValueError(f"Invalid semver: {version}. Expected format: X.Y.Z")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def bump_version(version: str, part: str = "patch") -> str:
    """Bump a semver version string."""
    major, minor, patch = parse_semver(version)
    if part == "major":
        return f"{major + 1}.0.0"
    elif part == "minor":
        return f"{major}.{minor + 1}.0"
    else:
        return f"{major}.{minor}.{patch + 1}"


class AdapterRegistry:
    """Local registry for LoRA adapters with versioning and metadata."""

    DEFAULT_DIR = ".lora_garage/registry"

    def __init__(self, registry_dir: str | Path | None = None) -> None:
        self.registry_dir = Path(registry_dir or self.DEFAULT_DIR)
        self.index_path = self.registry_dir / "index.json"
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, list[AdapterEntry]] = {}
        self._load_index()

    def _load_index(self) -> None:
        """Load the registry index from disk."""
        if self.index_path.exists():
            with open(self.index_path) as f:
                data = json.load(f)
            for name, versions in data.items():
                self._entries[name] = [
                    AdapterEntry(**entry) for entry in versions
                ]

    def _save_index(self) -> None:
        """Persist the registry index to disk."""
        data = {}
        for name, versions in self._entries.items():
            data[name] = [asdict(entry) for entry in versions]
        with open(self.index_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def register(
        self,
        name: str,
        base_model: str,
        version: str | None = None,
        description: str = "",
        dataset: str = "",
        method: str = "qlora",
        metrics: dict[str, float] | None = None,
        tags: list[str] | None = None,
        adapter_path: str = "",
        config_path: str = "",
        training_args: dict[str, Any] | None = None,
        bump: str = "patch",
    ) -> AdapterEntry:
        """Register a new adapter version.

        If version is not provided, auto-bumps from the latest version.
        """
        if version:
            parse_semver(version)  # Validate
        else:
            latest = self.get_latest(name)
            if latest:
                version = bump_version(latest.version, bump)
            else:
                version = "0.1.0"

        # Check for duplicate version
        for entry in self._entries.get(name, []):
            if entry.version == version:
                raise ValueError(
                    f"Version {version} already exists for '{name}'. "
                    f"Use a different version or bump."
                )

        entry = AdapterEntry(
            name=name,
            version=version,
            base_model=base_model,
            description=description,
            dataset=dataset,
            method=method,
            metrics=metrics or {},
            tags=tags or [],
            adapter_path=adapter_path,
            config_path=config_path,
            training_args=training_args or {},
        )

        if name not in self._entries:
            self._entries[name] = []
        self._entries[name].append(entry)

        # Sort by version
        self._entries[name].sort(key=lambda e: parse_semver(e.version))
        self._save_index()
        return entry

    def get_latest(self, name: str) -> AdapterEntry | None:
        """Get the latest version of a named adapter."""
        versions = self._entries.get(name, [])
        return versions[-1] if versions else None

    def get_version(self, name: str, version: str) -> AdapterEntry | None:
        """Get a specific version."""
        for entry in self._entries.get(name, []):
            if entry.version == version:
                return entry
        return None

    def list_adapters(self) -> list[dict[str, Any]]:
        """List all adapters with their latest versions."""
        result = []
        for name, versions in sorted(self._entries.items()):
            latest = versions[-1]
            result.append({
                "name": name,
                "latest_version": latest.version,
                "base_model": latest.base_model,
                "method": latest.method,
                "total_versions": len(versions),
                "tags": latest.tags,
            })
        return result

    def list_versions(self, name: str) -> list[AdapterEntry]:
        """List all versions of a named adapter."""
        return list(self._entries.get(name, []))

    def delete_version(self, name: str, version: str) -> bool:
        """Delete a specific adapter version."""
        if name not in self._entries:
            return False
        original_len = len(self._entries[name])
        self._entries[name] = [
            e for e in self._entries[name] if e.version != version
        ]
        if not self._entries[name]:
            del self._entries[name]
        changed = len(self._entries.get(name, [])) < original_len
        if changed:
            self._save_index()
        return changed

    def export_metadata(self, name: str, version: str | None = None) -> dict[str, Any]:
        """Export adapter metadata for sharing."""
        entry = (
            self.get_version(name, version) if version else self.get_latest(name)
        )
        if not entry:
            raise ValueError(f"Adapter not found: {name}" + (f" v{version}" if version else ""))
        return asdict(entry)

    def copy_adapter(
        self, name: str, version: str | None, dest_dir: str | Path
    ) -> Path:
        """Copy adapter files to a destination directory."""
        entry = (
            self.get_version(name, version) if version else self.get_latest(name)
        )
        if not entry:
            raise ValueError(f"Adapter not found: {name}")
        if not entry.adapter_path or not Path(entry.adapter_path).exists():
            raise FileNotFoundError(
                f"Adapter files not found at: {entry.adapter_path}"
            )

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(entry.adapter_path, dest / f"{name}-v{entry.version}", dirs_exist_ok=True)
        return dest
