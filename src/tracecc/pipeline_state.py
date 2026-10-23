"""Pipeline input-state hashing for rerun decisions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import duckdb

from tracecc.db import one_row


@dataclass(frozen=True)
class PipelineStepState:
    """Stored configuration state for one pipeline step."""

    step_name: str
    config_hash: str
    config: dict[str, Any]


def stable_config_json(config: Mapping[str, Any]) -> str:
    """Serialize a pipeline config deterministically."""
    return json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_config_hash(config: Mapping[str, Any]) -> str:
    """Return a stable hash for a pipeline config."""
    return hashlib.sha256(stable_config_json(config).encode("utf-8")).hexdigest()


def load_step_state(
    connection: duckdb.DuckDBPyConnection,
    *,
    step_name: str,
) -> PipelineStepState | None:
    """Load stored config state for one step."""
    row = one_row(connection.execute(
        """
        SELECT step_name, config_hash, config_json
        FROM pipeline_step_state
        WHERE step_name = ?
        """,
        [step_name],
    ))
    if row is None:
        return None
    stored_step, config_hash, config_json = row
    return PipelineStepState(
        step_name=str(stored_step),
        config_hash=str(config_hash),
        config=json.loads(str(config_json)),
    )


def record_step_state(
    connection: duckdb.DuckDBPyConnection,
    *,
    step_name: str,
    config: Mapping[str, Any],
) -> str:
    """Persist config state for one pipeline step and return the config hash."""
    config_json = stable_config_json(config)
    config_hash = stable_config_hash(config)
    connection.execute(
        """
        INSERT INTO pipeline_step_state (step_name, config_hash, config_json)
        VALUES (?, ?, ?::JSON)
        ON CONFLICT (step_name) DO UPDATE SET
            config_hash = excluded.config_hash,
            config_json = excluded.config_json,
            updated_at = now()
        """,
        [step_name, config_hash, config_json],
    )
    return config_hash


def step_state_status(
    connection: duckdb.DuckDBPyConnection,
    *,
    step_name: str,
    config: Mapping[str, Any],
    ignored_keys: Sequence[str] = (),
) -> str:
    """Return current, changed, or missing for a stored step config."""
    stored = load_step_state(connection, step_name=step_name)
    if stored is None:
        return "missing"
    if ignored_keys:
        old = {key: value for key, value in stored.config.items() if key not in ignored_keys}
        new = {key: value for key, value in config.items() if key not in ignored_keys}
        return "current" if old == new else "changed"
    return "current" if stored.config_hash == stable_config_hash(config) else "changed"
