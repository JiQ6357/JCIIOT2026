"""Raw L1 planner contract and deterministic provenance enrichment.

The raw contract contains only business planning fields the model can know.
This module never repairs or migrates malformed model output. Provenance is
added only after raw structural and semantic validation, using caller-supplied
facts that already exist after the API response is received.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

from robot_agent.workflows.l1_plan_schema_v1 import (
    DIAGNOSTIC_SKILL_SNAPSHOT,
    REQUIRED_OFFICIAL_VERIFICATION_IDS,
    SCHEMA_SHA256,
)


RAW_SCHEMA_VERSION = "1.0"
RAW_SCHEMA_FILENAME = "l1_raw_plan_schema_v1.json"
RAW_SCHEMA_SHA256 = (
    "f5ca86cebcd5091a46dc5851441b02f769b0f4f0c3d33b976dced32acd749289"
)
EXPECTED_L1_KNOWLEDGE_SHA256 = (
    "7e80b49ec8c7f661c02485485c5655d516309a784d835686c615c3262a297e7a"
)
RAW_TOP_LEVEL_FIELDS = (
    "schema_version",
    "status",
    "executable",
    "task",
    "assumptions",
    "open_questions",
    "candidate_plan",
    "plan",
    "final_verification_requirements",
    "invalid_reasons",
)
RAW_PLAN_STEP_FIELDS = (
    "step",
    "skill",
    "purpose",
    "preconditions",
    "success_checks",
    "failure_response",
)
RAW_REQUIRED_VERIFICATION_IDS = tuple(
    sorted(REQUIRED_OFFICIAL_VERIFICATION_IDS)
)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_FORBIDDEN_OUTPUT_KEYS = frozenset(
    {"action", "action_20d", "actions", "score", "trajectory", "reasoning"}
)

RAW_AMBIGUOUS_EXAMPLE: dict[str, Any] = {
    "schema_version": "1.0",
    "status": "ambiguous",
    "executable": False,
    "task": {
        "object_category": {
            "canonical": "blue_hollow_plastic_box",
            "display_name": "蓝色中空塑料箱",
        },
        "source_station": "Pick Station 2",
        "source_mapping": "input_5",
        "destination_station": "Place Station 3",
        "destination_mapping": "output_4",
        "resolved_object_instance": None,
    },
    "assumptions": [
        "Both near/far instances are valid configured candidates.",
        "No candidate has been selected for this run by the local selector.",
    ],
    "open_questions": [
        {
            "id": "runtime_candidate_selection",
            "question": (
                "Which valid candidate should be selected for this run based on "
                "current visibility, reachability and safety evidence?"
            ),
            "blocking": True,
            "required_evidence": [
                "candidate is in the configured valid candidate set",
                "object category match",
                "current visibility or runtime metadata",
                "reachability evidence",
                "path and grasp safety evidence",
            ],
        }
    ],
    "candidate_plan": [
        {
            "step": 1,
            "skill": "analyze_supply",
            "purpose": (
                "Gather current evidence for deterministic selection from the "
                "configured valid L1 candidate set."
            ),
            "preconditions": [
                "Current input_5 visual evidence is available.",
                "No candidate is selected before sufficient evidence exists.",
            ],
            "success_checks": [
                "Only configured candidates are evaluated.",
                "The local selector either selects one safe candidate or remains ambiguous.",
            ],
            "failure_response": (
                "Remain ambiguous, do not guess, and report the missing evidence."
            ),
        }
    ],
    "plan": [],
    "final_verification_requirements": [
        {
            "id": "correct_object_category",
            "description": "Confirm the transported object has the correct category.",
            "authority": "official_sop_success",
        },
        {
            "id": "inside_designated_area",
            "description": "Confirm the object is inside the designated output_4 area.",
            "authority": "official_sop_success",
        },
        {
            "id": "stable",
            "description": "Confirm the placed object is stable.",
            "authority": "official_sop_success",
        },
        {
            "id": "not_tipped",
            "description": "Confirm the placed object is not tipped.",
            "authority": "official_sop_success",
        },
        {
            "id": "in_bounds",
            "description": "Confirm the placed object is not out of bounds.",
            "authority": "official_sop_success",
        },
        {
            "id": "gripper_detached",
            "description": "Confirm the gripper is fully detached from the object.",
            "authority": "official_sop_success",
        },
    ],
    "invalid_reasons": [],
}


class RawPlanSchemaIntegrityError(RuntimeError):
    """Raised when the frozen raw contract is missing or changed."""


class ProvenanceEnvelopeError(ValueError):
    """Raised when factual provenance is missing, invalid, or incompatible."""


@dataclass(frozen=True)
class RawPlanValidationReport:
    """JSON-safe fail-closed result for a model-generated raw Plan."""

    schema_valid: bool
    semantic_compliant: bool
    status: str | None
    executable: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_l1_raw_plan_schema() -> dict[str, Any]:
    """Load and integrity-check the frozen Raw Plan Contract."""

    path = Path(__file__).with_name(RAW_SCHEMA_FILENAME)
    if not path.is_file():
        raise RawPlanSchemaIntegrityError("Raw Plan Schema is missing")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if actual != RAW_SCHEMA_SHA256:
        raise RawPlanSchemaIntegrityError(
            f"Raw Plan Schema SHA-256 mismatch: {actual}"
        )
    try:
        schema = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RawPlanSchemaIntegrityError(
            "Raw Plan Schema is not valid UTF-8 JSON"
        ) from exc
    if not isinstance(schema, dict):
        raise RawPlanSchemaIntegrityError("Raw Plan Schema root must be an object")
    if schema.get("required") != list(RAW_TOP_LEVEL_FIELDS):
        raise RawPlanSchemaIntegrityError("Raw Plan required fields drifted")
    try:
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        raise RawPlanSchemaIntegrityError(
            "Raw Plan Schema meta-validation failed"
        ) from exc
    return schema


def _json_path(parts: Collection[Any]) -> str:
    path = "$"
    for part in parts:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return path


def _schema_errors(plan: object, schema: Mapping[str, Any]) -> list[str]:
    errors = sorted(
        Draft202012Validator(schema).iter_errors(plan),
        key=lambda item: (list(item.absolute_path), item.message),
    )
    return [
        f"{_json_path(error.absolute_path)}: {error.message}"
        for error in errors
    ]


def _coerce_allowed_skills(
    allowed_skills: Collection[str] | None,
) -> set[str] | None:
    if allowed_skills is None or isinstance(allowed_skills, (str, bytes)):
        return None
    values = set(allowed_skills)
    if not values or not all(isinstance(item, str) and item for item in values):
        return None
    return values


def _step_sequences_are_continuous(plan: Mapping[str, Any]) -> bool:
    for field_name in ("candidate_plan", "plan"):
        steps = plan.get(field_name)
        if not isinstance(steps, list):
            return False
        actual = [
            item.get("step") if isinstance(item, Mapping) else None
            for item in steps
        ]
        if actual != list(range(1, len(steps) + 1)):
            return False
    return True


def _registered_skills(
    plan: Mapping[str, Any], allowed_skills: set[str] | None
) -> bool:
    if allowed_skills is None:
        return False
    for field_name in ("candidate_plan", "plan"):
        steps = plan.get(field_name)
        if not isinstance(steps, list):
            return False
        for step in steps:
            if not isinstance(step, Mapping) or step.get("skill") not in allowed_skills:
                return False
    return True


def _task_mapping_is_correct(plan: Mapping[str, Any]) -> bool:
    task = plan.get("task")
    category = task.get("object_category") if isinstance(task, Mapping) else None
    return bool(
        isinstance(task, Mapping)
        and isinstance(category, Mapping)
        and category.get("canonical") == "blue_hollow_plastic_box"
        and category.get("display_name") == "蓝色中空塑料箱"
        and task.get("source_station") == "Pick Station 2"
        and task.get("source_mapping") == "input_5"
        and task.get("destination_station") == "Place Station 3"
        and task.get("destination_mapping") == "output_4"
    )


def _official_requirements_are_complete(plan: Mapping[str, Any]) -> bool:
    value = plan.get("final_verification_requirements")
    if not isinstance(value, list):
        return False
    ids = {
        item.get("id")
        for item in value
        if isinstance(item, Mapping)
        and item.get("authority") == "official_sop_success"
    }
    return REQUIRED_OFFICIAL_VERIFICATION_IDS.issubset(ids)


def _find_forbidden_keys(value: object) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _FORBIDDEN_OUTPUT_KEYS:
                found.append(str(key))
            found.extend(_find_forbidden_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_find_forbidden_keys(child))
    return found


def validate_l1_raw_plan(
    plan: object,
    *,
    allowed_skills: Collection[str] | None = None,
) -> RawPlanValidationReport:
    """Validate raw model output without repairing, renaming, or enriching it."""

    try:
        schema = load_l1_raw_plan_schema()
    except RawPlanSchemaIntegrityError as exc:
        return RawPlanValidationReport(
            schema_valid=False,
            semantic_compliant=False,
            status=None,
            executable=False,
            checks={"schema_integrity": False},
            errors=[str(exc)],
        )
    errors = _schema_errors(plan, schema)
    mapping = plan if isinstance(plan, Mapping) else {}
    live_skills = _coerce_allowed_skills(allowed_skills)
    checks = {
        "schema_integrity": True,
        "input_is_mapping": isinstance(plan, Mapping),
        "json_schema": not errors,
        "ten_raw_fields_exact": (
            isinstance(plan, Mapping)
            and set(plan) == set(RAW_TOP_LEVEL_FIELDS)
        ),
        "provenance_absent": (
            isinstance(plan, Mapping) and "provenance" not in plan
        ),
        "task_mapping": _task_mapping_is_correct(mapping),
        "official_requirements": _official_requirements_are_complete(mapping),
        "continuous_steps": _step_sequences_are_continuous(mapping),
        "allowed_skills_supplied": live_skills is not None,
        "skills_registered": _registered_skills(mapping, live_skills),
        "no_forbidden_outputs": not _find_forbidden_keys(plan),
    }
    if not checks["allowed_skills_supplied"]:
        errors.append("allowed_skills must be an explicit non-empty collection")
    elif not checks["skills_registered"]:
        errors.append("Raw Plan contains an unknown or unauthorized skill")
    if not checks["task_mapping"]:
        errors.append("Raw Plan L1 task mapping is incorrect")
    if not checks["official_requirements"]:
        errors.append("Raw Plan is missing official verification IDs")
    if not checks["continuous_steps"]:
        errors.append("Raw Plan step numbers are not continuous")
    if not checks["no_forbidden_outputs"]:
        errors.append("Raw Plan contains a forbidden output field")

    schema_valid = checks["json_schema"]
    semantic = schema_valid and all(checks.values())
    candidate = mapping.get("candidate_plan")
    warnings = (
        ["candidate_plan is review-only and never executable"]
        if isinstance(candidate, list) and candidate
        else []
    )
    return RawPlanValidationReport(
        schema_valid=schema_valid,
        semantic_compliant=semantic,
        status=mapping.get("status") if isinstance(mapping.get("status"), str) else None,
        executable=mapping.get("executable") is True,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def raw_response_sha256(response: object) -> str:
    """Hash the exact assistant string, or canonical bytes for a mapping fixture."""

    if isinstance(response, str):
        raw = response.encode("utf-8")
    elif isinstance(response, Mapping):
        raw = json.dumps(
            response,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    else:
        raise ProvenanceEnvelopeError(
            "raw response must be a string or mapping to compute SHA-256"
        )
    return hashlib.sha256(raw).hexdigest()


def _relative_evidence_path(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceEnvelopeError("source_response_file is required")
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or ":" in normalized:
        raise ProvenanceEnvelopeError(
            "source_response_file must be a safe relative path"
        )
    return str(path)


def enrich_l1_plan_with_provenance(
    raw_plan: Mapping[str, object],
    *,
    api_metadata: Mapping[str, object],
    knowledge_sha256: str,
    schema_sha256: str,
    raw_response_sha256: str,
    raw_schema_sha256: str = RAW_SCHEMA_SHA256,
) -> dict[str, Any]:
    """Add only factual provenance while preserving every Raw business field."""

    if not isinstance(raw_plan, Mapping):
        raise ProvenanceEnvelopeError("raw_plan must be a mapping")
    raw_report = validate_l1_raw_plan(
        raw_plan,
        allowed_skills=DIAGNOSTIC_SKILL_SNAPSHOT,
    )
    if not raw_report.schema_valid or not raw_report.semantic_compliant:
        raise ProvenanceEnvelopeError("Raw Plan must pass before enrichment")
    if not isinstance(api_metadata, Mapping):
        raise ProvenanceEnvelopeError("api_metadata must be a mapping")
    request_id = api_metadata.get("request_id")
    actual_model = api_metadata.get("actual_model")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ProvenanceEnvelopeError("request_id is required")
    if not isinstance(actual_model, str) or not actual_model.strip():
        raise ProvenanceEnvelopeError("actual_model is required")
    source_file = _relative_evidence_path(api_metadata.get("source_response_file"))
    if knowledge_sha256 != EXPECTED_L1_KNOWLEDGE_SHA256:
        raise ProvenanceEnvelopeError("knowledge SHA-256 mismatch")
    if schema_sha256 != SCHEMA_SHA256:
        raise ProvenanceEnvelopeError("persisted Schema SHA-256 mismatch")
    if raw_schema_sha256 != RAW_SCHEMA_SHA256:
        raise ProvenanceEnvelopeError("Raw Plan Schema SHA-256 mismatch")
    if not isinstance(raw_response_sha256, str) or not _SHA256_RE.fullmatch(
        raw_response_sha256
    ):
        raise ProvenanceEnvelopeError("raw response SHA-256 is invalid")

    enriched = copy.deepcopy(dict(raw_plan))
    enriched["provenance"] = {
        "source_response_file": source_file,
        "source_response_sha256": raw_response_sha256,
        "request_id": request_id,
        "model": actual_model,
        "migration": "offline_deterministic_v1",
    }
    business_projection = {
        key: copy.deepcopy(enriched[key]) for key in RAW_TOP_LEVEL_FIELDS
    }
    if business_projection != copy.deepcopy(dict(raw_plan)):
        raise ProvenanceEnvelopeError("provenance enrichment changed business fields")
    return enriched


__all__ = [
    "EXPECTED_L1_KNOWLEDGE_SHA256",
    "ProvenanceEnvelopeError",
    "RAW_AMBIGUOUS_EXAMPLE",
    "RAW_PLAN_STEP_FIELDS",
    "RAW_REQUIRED_VERIFICATION_IDS",
    "RAW_SCHEMA_FILENAME",
    "RAW_SCHEMA_SHA256",
    "RAW_SCHEMA_VERSION",
    "RAW_TOP_LEVEL_FIELDS",
    "RawPlanSchemaIntegrityError",
    "RawPlanValidationReport",
    "enrich_l1_plan_with_provenance",
    "load_l1_raw_plan_schema",
    "raw_response_sha256",
    "validate_l1_raw_plan",
]
