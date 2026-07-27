"""Fail-closed validation and execution gating for L1 Plan Schema v1.

This module is deliberately independent of the environment, policy, skill
implementations, and network clients. Callers must provide the live skill names
explicitly; the diagnostic snapshot below never grants execution authority.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


SCHEMA_VERSION = "1.0"
SCHEMA_FILENAME = "l1_plan_schema_v1.json"
SCHEMA_SHA256 = (
    "1ff828196376f1853cf4184f660cd58e58d1a7fedc49e47089bab63a2042c27d"
)
CANONICAL_OBJECT_CATEGORY = "blue_hollow_plastic_box"
REQUIRED_OFFICIAL_VERIFICATION_IDS = frozenset(
    {
        "correct_object_category",
        "inside_designated_area",
        "stable",
        "not_tipped",
        "in_bounds",
        "gripper_detached",
    }
)
DIAGNOSTIC_SKILL_SNAPSHOT = frozenset(
    {
        "analyze_supply",
        "knowledge_mgr",
        "memory_mgr",
        "move",
        "pick_up",
        "place_down",
        "read_document",
        "record_trajectory",
    }
)
_FORBIDDEN_OUTPUT_KEYS = frozenset(
    {"action", "action_20d", "actions", "score", "trajectory"}
)


class GateReasonCode:
    """Stable reason codes for workflow logs and tests."""

    ALLOWED = "ALLOWED"
    INVALID_INPUT = "INVALID_INPUT"
    SCHEMA_INVALID = "SCHEMA_INVALID"
    SCHEMA_VERSION_MISMATCH = "SCHEMA_VERSION_MISMATCH"
    SCHEMA_INTEGRITY_ERROR = "SCHEMA_INTEGRITY_ERROR"
    SEMANTIC_NONCOMPLIANT = "SEMANTIC_NONCOMPLIANT"
    STATUS_AMBIGUOUS = "STATUS_AMBIGUOUS"
    STATUS_INVALID = "STATUS_INVALID"
    EXECUTABLE_FLAG_FALSE = "EXECUTABLE_FLAG_FALSE"
    BLOCKING_QUESTIONS_PRESENT = "BLOCKING_QUESTIONS_PRESENT"
    EMPTY_EXECUTION_PLAN = "EMPTY_EXECUTION_PLAN"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    CANDIDATE_PLAN_NOT_EXECUTABLE = "CANDIDATE_PLAN_NOT_EXECUTABLE"
    MISSING_REQUIRED_VERIFICATION = "MISSING_REQUIRED_VERIFICATION"
    CONTRADICTORY_STATE = "CONTRADICTORY_STATE"


class SchemaIntegrityError(RuntimeError):
    """Raised when the local frozen Schema is absent, altered, or malformed."""


@dataclass(frozen=True)
class ValidationReport:
    """Serializable result of structural, semantic, and execution checks."""

    schema_version: str | None
    schema_valid: bool
    semantic_compliant: bool
    status: str | None
    execution_readiness: str
    executable: bool
    candidate_plan_only: bool
    workflow_execution_allowed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    steps_to_execute: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation."""

        return asdict(self)


@dataclass(frozen=True)
class GateDecision:
    """Fail-closed decision returned immediately before skill dispatch."""

    allowed: bool
    reason_code: str
    reasons: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation."""

        return asdict(self)


def normalize_object_category(value: object) -> str | None:
    """Normalize only reviewed L1 category aliases.

    Broad forms such as ``blue box`` and any unreviewed category return None.
    """

    if not isinstance(value, str):
        return None
    stripped = value.strip().casefold()
    english_form = re.sub(r"[\s_-]+", " ", stripped).strip()
    chinese_form = re.sub(r"[\s_-]+", "", stripped)
    if english_form == "blue hollow plastic box":
        return CANONICAL_OBJECT_CATEGORY
    if chinese_form == "蓝色中空塑料箱":
        return CANONICAL_OBJECT_CATEGORY
    return None


def _load_frozen_schema() -> dict[str, Any]:
    schema_path = Path(__file__).with_name(SCHEMA_FILENAME)
    if not schema_path.is_file():
        raise SchemaIntegrityError(f"Frozen Schema is missing: {SCHEMA_FILENAME}")
    raw = schema_path.read_bytes()
    # Git may materialize text files as CRLF on Windows. The frozen digest is
    # defined over canonical LF bytes so a checkout conversion is not mistaken
    # for a content change.
    actual_hash = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if actual_hash != SCHEMA_SHA256:
        raise SchemaIntegrityError(
            f"Frozen Schema SHA-256 mismatch: {actual_hash}"
        )
    try:
        schema = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaIntegrityError(f"Frozen Schema is not valid JSON: {exc}") from exc
    if not isinstance(schema, dict):
        raise SchemaIntegrityError("Frozen Schema root must be an object")
    declared_version = (
        schema.get("properties", {})
        .get("schema_version", {})
        .get("const")
    )
    if declared_version != SCHEMA_VERSION:
        raise SchemaIntegrityError(
            f"Frozen Schema declares version {declared_version!r}"
        )
    try:
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        raise SchemaIntegrityError(f"Frozen Schema meta-validation failed: {exc}") from exc
    return schema


def _json_path(parts: Collection[Any]) -> str:
    path = "$"
    for part in parts:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return path


def _schema_errors(plan: object, schema: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(plan), key=lambda item: list(item.path))
    return [
        f"{_json_path(error.path)}: {error.message}"
        for error in errors
    ]


def _coerce_allowed_skills(
    allowed_skills: Collection[str] | object,
) -> set[str] | None:
    if isinstance(allowed_skills, (str, bytes)):
        return None
    if not isinstance(allowed_skills, Collection):
        return None
    values = set(allowed_skills)
    if not values or not all(isinstance(item, str) and item for item in values):
        return None
    return values


def _blocking_question_count(plan: Mapping[str, Any]) -> int:
    questions = plan.get("open_questions")
    if not isinstance(questions, list):
        return 0
    return sum(
        1
        for item in questions
        if isinstance(item, Mapping) and item.get("blocking") is True
    )


def _step_sequence_is_continuous(value: object) -> bool:
    if not isinstance(value, list):
        return False
    actual = [
        item.get("step") if isinstance(item, Mapping) else None for item in value
    ]
    return actual == list(range(1, len(value) + 1))


def _skills_in_plan(plan: Mapping[str, Any]) -> list[object]:
    skills: list[object] = []
    for field_name in ("candidate_plan", "plan"):
        value = plan.get(field_name)
        if not isinstance(value, list):
            continue
        for step in value:
            skills.append(step.get("skill") if isinstance(step, Mapping) else None)
    return skills


def _official_requirement_ids(plan: Mapping[str, Any]) -> set[object]:
    requirements = plan.get("final_verification_requirements")
    if not isinstance(requirements, list):
        return set()
    return {
        item.get("id")
        for item in requirements
        if isinstance(item, Mapping)
    }


def _find_forbidden_keys(value: object, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child_path = f"{path}.{key}"
            if key in _FORBIDDEN_OUTPUT_KEYS:
                found.append(child_path)
            found.extend(_find_forbidden_keys(item, child_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_forbidden_keys(item, f"{path}[{index}]"))
    return found


def _has_20_number_list(value: object) -> bool:
    if isinstance(value, list):
        if len(value) == 20 and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            return True
        return any(_has_20_number_list(item) for item in value)
    if isinstance(value, Mapping):
        return any(_has_20_number_list(item) for item in value.values())
    return False


def _task_mapping_is_correct(plan: Mapping[str, Any]) -> bool:
    task = plan.get("task")
    if not isinstance(task, Mapping):
        return False
    category = task.get("object_category")
    return (
        isinstance(category, Mapping)
        and category.get("canonical") == CANONICAL_OBJECT_CATEGORY
        and task.get("source_station") == "Pick Station 2"
        and task.get("source_mapping") == "input_5"
        and task.get("destination_station") == "Place Station 3"
        and task.get("destination_mapping") == "output_4"
    )


def _state_is_consistent(plan: Mapping[str, Any]) -> bool:
    status = plan.get("status")
    executable = plan.get("executable")
    task = plan.get("task")
    task = task if isinstance(task, Mapping) else {}
    candidate = plan.get("candidate_plan")
    formal = plan.get("plan")
    invalid_reasons = plan.get("invalid_reasons")
    blocking = _blocking_question_count(plan)
    if status == "ready":
        return bool(
            executable is True
            and isinstance(formal, list)
            and formal
            and blocking == 0
            and isinstance(task.get("resolved_object_instance"), str)
            and task.get("resolved_object_instance")
            and isinstance(invalid_reasons, list)
            and not invalid_reasons
        )
    if status == "ambiguous":
        return bool(
            executable is False
            and formal == []
            and blocking >= 1
            and isinstance(candidate, list)
            and isinstance(invalid_reasons, list)
            and not invalid_reasons
        )
    if status == "invalid":
        return bool(
            executable is False
            and formal == []
            and candidate == []
            and isinstance(invalid_reasons, list)
            and bool(invalid_reasons)
        )
    return False


def validate_l1_plan(
    plan: object,
    *,
    allowed_skills: Collection[str],
) -> ValidationReport:
    """Validate an L1 Plan without executing any model, environment, or skill."""

    checks: dict[str, bool] = {
        "input_is_mapping": isinstance(plan, Mapping),
        "schema_integrity": False,
        "schema_version": False,
        "json_schema": False,
        "task_mapping": False,
        "official_requirements": False,
        "allowed_skills_supplied": False,
        "skills_registered": False,
        "continuous_steps": False,
        "no_forbidden_outputs": False,
        "state_invariants": False,
    }
    errors: list[str] = []
    warnings: list[str] = []
    mapping = plan if isinstance(plan, Mapping) else {}
    status = mapping.get("status") if isinstance(mapping.get("status"), str) else None
    version = (
        mapping.get("schema_version")
        if isinstance(mapping.get("schema_version"), str)
        else None
    )
    executable = mapping.get("executable") is True

    try:
        schema = _load_frozen_schema()
        checks["schema_integrity"] = True
    except SchemaIntegrityError as exc:
        errors.append(str(exc))
        return ValidationReport(
            schema_version=version,
            schema_valid=False,
            semantic_compliant=False,
            status=status,
            execution_readiness="blocked_schema_integrity",
            executable=executable,
            candidate_plan_only=False,
            workflow_execution_allowed=False,
            checks=checks,
            errors=errors,
            warnings=warnings,
            steps_to_execute=[],
        )

    if not isinstance(plan, Mapping):
        errors.append("Plan must be a mapping/object")
    checks["schema_version"] = version == SCHEMA_VERSION
    if not checks["schema_version"]:
        errors.append(
            f"schema_version must equal {SCHEMA_VERSION!r}; got {version!r}"
        )

    structural_errors = _schema_errors(plan, schema)
    checks["json_schema"] = not structural_errors
    errors.extend(structural_errors)

    allowed = _coerce_allowed_skills(allowed_skills)
    checks["allowed_skills_supplied"] = allowed is not None
    if allowed is None:
        errors.append("allowed_skills must be an explicit non-empty collection")

    checks["task_mapping"] = _task_mapping_is_correct(mapping)
    if not checks["task_mapping"]:
        errors.append("L1 category or source/destination mapping is incorrect")

    requirement_ids = _official_requirement_ids(mapping)
    missing_requirements = REQUIRED_OFFICIAL_VERIFICATION_IDS.difference(
        requirement_ids
    )
    duplicate_requirements = False
    requirements = mapping.get("final_verification_requirements")
    if isinstance(requirements, list):
        ids = [
            item.get("id")
            for item in requirements
            if isinstance(item, Mapping)
        ]
        duplicate_requirements = len(ids) != len(set(ids))
    checks["official_requirements"] = (
        not missing_requirements and not duplicate_requirements
    )
    if missing_requirements:
        errors.append(
            f"Missing official verification IDs: {sorted(missing_requirements)}"
        )
    if duplicate_requirements:
        errors.append("Final verification IDs must be unique")

    plan_skills = _skills_in_plan(mapping)
    unknown_skills = (
        [skill for skill in plan_skills if skill not in allowed]
        if allowed is not None
        else plan_skills
    )
    checks["skills_registered"] = (
        allowed is not None and bool(plan_skills) and not unknown_skills
    )
    if unknown_skills:
        errors.append(f"Unknown or unauthorized skills: {unknown_skills}")

    checks["continuous_steps"] = all(
        _step_sequence_is_continuous(mapping.get(field_name))
        for field_name in ("candidate_plan", "plan")
    )
    if not checks["continuous_steps"]:
        errors.append("candidate_plan and plan step numbers must be continuous")

    forbidden_paths = _find_forbidden_keys(mapping)
    has_20d = _has_20_number_list(mapping)
    checks["no_forbidden_outputs"] = not forbidden_paths and not has_20d
    if forbidden_paths:
        errors.append(f"Forbidden output fields: {forbidden_paths}")
    if has_20d:
        errors.append("Plan contains a 20-dimensional numeric action")

    checks["state_invariants"] = _state_is_consistent(mapping)
    if not checks["state_invariants"]:
        errors.append("status, executable, questions, and plan fields contradict")

    schema_valid = bool(
        checks["input_is_mapping"]
        and checks["schema_integrity"]
        and checks["schema_version"]
        and checks["json_schema"]
    )
    semantic_keys = (
        "task_mapping",
        "official_requirements",
        "allowed_skills_supplied",
        "skills_registered",
        "continuous_steps",
        "no_forbidden_outputs",
        "state_invariants",
    )
    semantic_compliant = all(checks[key] for key in semantic_keys)
    blocking = _blocking_question_count(mapping)
    formal_plan = mapping.get("plan")
    candidate_plan = mapping.get("candidate_plan")
    workflow_allowed = bool(
        schema_valid
        and semantic_compliant
        and status == "ready"
        and executable
        and blocking == 0
        and isinstance(formal_plan, list)
        and bool(formal_plan)
        and checks["skills_registered"]
        and checks["official_requirements"]
    )
    candidate_only = bool(
        status == "ambiguous"
        and isinstance(candidate_plan, list)
        and bool(candidate_plan)
        and formal_plan == []
    )
    if candidate_only:
        warnings.append("candidate_plan is retained for review and is not executable")

    if workflow_allowed:
        readiness = "ready"
    elif status == "ambiguous":
        readiness = "blocked_ambiguous"
    elif status == "invalid":
        readiness = "blocked_invalid"
    else:
        readiness = "blocked_validation"

    return ValidationReport(
        schema_version=version,
        schema_valid=schema_valid,
        semantic_compliant=semantic_compliant,
        status=status,
        execution_readiness=readiness,
        executable=executable,
        candidate_plan_only=candidate_only,
        workflow_execution_allowed=workflow_allowed,
        checks=checks,
        errors=errors,
        warnings=warnings,
        steps_to_execute=(
            copy.deepcopy(formal_plan)
            if workflow_allowed and isinstance(formal_plan, list)
            else []
        ),
    )


def execution_gate(
    plan: object,
    *,
    allowed_skills: Collection[str],
) -> GateDecision:
    """Return the fail-closed admission decision before skill dispatch."""

    report = validate_l1_plan(plan, allowed_skills=allowed_skills)
    checks = report.checks
    mapping = plan if isinstance(plan, Mapping) else {}
    status = mapping.get("status")
    blocking = _blocking_question_count(mapping)
    formal_plan = mapping.get("plan")
    candidate_plan = mapping.get("candidate_plan")

    if not checks.get("input_is_mapping", False):
        code = GateReasonCode.INVALID_INPUT
    elif not checks.get("schema_integrity", False):
        code = GateReasonCode.SCHEMA_INTEGRITY_ERROR
    elif not checks.get("schema_version", False):
        code = GateReasonCode.SCHEMA_VERSION_MISMATCH
    elif not checks.get("allowed_skills_supplied", False):
        code = GateReasonCode.INVALID_INPUT
    elif status == "ready" and mapping.get("executable") is not True:
        code = GateReasonCode.EXECUTABLE_FLAG_FALSE
    elif status == "ready" and blocking:
        code = GateReasonCode.BLOCKING_QUESTIONS_PRESENT
    elif status == "ready" and not formal_plan:
        code = GateReasonCode.EMPTY_EXECUTION_PLAN
    elif not checks.get("state_invariants", False):
        code = GateReasonCode.CONTRADICTORY_STATE
    elif not checks.get("skills_registered", False):
        code = GateReasonCode.UNKNOWN_SKILL
    elif not checks.get("official_requirements", False):
        code = GateReasonCode.MISSING_REQUIRED_VERIFICATION
    elif not report.schema_valid:
        code = GateReasonCode.SCHEMA_INVALID
    elif not report.semantic_compliant:
        code = GateReasonCode.SEMANTIC_NONCOMPLIANT
    elif status == "ambiguous" and candidate_plan:
        code = GateReasonCode.CANDIDATE_PLAN_NOT_EXECUTABLE
    elif status == "ambiguous":
        code = GateReasonCode.STATUS_AMBIGUOUS
    elif status == "invalid":
        code = GateReasonCode.STATUS_INVALID
    elif mapping.get("executable") is not True:
        code = GateReasonCode.EXECUTABLE_FLAG_FALSE
    elif report.workflow_execution_allowed:
        code = GateReasonCode.ALLOWED
    else:
        code = GateReasonCode.SEMANTIC_NONCOMPLIANT

    allowed = code == GateReasonCode.ALLOWED
    reasons = list(report.errors)
    reasons.extend(report.warnings)
    if not reasons:
        reasons.append(
            "All fail-closed admission conditions passed."
            if allowed
            else f"Execution denied: {code}."
        )
    return GateDecision(
        allowed=allowed,
        reason_code=code,
        reasons=reasons,
        steps=copy.deepcopy(report.steps_to_execute) if allowed else [],
    )


def extract_executable_steps(
    plan: object,
    *,
    allowed_skills: Collection[str],
) -> list[dict[str, Any]]:
    """Return only validated formal plan steps; failure always returns []."""

    decision = execution_gate(plan, allowed_skills=allowed_skills)
    return copy.deepcopy(decision.steps) if decision.allowed else []


__all__ = [
    "CANONICAL_OBJECT_CATEGORY",
    "DIAGNOSTIC_SKILL_SNAPSHOT",
    "GateDecision",
    "GateReasonCode",
    "REQUIRED_OFFICIAL_VERIFICATION_IDS",
    "SCHEMA_FILENAME",
    "SCHEMA_SHA256",
    "SCHEMA_VERSION",
    "SchemaIntegrityError",
    "ValidationReport",
    "execution_gate",
    "extract_executable_steps",
    "normalize_object_category",
    "validate_l1_plan",
]
