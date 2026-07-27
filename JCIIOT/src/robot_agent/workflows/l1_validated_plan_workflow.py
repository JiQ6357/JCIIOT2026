"""Pure-data L1 planning pipeline with fail-closed validation.

The workflow is deliberately independent of the protected planner, robot
environment, physics policy, and skill implementations. A caller supplies a
planner callable and an explicit snapshot of allowed skill names. This module
builds messages, parses the returned data, applies Plan Schema v1, and returns
an execution admission decision without dispatching any skill.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from robot_agent.workflows.l1_knowledge_adapter import (
    KnowledgeValidationError,
    build_l1_planner_context,
)
from robot_agent.workflows.l1_plan_schema_v1 import (
    GateReasonCode,
    SCHEMA_SHA256,
    SCHEMA_VERSION,
    execution_gate,
    validate_l1_plan,
)


KNOWLEDGE_ARTIFACT_VERSION = "1.0"
KNOWLEDGE_FILENAME = "l1_sop_knowledge_v1.json"
KNOWLEDGE_SHA256 = (
    "bf64ae187d4a053ab50bdb4b6f28c0a6882bb13d351e2db19959438033ec8fcb"
)
SOURCE_YAML_SHA256 = (
    "838236fed2ec4923adcdc9cb75fdd490aad9f16da41af719d890aba336971a92"
)

DEFAULT_SCENE_CONTEXT: dict[str, Any] = {
    "observations_available": True,
    "candidate_instances": [],
    "resolved_object_instance": None,
    "source_area_clear": None,
    "target_area_clear": None,
    "robot_pose_known": False,
    "gripper_empty": None,
    "obstacles_known": False,
}

_SCENE_KEYS = frozenset(DEFAULT_SCENE_CONTEXT)
_SECRET_RE = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|bearer)\s*[:=]\s*[\"']?"
    r"[A-Za-z0-9_.\-]{12,}"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)"
)
_MARKDOWN_JSON_RE = re.compile(
    r"\A```(?:json)?\s*(\{.*\})\s*```\s*\Z",
    re.IGNORECASE | re.DOTALL,
)


class WorkflowKnowledgeIntegrityError(RuntimeError):
    """Raised when the frozen L1 knowledge artifact is absent or altered."""


class PlannerResponseError(ValueError):
    """Raised when a planner result cannot be parsed as one JSON object."""


def _json_safe_copy(value: object, *, label: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc


def _serialized(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _assert_no_sensitive_data(value: object, *, label: str) -> None:
    text = _serialized(value)
    if _SECRET_RE.search(text):
        raise ValueError(f"{label} contains secret-like data")
    if _ABSOLUTE_PATH_RE.search(text):
        raise ValueError(f"{label} contains an absolute/private path")


def _normalize_allowed_skills(allowed_skills: Collection[str]) -> list[str]:
    if isinstance(allowed_skills, (str, bytes)):
        raise ValueError("allowed_skills must be an explicit non-empty collection")
    if not isinstance(allowed_skills, Collection):
        raise ValueError("allowed_skills must be an explicit non-empty collection")
    values = sorted(set(allowed_skills))
    if not values or not all(isinstance(item, str) and item.strip() for item in values):
        raise ValueError("allowed_skills must contain non-empty strings")
    _assert_no_sensitive_data(values, label="allowed_skills")
    return values


def _normalize_scene_context(scene_context: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(scene_context, Mapping):
        raise ValueError("scene_context must be a mapping")
    unknown = set(scene_context).difference(_SCENE_KEYS)
    if unknown:
        raise ValueError(f"scene_context contains unknown fields: {sorted(unknown)}")

    scene = copy.deepcopy(DEFAULT_SCENE_CONTEXT)
    scene.update(_json_safe_copy(dict(scene_context), label="scene_context"))

    candidates = scene["candidate_instances"]
    if not isinstance(candidates, list) or not all(
        isinstance(item, str) and item.strip() for item in candidates
    ):
        raise ValueError("candidate_instances must be a list of non-empty strings")

    resolved = scene["resolved_object_instance"]
    if resolved is not None and (
        not isinstance(resolved, str) or not resolved.strip()
    ):
        raise ValueError("resolved_object_instance must be null or a non-empty string")
    if resolved is not None and candidates and resolved not in candidates:
        raise ValueError("resolved_object_instance must be one of candidate_instances")

    for key in ("observations_available", "robot_pose_known", "obstacles_known"):
        if not isinstance(scene[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key in ("source_area_clear", "target_area_clear", "gripper_empty"):
        if scene[key] is not None and not isinstance(scene[key], bool):
            raise ValueError(f"{key} must be boolean or null")

    _assert_no_sensitive_data(scene, label="scene_context")
    return scene


def load_l1_workflow_knowledge(
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and integrity-check the frozen planner knowledge artifact."""

    artifact_path = Path(path) if path is not None else Path(__file__).with_name(
        KNOWLEDGE_FILENAME
    )
    if not artifact_path.is_file():
        raise WorkflowKnowledgeIntegrityError("L1 knowledge artifact is missing")
    try:
        raw = artifact_path.read_bytes()
    except OSError as exc:
        raise WorkflowKnowledgeIntegrityError(
            "L1 knowledge artifact cannot be read"
        ) from exc

    # Canonical LF bytes make the frozen artifact portable across Git
    # checkouts with core.autocrlf enabled while preserving content integrity.
    actual_hash = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if actual_hash != KNOWLEDGE_SHA256:
        raise WorkflowKnowledgeIntegrityError(
            f"L1 knowledge artifact SHA-256 mismatch: {actual_hash}"
        )
    try:
        artifact = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkflowKnowledgeIntegrityError(
            "L1 knowledge artifact is not valid UTF-8 JSON"
        ) from exc
    if not isinstance(artifact, dict):
        raise WorkflowKnowledgeIntegrityError("L1 knowledge root must be an object")
    if artifact.get("artifact_version") != KNOWLEDGE_ARTIFACT_VERSION:
        raise WorkflowKnowledgeIntegrityError("L1 knowledge version mismatch")
    if artifact.get("source_yaml_sha256") != SOURCE_YAML_SHA256:
        raise WorkflowKnowledgeIntegrityError("L1 source YAML hash mismatch")

    adapted = artifact.get("adapted_knowledge")
    if not isinstance(adapted, dict):
        raise WorkflowKnowledgeIntegrityError(
            "L1 adapted_knowledge must be an object"
        )
    try:
        build_l1_planner_context(adapted)
    except (KnowledgeValidationError, ValueError) as exc:
        raise WorkflowKnowledgeIntegrityError(
            f"L1 adapted knowledge is invalid: {type(exc).__name__}"
        ) from exc
    _assert_no_sensitive_data(artifact, label="L1 knowledge artifact")
    return copy.deepcopy(artifact)


def build_l1_planning_messages(
    knowledge: Mapping[str, Any],
    *,
    scene_context: Mapping[str, Any],
    allowed_skills: Collection[str],
) -> dict[str, Any]:
    """Build two structured messages and non-sensitive prompt metrics."""

    if not isinstance(knowledge, Mapping):
        raise ValueError("knowledge must be a mapping")
    adapted = knowledge.get("adapted_knowledge")
    if not isinstance(adapted, Mapping):
        raise ValueError("knowledge.adapted_knowledge must be a mapping")

    planner_context = build_l1_planner_context(adapted)
    scene = _normalize_scene_context(scene_context)
    skills = _normalize_allowed_skills(allowed_skills)

    system_content = (
        "You are the JCIIOT L1 plan-only planner. Return exactly one JSON object "
        "that conforms to L1 Plan Schema version 1.0. Use only the supplied skill "
        "names. Static SOP knowledge and runtime scene facts are separate sources. "
        "Never guess whether a near/far candidate is the target. If current evidence "
        "cannot uniquely resolve the object instance, return status=ambiguous, "
        "executable=false, plan=[], and place conditional steps only in "
        "candidate_plan. A formal non-empty plan is allowed only for status=ready. "
        "Never output low-level actions, trajectory, or score. Do not claim that any "
        "skill or physical task has already executed."
    )
    user_payload = {
        "schema": {
            "version": SCHEMA_VERSION,
            "sha256": SCHEMA_SHA256,
            "required_success_ids": [
                "correct_object_category",
                "inside_designated_area",
                "stable",
                "not_tipped",
                "in_bounds",
                "gripper_detached",
            ],
            "state_rules": {
                "ambiguous": {
                    "executable": False,
                    "plan": [],
                    "candidate_plan_may_be_nonempty": True,
                    "blocking_question_required": True,
                },
                "ready": {
                    "executable": True,
                    "resolved_object_instance_required": True,
                    "blocking_questions": 0,
                    "plan_must_be_nonempty": True,
                },
                "invalid": {
                    "executable": False,
                    "plan": [],
                    "candidate_plan": [],
                    "invalid_reasons_required": True,
                },
            },
        },
        "knowledge": planner_context,
        "allowed_skills": skills,
        "scene_context": scene,
        "request": {
            "mode": "plan_only",
            "execute_skills": False,
            "return_markdown": False,
            "return_reasoning": False,
        },
    }
    user_content = json.dumps(
        user_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    _assert_no_sensitive_data(messages, label="planner messages")
    return {
        "messages": messages,
        "system_message_chars": len(system_content),
        "user_message_chars": len(user_content),
        "knowledge_hash": KNOWLEDGE_SHA256,
        "schema_hash": SCHEMA_SHA256,
    }


def parse_l1_plan_response(response: object) -> dict[str, Any]:
    """Parse a mapping, strict JSON string, or one complete fenced JSON object."""

    if isinstance(response, Mapping):
        parsed = _json_safe_copy(dict(response), label="planner response")
    elif isinstance(response, str):
        stripped = response.strip()
        if not stripped:
            raise PlannerResponseError("planner response is empty")
        candidate = stripped
        fence = _MARKDOWN_JSON_RE.fullmatch(stripped)
        if fence is not None:
            candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise PlannerResponseError(
                "planner response is not one valid JSON object"
            ) from exc
    else:
        raise PlannerResponseError(
            "planner response must be a JSON object or JSON string"
        )
    if not isinstance(parsed, dict):
        raise PlannerResponseError("planner response JSON root must be an object")
    _assert_no_sensitive_data(parsed, label="planner response")
    return parsed


def _blocking_questions(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = plan.get("open_questions")
    if not isinstance(value, list):
        return []
    return [
        copy.deepcopy(dict(item))
        for item in value
        if isinstance(item, Mapping) and item.get("blocking") is True
    ]


def validate_l1_planner_output(
    plan: object,
    *,
    allowed_skills: Collection[str],
    scene_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Schema v1, semantic checks, scene evidence, and execution gate."""

    normalized_scene = (
        _normalize_scene_context(scene_context)
        if scene_context is not None
        else None
    )
    report = validate_l1_plan(plan, allowed_skills=allowed_skills)
    gate = execution_gate(plan, allowed_skills=allowed_skills)
    report_dict = report.to_dict()
    gate_dict = gate.to_dict()
    errors = list(report.errors)
    warnings = list(report.warnings)

    scene_consistent = True
    mapping = plan if isinstance(plan, Mapping) else {}
    task = mapping.get("task")
    task = task if isinstance(task, Mapping) else {}
    plan_resolved = task.get("resolved_object_instance")
    if normalized_scene is not None and mapping.get("status") == "ready":
        scene_resolved = normalized_scene["resolved_object_instance"]
        candidates = normalized_scene["candidate_instances"]
        if scene_resolved is None:
            scene_consistent = False
            errors.append(
                "ready plan is forbidden while scene object instance is unresolved"
            )
        elif plan_resolved != scene_resolved:
            scene_consistent = False
            errors.append(
                "plan resolved_object_instance does not match scene evidence"
            )
        elif candidates and plan_resolved not in candidates:
            scene_consistent = False
            errors.append(
                "plan resolved_object_instance is not a scene candidate"
            )

    report_dict["checks"]["scene_context_consistent"] = scene_consistent
    if not scene_consistent:
        report_dict["semantic_compliant"] = False
        report_dict["workflow_execution_allowed"] = False
        report_dict["steps_to_execute"] = []
        gate_dict = {
            "allowed": False,
            "reason_code": GateReasonCode.SEMANTIC_NONCOMPLIANT,
            "reasons": copy.deepcopy(errors),
            "steps": [],
        }

    return {
        "validation": report_dict,
        "gate": gate_dict,
        "blocking_questions": _blocking_questions(mapping),
        "errors": errors,
        "warnings": warnings,
    }


def _empty_pipeline_result(
    *,
    pipeline_status: str,
    knowledge_version: str = "",
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "pipeline_status": pipeline_status,
        "schema_version": SCHEMA_VERSION,
        "knowledge_version": knowledge_version,
        "raw_plan_received": False,
        "validation": {},
        "gate": {
            "allowed": False,
            "reason_code": GateReasonCode.INVALID_INPUT,
            "reasons": [],
            "steps": [],
        },
        "workflow_execution_allowed": False,
        "steps_to_execute": [],
        "candidate_plan": [],
        "blocking_questions": [],
        "errors": list(errors or []),
        "warnings": list(warnings or []),
        "provenance": {
            "knowledge_sha256": KNOWLEDGE_SHA256,
            "schema_sha256": SCHEMA_SHA256,
        },
    }


def run_l1_plan_pipeline(
    *,
    planner: Callable[[list[dict[str, str]]], object],
    scene_context: Mapping[str, Any],
    allowed_skills: Collection[str],
    execute: bool = False,
    knowledge_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the plan-only pipeline without importing or dispatching any skill.

    ``execute`` controls only the returned hand-off status. Even when True,
    this function never invokes a skill; a future approved caller would have
    to consume the validated formal steps separately.
    """

    try:
        knowledge = load_l1_workflow_knowledge(knowledge_path)
        adapted = knowledge["adapted_knowledge"]
        knowledge_version = str(adapted.get("knowledge_version", ""))
        message_bundle = build_l1_planning_messages(
            knowledge,
            scene_context=scene_context,
            allowed_skills=allowed_skills,
        )
    except (WorkflowKnowledgeIntegrityError, KnowledgeValidationError, ValueError) as exc:
        return _empty_pipeline_result(
            pipeline_status="planner_not_called",
            errors=[f"Pipeline input rejected: {type(exc).__name__}"],
        )

    result = _empty_pipeline_result(
        pipeline_status="planner_not_called",
        knowledge_version=knowledge_version,
    )
    result["provenance"].update(
        {
            "source_yaml_sha256": knowledge.get("source_yaml_sha256"),
            "system_message_chars": message_bundle["system_message_chars"],
            "user_message_chars": message_bundle["user_message_chars"],
        }
    )
    if not callable(planner):
        result["errors"].append("planner must be callable")
        return result

    try:
        response = planner(copy.deepcopy(message_bundle["messages"]))
    except Exception as exc:
        result["pipeline_status"] = "planner_error"
        result["errors"].append(f"Planner raised {type(exc).__name__}")
        return result

    result["raw_plan_received"] = response is not None
    try:
        parsed = parse_l1_plan_response(response)
    except (PlannerResponseError, ValueError):
        result["pipeline_status"] = "response_parse_error"
        result["errors"].append("Planner response could not be parsed safely")
        return result

    checked = validate_l1_planner_output(
        parsed,
        allowed_skills=allowed_skills,
        scene_context=scene_context,
    )
    validation = checked["validation"]
    gate = checked["gate"]
    result["validation"] = validation
    result["gate"] = gate
    result["workflow_execution_allowed"] = bool(gate.get("allowed"))
    result["steps_to_execute"] = (
        copy.deepcopy(gate.get("steps", [])) if gate.get("allowed") else []
    )
    candidate = parsed.get("candidate_plan")
    result["candidate_plan"] = (
        copy.deepcopy(candidate) if isinstance(candidate, list) else []
    )
    result["blocking_questions"] = checked["blocking_questions"]
    result["errors"] = checked["errors"]
    result["warnings"] = checked["warnings"]

    status = parsed.get("status")
    if not validation.get("schema_valid", False):
        result["pipeline_status"] = "schema_invalid"
    elif status == "invalid":
        result["pipeline_status"] = "blocked_invalid"
    elif not validation.get("semantic_compliant", False):
        result["pipeline_status"] = "semantic_noncompliant"
    elif status == "ambiguous":
        result["pipeline_status"] = "blocked_ambiguous"
    elif gate.get("allowed"):
        result["pipeline_status"] = (
            "ready_for_execution" if execute else "ready_not_executed"
        )
    else:
        result["pipeline_status"] = "semantic_noncompliant"

    return result


__all__ = [
    "DEFAULT_SCENE_CONTEXT",
    "KNOWLEDGE_ARTIFACT_VERSION",
    "KNOWLEDGE_FILENAME",
    "KNOWLEDGE_SHA256",
    "PlannerResponseError",
    "SOURCE_YAML_SHA256",
    "WorkflowKnowledgeIntegrityError",
    "build_l1_planning_messages",
    "load_l1_workflow_knowledge",
    "parse_l1_plan_response",
    "run_l1_plan_pipeline",
    "validate_l1_planner_output",
]
