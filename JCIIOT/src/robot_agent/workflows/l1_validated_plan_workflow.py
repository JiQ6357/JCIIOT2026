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

from robot_agent.workflows.l1_candidate_selector import (
    CandidateSelectionReasonCode,
    candidate_set_hash,
)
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
from robot_agent.workflows.l1_raw_plan_schema_v1 import (
    ProvenanceEnvelopeError,
    RAW_AMBIGUOUS_EXAMPLE,
    RAW_PLAN_STEP_FIELDS,
    RAW_REQUIRED_VERIFICATION_IDS,
    RAW_SCHEMA_SHA256,
    RAW_TOP_LEVEL_FIELDS,
    RawPlanSchemaIntegrityError,
    enrich_l1_plan_with_provenance,
    load_l1_raw_plan_schema,
    raw_response_sha256,
    validate_l1_raw_plan,
)


KNOWLEDGE_ARTIFACT_VERSION = "1.0"
L1_READY_PLAN_CONTRACT_VERSION = "1.1-exact-four-step"
L1_READY_FORMAL_SKILLS = ("move", "pick_up", "move", "place_down")
KNOWLEDGE_FILENAME = "l1_sop_knowledge_v1.json"
KNOWLEDGE_SHA256 = (
    "7e80b49ec8c7f661c02485485c5655d516309a784d835686c615c3262a297e7a"
)
SOURCE_YAML_SHA256 = (
    "16213533b53a5910e6cfa4e67e3c8f17de8b02a6d28a63f01a1fb81deb920ed8"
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
    "selection_reason_code": None,
    "selection_evidence": [],
    "selection_policy": {},
    "selected_at": None,
    "candidate_set_hash": None,
}

_SCENE_KEYS = frozenset(DEFAULT_SCENE_CONTEXT)
_SECRET_RE = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|bearer)\s*[:=]\s*[\"']?"
    r"[A-Za-z0-9_.\-]{12,}"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)"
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
    if scene["selection_reason_code"] is not None and (
        not isinstance(scene["selection_reason_code"], str)
        or not scene["selection_reason_code"].strip()
    ):
        raise ValueError("selection_reason_code must be null or non-empty string")
    if not isinstance(scene["selection_evidence"], list):
        raise ValueError("selection_evidence must be a list")
    if not isinstance(scene["selection_policy"], Mapping):
        raise ValueError("selection_policy must be a mapping")
    if scene["selected_at"] is not None and (
        not isinstance(scene["selected_at"], str)
        or not scene["selected_at"].strip()
    ):
        raise ValueError("selected_at must be null or non-empty string")
    if scene["candidate_set_hash"] is not None and (
        not isinstance(scene["candidate_set_hash"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", scene["candidate_set_hash"])
    ):
        raise ValueError("candidate_set_hash must be null or lowercase SHA-256")
    if resolved is not None:
        selected_reason_codes = {
            CandidateSelectionReasonCode.SELECTED_UNIQUE_ELIGIBLE,
            CandidateSelectionReasonCode.SELECTED_LOWEST_MOTION_COST,
            CandidateSelectionReasonCode.SELECTED_DETERMINISTIC_TIE_BREAK,
        }
        if scene["selection_reason_code"] not in selected_reason_codes:
            raise ValueError("resolved scene requires a selected reason code")
        if not scene["selection_evidence"]:
            raise ValueError("resolved scene requires selection evidence")
        if not scene["selection_policy"]:
            raise ValueError("resolved scene requires selection policy")
        if scene["candidate_set_hash"] != candidate_set_hash(candidates):
            raise ValueError("resolved scene candidate_set_hash mismatch")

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


def _build_l1_ready_plan_example() -> dict[str, Any]:
    """Derive the ready example from the frozen Raw Contract example."""

    value = copy.deepcopy(RAW_AMBIGUOUS_EXAMPLE)
    value["status"] = "ready"
    value["executable"] = True
    value["task"]["resolved_object_instance"] = (
        "line_5_container_h01_near"
    )
    value["assumptions"] = [
        (
            "The local deterministic selector resolved "
            "line_5_container_h01_near using the reviewed execution profile."
        ),
        "This is a Plan-only response; no physical action has been executed.",
    ]
    value["open_questions"] = []
    value["candidate_plan"] = []
    value["plan"] = [
        {
            "step": 1,
            "skill": "move",
            "purpose": (
                "Move to Pick Station 2 / input_5 using the reviewed near "
                "execution-profile approach target without grasping."
            ),
            "preconditions": [
                "selected_instance is line_5_container_h01_near.",
                "The reviewed near execution profile remains valid.",
            ],
            "success_checks": [
                "The source approach target is reached.",
                "The selected instance remains line_5_container_h01_near.",
            ],
            "failure_response": "Stop before grasping and report the failure.",
        },
        {
            "step": 2,
            "skill": "pick_up",
            "purpose": (
                "Grasp line_5_container_h01_near and confirm stable "
                "dual-gripper holding without using a legacy default."
            ),
            "preconditions": [
                "The robot is at the reviewed input_5 approach target.",
                "The object is line_5_container_h01_near, not far.",
            ],
            "success_checks": [
                "Both grippers stably hold line_5_container_h01_near.",
                "No legacy default or alternate instance was selected.",
            ],
            "failure_response": "Stop without transport and report the failure.",
        },
        {
            "step": 3,
            "skill": "move",
            "purpose": (
                "Move to Place Station 3 / output_4 while continuously "
                "holding line_5_container_h01_near."
            ),
            "preconditions": [
                "The held object is line_5_container_h01_near.",
                "Object selection is frozen and cannot be repeated.",
            ],
            "success_checks": [
                "The destination approach target is reached.",
                "The same near object remains held during transport.",
            ],
            "failure_response": "Stop transport safely and report the failure.",
        },
        {
            "step": 4,
            "skill": "place_down",
            "purpose": (
                "Place line_5_container_h01_near inside output_4 and fully "
                "release it without adding a fifth verification step."
            ),
            "preconditions": [
                "The robot is at Place Station 3 / output_4.",
                "The held object remains line_5_container_h01_near.",
            ],
            "success_checks": [
                "The object is inside the designated output_4 area.",
                "The object is stable, not tipped, and not out of bounds.",
                "Both grippers are fully detached from the object.",
            ],
            "failure_response": "Stop and report the placement failure.",
        },
    ]
    value["invalid_reasons"] = []
    return value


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
    valid_candidates = planner_context["object"]["valid_candidate_instances"]
    if set(scene["candidate_instances"]) != set(valid_candidates):
        raise ValueError(
            "scene candidate_instances must equal the configured valid candidate set"
        )
    skills = _normalize_allowed_skills(allowed_skills)
    raw_schema = load_l1_raw_plan_schema()
    ready_example = _build_l1_ready_plan_example()
    ready_report = validate_l1_raw_plan(
        ready_example,
        allowed_skills=skills,
    )
    if not (ready_report.schema_valid and ready_report.semantic_compliant):
        raise ValueError("L1 ready Plan prompt example failed Raw validation")

    system_content = (
        "You are the JCIIOT L1 plan-only planner. Return exactly one JSON object "
        "that conforms to the supplied Raw Plan Contract version 1.0. Output all "
        "ten required business fields and no undefined fields. Do not output "
        "provenance; the local system adds factual provenance after validation. "
        "Use open_questions objects with blocking=true when evidence is missing. "
        "Never use any alternative question field name. Every candidate_plan and "
        "plan step must contain step, skill, purpose, preconditions, success_checks, "
        "and failure_response. Put conditions in preconditions; never add a "
        "condition field. Both configured near/far instances are valid candidates; "
        "there is no unique official target instance to discover. "
        "resolved_object_instance means the candidate selected for this run by the "
        "local deterministic selector. If scene_context provides it, use exactly "
        "that instance and never replace it. Never select from the near/far name, "
        "default_object_map, or any object outside valid_candidate_instances. "
        "If scene_context has no selected instance, return status=ambiguous, "
        "executable=false, plan=[], and keep runtime_candidate_selection blocking. "
        "Put review-only conditional steps in candidate_plan. "
        "candidate_plan is never executable. A formal non-empty plan is allowed "
        "only for status=ready with a resolved instance and no blocking question. "
        "For this L1 ready plan, plan MUST contain EXACTLY 4 steps. "
        "The exact skill sequence MUST be: 1. move; 2. pick_up; 3. move; "
        "4. place_down. candidate_plan MUST be an empty array. Step numbers MUST "
        "be exactly 1, 2, 3, and 4 in that order. Do not omit, exchange, repeat, "
        "or add a step; no fifth step is allowed. No additional formal plan steps "
        "are allowed. A ready formal plan MUST NOT contain analyze_supply, "
        "knowledge_mgr, memory_mgr, read_document, record_trajectory, an unknown "
        "skill, or any additional observation, verification, audit, or recording "
        "skill step. Put prerequisite facts in assumptions or preconditions, "
        "in-step checks in success_checks, failures in failure_response, and final "
        "requirements in final_verification_requirements. Never model final "
        "verification as analyze_supply, knowledge retrieval as knowledge_mgr, or "
        "trajectory recording as record_trajectory. Step 1 move goes only to Pick "
        "Station 2 / input_5 using the near execution-profile approach target and "
        "does not grasp. Step 2 pick_up grasps line_5_container_h01_near, confirms "
        "stable dual-gripper holding, never uses a legacy default, and never selects "
        "far. Step 3 move goes to Place Station 3 / output_4 while retaining the "
        "same near held object and never reselects it. Step 4 place_down places in "
        "output_4, fully releases, and checks stable, not tipped, in bounds, and "
        "gripper detached without a fifth verification step. "
        "Never output actions, trajectory, score, reasoning, or execution claims."
    )
    user_payload = {
        "l1_ready_plan_contract": {
            "version": L1_READY_PLAN_CONTRACT_VERSION,
            "formal_step_count": len(L1_READY_FORMAL_SKILLS),
            "exact_skill_sequence": list(L1_READY_FORMAL_SKILLS),
            "candidate_plan": [],
            "complete_ready_example": ready_example,
        },
        "raw_plan_contract": {
            "version": SCHEMA_VERSION,
            "sha256": RAW_SCHEMA_SHA256,
            "required_top_level_fields": list(RAW_TOP_LEVEL_FIELDS),
            "task_fields": [
                "object_category",
                "source_station",
                "source_mapping",
                "destination_station",
                "destination_mapping",
                "resolved_object_instance",
            ],
            "object_category_fields": ["canonical", "display_name"],
            "open_question_fields": [
                "id",
                "question",
                "blocking",
                "required_evidence",
            ],
            "plan_step_fields": list(RAW_PLAN_STEP_FIELDS),
            "required_success_ids": list(RAW_REQUIRED_VERIFICATION_IDS),
            "verification_fields": ["id", "description", "authority"],
            "state_rules": {
                "ambiguous": {
                    "executable": False,
                    "plan": [],
                    "candidate_plan_may_be_nonempty": True,
                    "open_questions_requires_blocking_true": True,
                },
                "ready": {
                    "executable": True,
                    "resolved_object_instance_required": True,
                    "blocking_open_question_count": 0,
                    "plan_must_be_nonempty": True,
                },
                "invalid": {
                    "executable": False,
                    "plan": [],
                    "candidate_plan": [],
                    "invalid_reasons_required": True,
                },
            },
            "candidate_selection_rules": {
                "valid_candidate_instances": list(valid_candidates),
                "official_unique_instance_required": False,
                "resolved_instance_source": "local_deterministic_selector",
                "planner_may_replace_selector_result": False,
                "unselected_status": "ambiguous",
            },
            "forbidden_fields": [
                "provenance",
                "condition",
                "action",
                "actions",
                "trajectory",
                "score",
                "reasoning",
            ],
            "json_schema": raw_schema,
            "complete_ambiguous_example": copy.deepcopy(RAW_AMBIGUOUS_EXAMPLE),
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
        "raw_schema_hash": RAW_SCHEMA_SHA256,
        "raw_top_level_fields": list(RAW_TOP_LEVEL_FIELDS),
        "raw_plan_step_fields": list(RAW_PLAN_STEP_FIELDS),
        "raw_required_verification_ids": list(RAW_REQUIRED_VERIFICATION_IDS),
        "ambiguous_example": copy.deepcopy(RAW_AMBIGUOUS_EXAMPLE),
        "ready_plan_contract_version": L1_READY_PLAN_CONTRACT_VERSION,
        "ready_formal_skills": list(L1_READY_FORMAL_SKILLS),
        "ready_example": copy.deepcopy(ready_example),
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


def _blocking_open_questions(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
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
        "blocking_open_questions": _blocking_open_questions(mapping),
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
        "raw_response_sha256": None,
        "raw_validation": {},
        "persisted_plan": None,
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
        "open_questions": [],
        "blocking_open_questions": [],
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
    provenance_provider: Callable[[], Mapping[str, object]] | None = None,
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
    except (
        WorkflowKnowledgeIntegrityError,
        KnowledgeValidationError,
        RawPlanSchemaIntegrityError,
        ValueError,
    ) as exc:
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
        response_sha256 = raw_response_sha256(response)
    except ProvenanceEnvelopeError:
        result["pipeline_status"] = "response_parse_error"
        result["errors"].append("Planner response SHA-256 could not be computed")
        return result
    result["raw_response_sha256"] = response_sha256
    try:
        parsed = parse_l1_plan_response(response)
    except (PlannerResponseError, ValueError):
        result["pipeline_status"] = "response_parse_error"
        result["errors"].append("Planner response could not be parsed safely")
        return result

    candidate = parsed.get("candidate_plan")
    result["candidate_plan"] = (
        copy.deepcopy(candidate) if isinstance(candidate, list) else []
    )
    questions = parsed.get("open_questions")
    result["open_questions"] = (
        copy.deepcopy(questions) if isinstance(questions, list) else []
    )
    result["blocking_open_questions"] = _blocking_open_questions(parsed)

    raw_report = validate_l1_raw_plan(
        parsed,
        allowed_skills=allowed_skills,
    )
    result["raw_validation"] = raw_report.to_dict()
    result["errors"] = list(raw_report.errors)
    result["warnings"] = list(raw_report.warnings)
    if not raw_report.schema_valid:
        result["pipeline_status"] = "raw_schema_invalid"
        return result
    if not raw_report.semantic_compliant:
        result["pipeline_status"] = "raw_semantic_noncompliant"
        return result
    if provenance_provider is None or not callable(provenance_provider):
        result["pipeline_status"] = "provenance_incomplete"
        result["errors"].append("provenance_provider is required after Raw Plan validation")
        return result
    try:
        api_metadata = provenance_provider()
        persisted_plan = enrich_l1_plan_with_provenance(
            parsed,
            api_metadata=api_metadata,
            knowledge_sha256=KNOWLEDGE_SHA256,
            schema_sha256=SCHEMA_SHA256,
            raw_response_sha256=response_sha256,
            raw_schema_sha256=RAW_SCHEMA_SHA256,
        )
    except (ProvenanceEnvelopeError, TypeError, ValueError):
        result["pipeline_status"] = "provenance_incomplete"
        result["errors"].append("Factual provenance is incomplete or invalid")
        return result

    result["persisted_plan"] = copy.deepcopy(persisted_plan)
    checked = validate_l1_planner_output(
        persisted_plan,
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
    result["blocking_open_questions"] = checked["blocking_open_questions"]
    result["errors"] = checked["errors"]
    result["warnings"] = checked["warnings"]

    status = persisted_plan.get("status")
    if not validation.get("schema_valid", False):
        result["pipeline_status"] = "persisted_schema_invalid"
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
    "L1_READY_FORMAL_SKILLS",
    "L1_READY_PLAN_CONTRACT_VERSION",
    "PlannerResponseError",
    "ProvenanceEnvelopeError",
    "RAW_AMBIGUOUS_EXAMPLE",
    "RAW_PLAN_STEP_FIELDS",
    "RAW_REQUIRED_VERIFICATION_IDS",
    "RAW_SCHEMA_SHA256",
    "RAW_TOP_LEVEL_FIELDS",
    "SOURCE_YAML_SHA256",
    "WorkflowKnowledgeIntegrityError",
    "build_l1_planning_messages",
    "load_l1_workflow_knowledge",
    "parse_l1_plan_response",
    "run_l1_plan_pipeline",
    "enrich_l1_plan_with_provenance",
    "load_l1_raw_plan_schema",
    "raw_response_sha256",
    "validate_l1_raw_plan",
    "validate_l1_planner_output",
]
