"""Adapt reviewed L1 SOP knowledge into a minimal planner-safe data context.

The adapter performs no model call, environment access, policy loading, skill
execution, or path discovery. The caller must explicitly provide the reviewed
YAML path or an already parsed mapping.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from robot_agent.workflows.l1_plan_schema_v1 import (
    CANONICAL_OBJECT_CATEGORY,
    REQUIRED_OFFICIAL_VERIFICATION_IDS,
    normalize_object_category,
)


CONTEXT_VERSION = "1.1"

VALID_L1_CANDIDATE_INSTANCES = (
    "line_5_container_h01_near",
    "line_5_container_h01_far",
)


class KnowledgeValidationError(ValueError):
    """Controlled fail-closed error for incomplete or unsafe L1 knowledge."""


def _require_mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise KnowledgeValidationError(f"{path} must be a mapping")
    return value


def _require_nonempty_string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeValidationError(f"{path} must be a non-empty string")
    return value.strip()


def _canonical_mapping_hash(source: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(
            source,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise KnowledgeValidationError(
            f"knowledge mapping is not JSON-safe: {exc}"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _looks_absolute_or_private_path(value: str) -> bool:
    return bool(
        Path(value).is_absolute()
        or re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith("\\\\")
        or value.startswith("/Users/")
        or value.startswith("/home/")
    )


def load_l1_knowledge(path: str | Path) -> dict[str, Any]:
    """Load reviewed YAML from an explicit caller-supplied path.

    The path itself is not copied into returned knowledge or planner context.
    Missing files, YAML errors, non-mapping roots, and missing authority/task
    fields raise ``KnowledgeValidationError``.
    """

    source_path = Path(path)
    if not source_path.is_file():
        raise KnowledgeValidationError("reviewed L1 knowledge file does not exist")
    try:
        value = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise KnowledgeValidationError(
            f"reviewed L1 knowledge cannot be loaded: {type(exc).__name__}"
        ) from exc
    source = _require_mapping(value, "$")
    _require_nonempty_string(source.get("schema_version"), "$.schema_version")
    _require_mapping(source.get("task"), "$.task")
    authority = _require_mapping(source.get("authority"), "$.authority")
    _require_nonempty_string(
        authority.get("highest_priority_source"),
        "$.authority.highest_priority_source",
    )
    precedence = authority.get("precedence")
    if not isinstance(precedence, list) or not precedence:
        raise KnowledgeValidationError("$.authority.precedence must be non-empty")
    return copy.deepcopy(dict(source))


def _structured_open_questions(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    questions = source.get("open_questions")
    if not isinstance(questions, list) or not questions:
        raise KnowledgeValidationError("$.open_questions must be non-empty")
    structured: list[dict[str, Any]] = []
    question_specs = [
        (
            "runtime_candidate_selection",
            [
                "candidate is in the configured valid candidate set",
                "object category match",
                "current visibility or runtime metadata",
                "reachability evidence",
                "path and grasp safety evidence",
            ],
        ),
        (
            "placement_boundary_definition",
            [
                "authoritative Place Station 3 boundary",
                "output_4 runtime geometry",
            ],
        ),
        (
            "standby_mapping_authority",
            ["standby runtime ID", "platform scoring rule"],
        ),
        (
            "retry_policy_authority",
            ["official retry rule", "drop recovery rule"],
        ),
        (
            "policy_process_isolation_permission",
            ["official submission rule", "official technical guidance"],
        ),
        (
            "knowledge_artifact_location_permission",
            ["official allowed path", "repository protection rule"],
        ),
    ]
    for index, question in enumerate(questions):
        text = _require_nonempty_string(question, f"$.open_questions[{index}]")
        question_id, evidence = (
            question_specs[index]
            if index < len(question_specs)
            else (f"reviewed_open_question_{index + 1}", ["authoritative evidence"])
        )
        structured.append(
            {
                "id": question_id,
                "question": text,
                "blocking": True,
                "required_evidence": evidence,
            }
        )
    if not any(
        item["id"] == "runtime_candidate_selection"
        and item["blocking"] is True
        for item in structured
    ):
        raise KnowledgeValidationError(
            "runtime candidate selection must remain blocking"
        )
    return structured


def _official_requirements() -> list[dict[str, str]]:
    descriptions = {
        "correct_object_category": "确认搬运物体为蓝色中空塑料箱",
        "inside_designated_area": (
            "确认物体位于 Place Station 3 / output_4 指定区域内"
        ),
        "stable": "确认物体稳定放置",
        "not_tipped": "确认物体未倾倒",
        "in_bounds": "确认物体未越界",
        "gripper_detached": "确认夹爪与物体完全分离",
    }
    return [
        {
            "id": requirement_id,
            "description": descriptions[requirement_id],
            "authority": "official_sop_success",
        }
        for requirement_id in sorted(REQUIRED_OFFICIAL_VERIFICATION_IDS)
    ]


def adapt_l1_knowledge(source: Mapping[str, Any]) -> dict[str, Any]:
    """Convert reviewed source knowledge into a stable, auditable structure."""

    source = _require_mapping(source, "$")
    task = _require_mapping(source.get("task"), "$.task")
    authority = _require_mapping(source.get("authority"), "$.authority")
    scene = _require_mapping(source.get("scene"), "$.scene")
    objects = _require_mapping(scene.get("objects"), "$.scene.objects")
    destinations = _require_mapping(
        scene.get("destinations"), "$.scene.destinations"
    )
    source_station = _require_mapping(
        destinations.get("source"), "$.scene.destinations.source"
    )
    target_station = _require_mapping(
        destinations.get("target"), "$.scene.destinations.target"
    )
    constraints = _require_mapping(source.get("constraints"), "$.constraints")
    success = _require_mapping(source.get("success"), "$.success")

    official_description = _require_nonempty_string(
        objects.get("official_description"),
        "$.scene.objects.official_description",
    )
    canonical = normalize_object_category(official_description)
    if official_description.strip().casefold() == "blue, hollow plastic box":
        # Exact wording in the reviewed YAML source; this is not a broad alias.
        canonical = CANONICAL_OBJECT_CATEGORY
    if canonical != CANONICAL_OBJECT_CATEGORY:
        raise KnowledgeValidationError(
            "official object category is not blue_hollow_plastic_box"
        )

    source_name = _require_nonempty_string(
        source_station.get("official_name"),
        "$.scene.destinations.source.official_name",
    )
    source_mapping = _require_nonempty_string(
        source_station.get("runtime_id"),
        "$.scene.destinations.source.runtime_id",
    )
    target_name = _require_nonempty_string(
        target_station.get("official_name"),
        "$.scene.destinations.target.official_name",
    )
    target_mapping = _require_nonempty_string(
        target_station.get("runtime_id"),
        "$.scene.destinations.target.runtime_id",
    )
    if (source_name, source_mapping) != ("Pick Station 2", "input_5"):
        raise KnowledgeValidationError(
            "source must equal Pick Station 2 / input_5"
        )
    if (target_name, target_mapping) != ("Place Station 3", "output_4"):
        raise KnowledgeValidationError(
            "destination must equal Place Station 3 / output_4"
        )

    highest_authority = _require_nonempty_string(
        authority.get("highest_priority_source"),
        "$.authority.highest_priority_source",
    )
    precedence = authority.get("precedence")
    if not isinstance(precedence, list) or not precedence:
        raise KnowledgeValidationError("$.authority.precedence must be non-empty")
    precedence_values = [
        _require_nonempty_string(item, "$.authority.precedence[]")
        for item in precedence
    ]

    required_constraints = constraints.get("required")
    if not isinstance(required_constraints, list) or not required_constraints:
        raise KnowledgeValidationError("$.constraints.required must be non-empty")
    adapted_required: list[dict[str, str]] = []
    for index, item in enumerate(required_constraints):
        item_mapping = _require_mapping(item, f"$.constraints.required[{index}]")
        adapted_required.append(
            {
                "statement": _require_nonempty_string(
                    item_mapping.get("statement"),
                    f"$.constraints.required[{index}].statement",
                ),
                "source": _require_nonempty_string(
                    item_mapping.get("source"),
                    f"$.constraints.required[{index}].source",
                ),
            }
        )

    scoring = _require_mapping(
        success.get("runtime_scoring_facts"),
        "$.success.runtime_scoring_facts",
    )
    threshold = scoring.get("target_xy_distance_threshold_m")
    if threshold != 0.8:
        raise KnowledgeValidationError(
            "platform target distance threshold must be the reviewed 0.8 m"
        )

    candidates = objects.get("valid_candidate_instances")
    if not isinstance(candidates, list) or len(candidates) != 2:
        raise KnowledgeValidationError(
            "$.scene.objects.valid_candidate_instances must contain two candidates"
        )
    candidate_values = [
        _require_nonempty_string(item, "$.scene.objects.valid_candidate_instances[]")
        for item in candidates
    ]
    if tuple(candidate_values) != VALID_L1_CANDIDATE_INSTANCES:
        raise KnowledgeValidationError(
            "valid L1 candidate set must equal the reviewed near/far instances"
        )
    if objects.get("runtime_default_is_official_rule") is not False:
        raise KnowledgeValidationError(
            "runtime default must not be treated as an official selection rule"
        )
    if objects.get("evaluator_accepts_any_configured_candidate") is not True:
        raise KnowledgeValidationError(
            "evaluator must accept either configured L1 candidate"
        )
    if objects.get("evaluator_accepts_arbitrary_same_category_object") is not False:
        raise KnowledgeValidationError(
            "evaluator scope must remain limited to configured candidates"
        )
    if objects.get("official_unique_instance_required") is not False:
        raise KnowledgeValidationError(
            "knowledge must not require a unique official instance"
        )
    if objects.get("runtime_selection_required_before_execution") is not True:
        raise KnowledgeValidationError(
            "runtime candidate selection must be required before execution"
        )

    source_records = source.get("sources")
    if not isinstance(source_records, list) or not source_records:
        raise KnowledgeValidationError("$.sources must be non-empty")
    provenance_sources: list[dict[str, str]] = []
    for index, item in enumerate(source_records):
        record = _require_mapping(item, f"$.sources[{index}]")
        file_name = _require_nonempty_string(
            record.get("file"), f"$.sources[{index}].file"
        )
        if _looks_absolute_or_private_path(file_name):
            raise KnowledgeValidationError("absolute/private source path is forbidden")
        provenance_sources.append(
            {
                "file": file_name,
                "section": _require_nonempty_string(
                    record.get("section"), f"$.sources[{index}].section"
                ),
                "authority": _require_nonempty_string(
                    record.get("authority"), f"$.sources[{index}].authority"
                ),
            }
        )

    official_success = _official_requirements()
    official_ids = {item["id"] for item in official_success}
    if official_ids != REQUIRED_OFFICIAL_VERIFICATION_IDS:
        raise KnowledgeValidationError("official success requirements are incomplete")
    if "0.8" in json.dumps(official_success, ensure_ascii=False):
        raise KnowledgeValidationError(
            "0.8 m must not appear in official success requirements"
        )

    adapted = {
        "knowledge_version": _require_nonempty_string(
            source.get("schema_version"), "$.schema_version"
        ),
        "knowledge_hash_sha256": _canonical_mapping_hash(source),
        "task": {
            "id": _require_nonempty_string(task.get("id"), "$.task.id"),
            "level": _require_nonempty_string(task.get("level"), "$.task.level"),
            "objective": _require_nonempty_string(
                task.get("objective"), "$.task.objective"
            ),
        },
        "object": {
            "canonical_category": canonical,
            "display_name": "蓝色中空塑料箱",
            "valid_candidate_instances": candidate_values,
            "resolved_object_instance": None,
            "near_far_are_official_target_names": False,
            "official_unique_instance_required": False,
            "runtime_selection_required_before_execution": True,
            "both_candidates_allowed_by_task_config": True,
            "evaluator_accepts_any_configured_candidate": True,
            "evaluator_accepts_arbitrary_same_category_object": False,
            "default_object_map_is_selection_authority": False,
            "candidate_name_is_selection_authority": False,
        },
        "route": {
            "source_station": source_name,
            "source_mapping": source_mapping,
            "destination_station": target_name,
            "destination_mapping": target_mapping,
        },
        "authority": {
            "highest_priority_source": highest_authority,
            "precedence": precedence_values,
        },
        "required_constraints": adapted_required,
        "forbidden_assumptions": [
            "near/far are runtime candidates, not official target names",
            "do not select a candidate from the near/far name itself",
            "do not select a candidate from default_object_map alone",
            "do not treat arbitrary same-category scene objects as valid candidates",
            "do not treat the platform distance threshold as complete success",
        ],
        "official_success": official_success,
        "platform_scoring": {
            "target_xy_distance_threshold_m": threshold,
            "threshold_is_complete_success": False,
            "authority": _require_nonempty_string(
                scoring.get("source"),
                "$.success.runtime_scoring_facts.source",
            ),
        },
        "open_questions": _structured_open_questions(source),
        "provenance": {
            "authority": highest_authority,
            "sources": provenance_sources,
        },
    }
    _validate_adapted(adapted)
    return adapted


def _validate_adapted(adapted: Mapping[str, Any]) -> None:
    obj = _require_mapping(adapted.get("object"), "$.object")
    route = _require_mapping(adapted.get("route"), "$.route")
    authority = _require_mapping(adapted.get("authority"), "$.authority")
    provenance = _require_mapping(adapted.get("provenance"), "$.provenance")
    if obj.get("canonical_category") != CANONICAL_OBJECT_CATEGORY:
        raise KnowledgeValidationError("adapted canonical category is invalid")
    if obj.get("resolved_object_instance") is not None:
        raise KnowledgeValidationError(
            "knowledge must not resolve the runtime object instance"
        )
    if obj.get("near_far_are_official_target_names") is not False:
        raise KnowledgeValidationError("near/far official-target flag must be false")
    if tuple(obj.get("valid_candidate_instances", ())) != (
        VALID_L1_CANDIDATE_INSTANCES
    ):
        raise KnowledgeValidationError("adapted valid candidate set is invalid")
    if obj.get("official_unique_instance_required") is not False:
        raise KnowledgeValidationError("official unique-instance flag must be false")
    if obj.get("runtime_selection_required_before_execution") is not True:
        raise KnowledgeValidationError(
            "runtime candidate selection requirement is missing"
        )
    if obj.get("both_candidates_allowed_by_task_config") is not True:
        raise KnowledgeValidationError("task-config candidate semantics are invalid")
    if obj.get("evaluator_accepts_any_configured_candidate") is not True:
        raise KnowledgeValidationError("evaluator candidate semantics are invalid")
    if obj.get("evaluator_accepts_arbitrary_same_category_object") is not False:
        raise KnowledgeValidationError("evaluator scope is too broad")
    if obj.get("default_object_map_is_selection_authority") is not False:
        raise KnowledgeValidationError("default object map authority is invalid")
    if obj.get("candidate_name_is_selection_authority") is not False:
        raise KnowledgeValidationError("candidate-name authority is invalid")
    if (
        route.get("source_station"),
        route.get("source_mapping"),
        route.get("destination_station"),
        route.get("destination_mapping"),
    ) != ("Pick Station 2", "input_5", "Place Station 3", "output_4"):
        raise KnowledgeValidationError("adapted route mapping is invalid")
    _require_nonempty_string(
        authority.get("highest_priority_source"),
        "$.authority.highest_priority_source",
    )
    _require_nonempty_string(provenance.get("authority"), "$.provenance.authority")
    requirements = adapted.get("official_success")
    requirement_ids = {
        item.get("id")
        for item in requirements
        if isinstance(requirements, list) and isinstance(item, Mapping)
    } if isinstance(requirements, list) else set()
    if requirement_ids != REQUIRED_OFFICIAL_VERIFICATION_IDS:
        raise KnowledgeValidationError("official success ID set is invalid")
    if "0.8" in json.dumps(requirements, ensure_ascii=False):
        raise KnowledgeValidationError("0.8 m leaked into official_success")
    questions = adapted.get("open_questions")
    if not isinstance(questions, list) or not any(
        isinstance(item, Mapping)
        and item.get("id") == "runtime_candidate_selection"
        and item.get("blocking") is True
        for item in questions
    ):
        raise KnowledgeValidationError(
            "blocking runtime candidate selection question is missing"
        )


def build_l1_planner_context(
    adapted: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a minimal pure-data context suitable for a future planner."""

    adapted = _require_mapping(adapted, "$")
    _validate_adapted(adapted)
    context = {
        "context_version": CONTEXT_VERSION,
        "knowledge": {
            "version": adapted.get("knowledge_version"),
            "sha256": adapted.get("knowledge_hash_sha256"),
        },
        "task": copy.deepcopy(adapted.get("task")),
        "object": copy.deepcopy(adapted.get("object")),
        "route": copy.deepcopy(adapted.get("route")),
        "authority": copy.deepcopy(adapted.get("authority")),
        "required_constraints": copy.deepcopy(
            adapted.get("required_constraints")
        ),
        "forbidden_assumptions": copy.deepcopy(
            adapted.get("forbidden_assumptions")
        ),
        "official_success": copy.deepcopy(adapted.get("official_success")),
        "platform_scoring": copy.deepcopy(adapted.get("platform_scoring")),
        "open_questions": copy.deepcopy(adapted.get("open_questions")),
        "planning_policy": {
            "resolved_object_instance": None,
            "unresolved_instance_status": "ambiguous",
            "candidate_plan_executable": False,
            "official_unique_instance_required": False,
            "runtime_selection_required_before_execution": True,
            "selector_must_choose_from_valid_candidate_instances": True,
            "selector_evidence_dimensions": [
                "visibility",
                "reachability",
                "path_safety",
                "grasp_safety",
                "motion_cost",
            ],
            "candidate_name_selection_forbidden": True,
            "default_object_map_only_selection_forbidden": True,
            "planner_must_preserve_selector_result": True,
        },
        "provenance": {
            "authority": adapted.get("provenance", {}).get("authority"),
            "source_count": len(
                adapted.get("provenance", {}).get("sources", [])
            ),
        },
    }
    serialized = json.dumps(context, ensure_ascii=False)
    if re.search(r"(?i)(api[_ -]?key|authorization|bearer\s+)", serialized):
        raise KnowledgeValidationError("planner context contains secret-like fields")
    if re.search(r"[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/", serialized):
        raise KnowledgeValidationError("planner context contains an absolute path")
    return context


__all__ = [
    "CONTEXT_VERSION",
    "KnowledgeValidationError",
    "VALID_L1_CANDIDATE_INSTANCES",
    "adapt_l1_knowledge",
    "build_l1_planner_context",
    "load_l1_knowledge",
]
