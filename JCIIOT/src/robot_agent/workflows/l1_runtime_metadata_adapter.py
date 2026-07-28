"""Pure, fail-closed runtime metadata adaptation for the JCIIOT L1 task.

The adapter validates already-collected data and converts it to the candidate
observation contract. It does not import or call an environment, API, policy,
skill, thread, subprocess, or network client.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from robot_agent.workflows.l1_candidate_selector import candidate_set_hash
from robot_agent.workflows.l1_knowledge_adapter import (
    VALID_L1_CANDIDATE_INSTANCES,
)


METADATA_VERSION = "1.0"
ADAPTER_VERSION = "l1_runtime_metadata_adapter_v1"
GEOMETRIC_COST_POLICY_VERSION = "l1_geometric_cost_v1"
GEOMETRIC_COST_TYPE = "geometric_lower_bound"
GEOMETRIC_COST_METRIC = "euclidean_end_effector_to_object"

SUPPORTED_SOURCE_TYPES = frozenset({"mock", "environment_state", "scene_config"})
SUPPORTED_EVIDENCE_SOURCES = frozenset(
    {
        "configured_candidate_set",
        "runtime_object_state",
        "runtime_robot_state",
        "static_scene_definition",
        "visual_observation",
        "reachability_check",
        "collision_check",
        "grasp_clearance_check",
    }
)
EVIDENCE_QUALITY_LEVELS = frozenset(
    {"configured", "direct", "derived", "unknown"}
)

_TOP_LEVEL_KEYS = frozenset(
    {
        "metadata_version",
        "captured_at",
        "source_type",
        "coordinate_frame",
        "position_unit",
        "angle_unit",
        "robot",
        "objects",
        "provenance",
    }
)
_ROBOT_KEYS = frozenset(
    {
        "base_position",
        "base_quaternion",
        "end_effector_position",
        "end_effector_quaternion",
        "gripper_empty",
        "coordinate_frame",
        "position_unit",
    }
)
_OBJECT_KEYS = frozenset(
    {
        "instance_id",
        "category",
        "station",
        "mapping",
        "position",
        "quaternion",
        "visible",
        "visibility_confidence",
        "reachable",
        "path_clear",
        "grasp_area_clear",
        "evidence_source",
        "coordinate_frame",
        "position_unit",
    }
)
_PROVENANCE_KEYS = frozenset(
    {
        "source_file",
        "source_sha256",
        "collector_version",
        "capture_id",
    }
)
_SECRET_RE = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|bearer)\s*[:=]\s*[\"']?"
    r"[A-Za-z0-9_.\-]{12,}"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)"
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

_CATEGORY_ALIASES = {
    "blue hollow plastic box": "blue_hollow_plastic_box",
    "blue_hollow_plastic_box": "blue_hollow_plastic_box",
    "蓝色中空塑料箱": "blue_hollow_plastic_box",
}


class RuntimeMetadataReasonCode:
    """Stable high-level outcomes for validation and adaptation."""

    VALID = "VALID"
    INVALID_INPUT = "INVALID_INPUT"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    UNSUPPORTED_VERSION = "UNSUPPORTED_VERSION"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    INVALID_SOURCE_TYPE = "INVALID_SOURCE_TYPE"
    INVALID_COORDINATE_FRAME = "INVALID_COORDINATE_FRAME"
    INVALID_POSITION_UNIT = "INVALID_POSITION_UNIT"
    INVALID_ANGLE_UNIT = "INVALID_ANGLE_UNIT"
    INVALID_ROBOT_STATE = "INVALID_ROBOT_STATE"
    INVALID_OBJECT_STATE = "INVALID_OBJECT_STATE"
    DUPLICATE_INSTANCE_ID = "DUPLICATE_INSTANCE_ID"
    INVALID_PROVENANCE = "INVALID_PROVENANCE"
    CANDIDATE_SET_INVALID = "CANDIDATE_SET_INVALID"
    ADAPTATION_BLOCKED = "ADAPTATION_BLOCKED"


@dataclass(frozen=True)
class RuntimeMetadataValidationReport:
    valid: bool
    reason_code: str
    metadata_version: str | None
    source_type: str | None
    coordinate_frame: str | None
    position_unit: str | None
    captured_at: str | None
    checks: dict[str, bool]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    provenance_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason_code": self.reason_code,
            "metadata_version": self.metadata_version,
            "source_type": self.source_type,
            "coordinate_frame": self.coordinate_frame,
            "position_unit": self.position_unit,
            "captured_at": self.captured_at,
            "checks": copy.deepcopy(self.checks),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "candidate_ids": list(self.candidate_ids),
            "provenance_valid": self.provenance_valid,
        }


@dataclass(frozen=True)
class RuntimeMetadataAdaptationResult:
    success: bool
    reason_code: str
    validation_report: RuntimeMetadataValidationReport
    adapted_metadata: dict[str, Any]
    candidate_observations: dict[str, dict[str, Any]]
    scene_context: dict[str, Any]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason_code": self.reason_code,
            "validation_report": self.validation_report.to_dict(),
            "adapted_metadata": copy.deepcopy(self.adapted_metadata),
            "candidate_observations": copy.deepcopy(
                self.candidate_observations
            ),
            "scene_context": copy.deepcopy(self.scene_context),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _json_safe_copy(value: object, *, label: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc
    if _SECRET_RE.search(encoded):
        raise ValueError(f"{label} contains secret-like data")
    if _ABSOLUTE_PATH_RE.search(encoded):
        raise ValueError(f"{label} contains a private or absolute path")
    return copied


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _finite_vector(value: object, *, length: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != length:
        return None
    if not all(_is_finite_number(item) for item in value):
        return None
    return [float(item) for item in value]


def _valid_quaternion(value: object) -> tuple[list[float] | None, bool]:
    quaternion = _finite_vector(value, length=4)
    if quaternion is None:
        return None, False
    norm = math.sqrt(sum(component * component for component in quaternion))
    if norm == 0.0:
        return None, False
    return quaternion, math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4)


def _valid_timestamp(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def _normalized_optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_category(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    normalized = re.sub(r"[-_\s]+", " ", value.strip().casefold())
    aliases = {
        re.sub(r"[-_\s]+", " ", key.casefold()): canonical
        for key, canonical in _CATEGORY_ALIASES.items()
    }
    return aliases.get(normalized, "unknown")


def _first_reason_code(errors: list[tuple[str, str]]) -> str:
    return errors[0][0] if errors else RuntimeMetadataReasonCode.VALID


def validate_l1_runtime_metadata(
    metadata: object,
) -> RuntimeMetadataValidationReport:
    """Validate runtime metadata without raising on production input errors."""

    checks = {
        "input_mapping": False,
        "top_level_schema": False,
        "metadata_version": False,
        "captured_at": False,
        "source_type": False,
        "coordinate_frame": False,
        "position_unit": False,
        "angle_unit": False,
        "robot_state": False,
        "objects_nonempty": False,
        "object_states": False,
        "instance_ids_unique": False,
        "provenance": False,
        "sensitive_data_absent": False,
    }
    errors_with_codes: list[tuple[str, str]] = []
    warnings: list[str] = []
    metadata_version = None
    source_type = None
    coordinate_frame = None
    position_unit = None
    captured_at = None
    candidate_ids: list[str] = []

    if not isinstance(metadata, Mapping):
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_INPUT,
                "$: metadata must be a mapping",
            )
        )
        return RuntimeMetadataValidationReport(
            valid=False,
            reason_code=_first_reason_code(errors_with_codes),
            metadata_version=None,
            source_type=None,
            coordinate_frame=None,
            position_unit=None,
            captured_at=None,
            checks=checks,
            errors=tuple(message for _, message in errors_with_codes),
            warnings=(),
            candidate_ids=(),
            provenance_valid=False,
        )
    checks["input_mapping"] = True
    try:
        value = _json_safe_copy(dict(metadata), label="metadata")
        checks["sensitive_data_absent"] = True
    except ValueError as exc:
        errors_with_codes.append(
            (RuntimeMetadataReasonCode.INVALID_INPUT, str(exc))
        )
        value = dict(metadata)

    unknown = set(value).difference(_TOP_LEVEL_KEYS)
    missing = _TOP_LEVEL_KEYS.difference(value)
    if unknown or missing:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.SCHEMA_MISMATCH,
                f"$: top-level keys mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}",
            )
        )
    else:
        checks["top_level_schema"] = True

    raw_version = value.get("metadata_version")
    metadata_version = (
        raw_version.strip()
        if isinstance(raw_version, str) and raw_version.strip()
        else None
    )
    if metadata_version == METADATA_VERSION:
        checks["metadata_version"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.UNSUPPORTED_VERSION,
                f"$.metadata_version: expected {METADATA_VERSION!r}",
            )
        )

    raw_timestamp = value.get("captured_at")
    captured_at = (
        raw_timestamp.strip()
        if isinstance(raw_timestamp, str) and raw_timestamp.strip()
        else None
    )
    if _valid_timestamp(raw_timestamp):
        checks["captured_at"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_TIMESTAMP,
                "$.captured_at: timezone-aware ISO-8601 timestamp required",
            )
        )

    raw_source_type = value.get("source_type")
    source_type = (
        raw_source_type.strip()
        if isinstance(raw_source_type, str) and raw_source_type.strip()
        else None
    )
    if source_type in SUPPORTED_SOURCE_TYPES:
        checks["source_type"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_SOURCE_TYPE,
                "$.source_type: unsupported source type",
            )
        )

    raw_frame = value.get("coordinate_frame")
    coordinate_frame = (
        raw_frame.strip()
        if isinstance(raw_frame, str) and raw_frame.strip()
        else None
    )
    if coordinate_frame is not None:
        checks["coordinate_frame"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_COORDINATE_FRAME,
                "$.coordinate_frame: non-empty coordinate frame required",
            )
        )

    raw_position_unit = value.get("position_unit")
    position_unit = (
        raw_position_unit.strip()
        if isinstance(raw_position_unit, str) and raw_position_unit.strip()
        else None
    )
    if position_unit == "m":
        checks["position_unit"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_POSITION_UNIT,
                "$.position_unit: explicit unit 'm' required",
            )
        )

    if value.get("angle_unit") == "rad":
        checks["angle_unit"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_ANGLE_UNIT,
                "$.angle_unit: explicit unit 'rad' required",
            )
        )

    robot = value.get("robot")
    robot_valid = isinstance(robot, Mapping)
    if robot_valid:
        robot_unknown = set(robot).difference(_ROBOT_KEYS)
        robot_missing = {
            "base_position",
            "base_quaternion",
            "end_effector_position",
            "end_effector_quaternion",
            "gripper_empty",
        }.difference(robot)
        robot_valid = not robot_unknown and not robot_missing
    if robot_valid:
        base_position = _finite_vector(robot.get("base_position"), length=3)
        end_position = _finite_vector(
            robot.get("end_effector_position"), length=3
        )
        base_quaternion, base_unit = _valid_quaternion(
            robot.get("base_quaternion")
        )
        end_quaternion, end_unit = _valid_quaternion(
            robot.get("end_effector_quaternion")
        )
        robot_frame = robot.get("coordinate_frame", coordinate_frame)
        robot_unit = robot.get("position_unit", position_unit)
        gripper_empty = robot.get("gripper_empty")
        robot_valid = (
            base_position is not None
            and end_position is not None
            and base_quaternion is not None
            and end_quaternion is not None
            and (gripper_empty is None or isinstance(gripper_empty, bool))
            and isinstance(robot_frame, str)
            and bool(robot_frame.strip())
            and robot_unit == "m"
        )
        if robot_valid and (not base_unit or not end_unit):
            warnings.append(
                "$.robot: quaternion is non-zero but not normalized"
            )
    if robot_valid:
        checks["robot_state"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_ROBOT_STATE,
                "$.robot: invalid keys, pose, frame, unit, or gripper state",
            )
        )

    objects = value.get("objects")
    if isinstance(objects, list) and objects:
        checks["objects_nonempty"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                "$.objects: non-empty list required",
            )
        )
        objects = []

    all_objects_valid = bool(objects)
    seen_ids: set[str] = set()
    duplicates: set[str] = set()
    for index, item in enumerate(objects):
        path = f"$.objects[{index}]"
        item_valid = isinstance(item, Mapping)
        if not item_valid:
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                    f"{path}: object must be a mapping",
                )
            )
            all_objects_valid = False
            continue
        unknown_keys = set(item).difference(_OBJECT_KEYS)
        required_keys = {
            "instance_id",
            "category",
            "station",
            "mapping",
            "position",
            "quaternion",
            "visible",
            "visibility_confidence",
            "reachable",
            "path_clear",
            "grasp_area_clear",
            "evidence_source",
        }
        missing_keys = required_keys.difference(item)
        if unknown_keys or missing_keys:
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.SCHEMA_MISMATCH,
                    f"{path}: keys mismatch; missing={sorted(missing_keys)}, "
                    f"unknown={sorted(unknown_keys)}",
                )
            )
            item_valid = False
        instance_id = item.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id.strip():
            item_valid = False
        else:
            instance_id = instance_id.strip()
            candidate_ids.append(instance_id)
            if instance_id in seen_ids:
                duplicates.add(instance_id)
            seen_ids.add(instance_id)
        position = _finite_vector(item.get("position"), length=3)
        quaternion, quaternion_unit = _valid_quaternion(
            item.get("quaternion")
        )
        if position is None or quaternion is None:
            item_valid = False
        elif not quaternion_unit:
            warnings.append(f"{path}: quaternion is non-zero but not normalized")
        item_frame = item.get("coordinate_frame", coordinate_frame)
        item_unit = item.get("position_unit", position_unit)
        if (
            not isinstance(item_frame, str)
            or not item_frame.strip()
            or item_unit != "m"
        ):
            item_valid = False
        for key in ("visible", "reachable", "path_clear", "grasp_area_clear"):
            if item.get(key) is not None and not isinstance(item.get(key), bool):
                item_valid = False
        confidence = item.get("visibility_confidence")
        if confidence is not None and (
            not _is_finite_number(confidence)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            item_valid = False
        sources = item.get("evidence_source")
        if (
            not isinstance(sources, list)
            or not all(
                isinstance(source, str)
                and source in SUPPORTED_EVIDENCE_SOURCES
                for source in sources
            )
        ):
            item_valid = False
        if source_type == "scene_config" and isinstance(sources, list):
            if "runtime_object_state" in sources:
                errors_with_codes.append(
                    (
                        RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                        f"{path}: scene_config cannot claim runtime_object_state",
                    )
                )
                item_valid = False
        if item.get("reachable") is not None and (
            not isinstance(sources, list) or "reachability_check" not in sources
        ):
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                    f"{path}.reachable: reachability_check evidence required",
                )
            )
            item_valid = False
        if item.get("path_clear") is not None and (
            not isinstance(sources, list) or "collision_check" not in sources
        ):
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                    f"{path}.path_clear: collision_check evidence required",
                )
            )
            item_valid = False
        if item.get("grasp_area_clear") is not None and (
            not isinstance(sources, list)
            or "grasp_clearance_check" not in sources
        ):
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                    f"{path}.grasp_area_clear: grasp_clearance_check evidence required",
                )
            )
            item_valid = False
        if not item_valid:
            all_objects_valid = False
            errors_with_codes.append(
                (
                    RuntimeMetadataReasonCode.INVALID_OBJECT_STATE,
                    f"{path}: invalid object metadata",
                )
            )
    if all_objects_valid:
        checks["object_states"] = True
    if duplicates:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.DUPLICATE_INSTANCE_ID,
                f"$.objects: duplicate instance IDs {sorted(duplicates)}",
            )
        )
    else:
        checks["instance_ids_unique"] = True

    provenance = value.get("provenance")
    provenance_valid = isinstance(provenance, Mapping)
    if provenance_valid:
        provenance_valid = (
            set(provenance) == _PROVENANCE_KEYS
            and isinstance(provenance.get("collector_version"), str)
            and bool(provenance["collector_version"].strip())
            and isinstance(provenance.get("capture_id"), str)
            and bool(provenance["capture_id"].strip())
        )
        source_file = provenance.get("source_file")
        if source_file is not None:
            provenance_valid = (
                provenance_valid
                and isinstance(source_file, str)
                and bool(source_file.strip())
                and not _ABSOLUTE_PATH_RE.search(source_file)
                and ".." not in source_file.replace("\\", "/").split("/")
            )
        source_sha256 = provenance.get("source_sha256")
        if source_sha256 is not None:
            provenance_valid = (
                provenance_valid
                and isinstance(source_sha256, str)
                and bool(_SHA256_RE.fullmatch(source_sha256))
            )
    if provenance_valid:
        checks["provenance"] = True
    else:
        errors_with_codes.append(
            (
                RuntimeMetadataReasonCode.INVALID_PROVENANCE,
                "$.provenance: invalid or non-relative provenance fields",
            )
        )

    errors = tuple(dict.fromkeys(message for _, message in errors_with_codes))
    valid = not errors and all(checks.values())
    return RuntimeMetadataValidationReport(
        valid=valid,
        reason_code=(
            RuntimeMetadataReasonCode.VALID
            if valid
            else _first_reason_code(errors_with_codes)
        ),
        metadata_version=metadata_version,
        source_type=source_type,
        coordinate_frame=coordinate_frame,
        position_unit=position_unit,
        captured_at=captured_at,
        checks=checks,
        errors=errors,
        warnings=tuple(dict.fromkeys(warnings)),
        candidate_ids=tuple(candidate_ids),
        provenance_valid=provenance_valid,
    )


def estimate_l1_geometric_motion_cost(
    *,
    robot_position: object,
    object_position: object,
    policy: Mapping[str, object],
) -> float | None:
    """Return an auditable Euclidean lower bound, or null on incompatibility."""

    if not isinstance(policy, Mapping):
        return None
    required_policy = {
        "policy_version": GEOMETRIC_COST_POLICY_VERSION,
        "metric": GEOMETRIC_COST_METRIC,
        "cost_type": GEOMETRIC_COST_TYPE,
    }
    if any(policy.get(key) != value for key, value in required_policy.items()):
        return None
    robot_frame = policy.get("robot_coordinate_frame")
    object_frame = policy.get("object_coordinate_frame")
    robot_unit = policy.get("robot_position_unit")
    object_unit = policy.get("object_position_unit")
    if (
        not isinstance(robot_frame, str)
        or not robot_frame
        or robot_frame != object_frame
        or robot_unit != "m"
        or object_unit != "m"
        or robot_unit != object_unit
    ):
        return None
    robot = _finite_vector(robot_position, length=3)
    obj = _finite_vector(object_position, length=3)
    if robot is None or obj is None:
        return None
    distance = math.sqrt(
        sum((object_value - robot_value) ** 2 for robot_value, object_value in zip(robot, obj))
    )
    return distance if math.isfinite(distance) and distance >= 0.0 else None


def _normalize_valid_candidates(
    valid_candidates: Collection[str],
) -> tuple[str, ...]:
    if isinstance(valid_candidates, (str, bytes)) or not isinstance(
        valid_candidates, Collection
    ):
        raise ValueError("valid_candidates must be a non-empty collection")
    normalized: list[str] = []
    for item in valid_candidates:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("valid_candidates must contain non-empty strings")
        candidate = item.strip()
        if candidate in normalized:
            raise ValueError("valid_candidates must not contain duplicates")
        normalized.append(candidate)
    if set(normalized) != set(VALID_L1_CANDIDATE_INSTANCES):
        raise ValueError("valid_candidates must equal the reviewed L1 candidate set")
    return tuple(normalized)


def _quality_for_object(
    *, source_type: str, sources: list[str], value_available: bool
) -> str:
    if not value_available:
        return "unknown"
    if source_type == "environment_state" or any(
        source in sources
        for source in (
            "runtime_object_state",
            "visual_observation",
            "reachability_check",
            "collision_check",
            "grasp_clearance_check",
        )
    ):
        return "direct"
    if source_type in {"scene_config", "mock"}:
        return "configured"
    return "unknown"


def adapt_l1_runtime_metadata(
    metadata: Mapping[str, object],
    *,
    valid_candidates: Collection[str],
) -> RuntimeMetadataAdaptationResult:
    """Validate and deterministically adapt runtime metadata."""

    report = validate_l1_runtime_metadata(metadata)
    if not report.valid:
        return RuntimeMetadataAdaptationResult(
            success=False,
            reason_code=RuntimeMetadataReasonCode.ADAPTATION_BLOCKED,
            validation_report=report,
            adapted_metadata={},
            candidate_observations={},
            scene_context={},
            errors=report.errors,
            warnings=report.warnings,
        )
    try:
        valid = _normalize_valid_candidates(valid_candidates)
    except ValueError as exc:
        return RuntimeMetadataAdaptationResult(
            success=False,
            reason_code=RuntimeMetadataReasonCode.CANDIDATE_SET_INVALID,
            validation_report=report,
            adapted_metadata={},
            candidate_observations={},
            scene_context={},
            errors=(str(exc),),
            warnings=report.warnings,
        )

    value = _json_safe_copy(dict(metadata), label="metadata")
    robot = value["robot"]
    top_frame = value["coordinate_frame"]
    top_unit = value["position_unit"]
    robot_frame = robot.get("coordinate_frame", top_frame)
    robot_unit = robot.get("position_unit", top_unit)
    robot_position = robot["end_effector_position"]
    object_by_id = {item["instance_id"]: item for item in value["objects"]}
    outside_ids = sorted(set(object_by_id).difference(valid))
    observations: dict[str, dict[str, Any]] = {}
    cost_records: dict[str, dict[str, Any]] = {}

    for instance_id in valid:
        item = object_by_id.get(instance_id)
        if item is None:
            observations[instance_id] = {
                "instance_id": instance_id,
                "category_match": None,
                "station_match": None,
                "visible": None,
                "visibility_confidence": None,
                "reachable": None,
                "path_clear": None,
                "grasp_area_clear": None,
                "estimated_motion_cost": None,
                "evidence_source": ["configured_candidate_set"],
                "observation_timestamp": value["captured_at"],
                "coordinate_frame": top_frame,
                "position_unit": top_unit,
                "cost_type": None,
                "evidence_quality": {
                    "category_match": "unknown",
                    "station_match": "unknown",
                    "visible": "unknown",
                    "safety": "unknown",
                    "motion_cost": "unknown",
                },
                "motion_cost_details": None,
            }
            cost_records[instance_id] = {
                "computed": False,
                "reason": "candidate object metadata missing",
                "cost_type": None,
            }
            continue

        derived_sources = ["configured_candidate_set", *item["evidence_source"]]
        if value["source_type"] == "environment_state":
            derived_sources.append("runtime_robot_state")
        sources = list(dict.fromkeys(derived_sources))
        category_value = _normalized_optional_string(item["category"])
        canonical_category = _normalize_category(category_value)
        category_match = (
            None
            if category_value is None
            else canonical_category == "blue_hollow_plastic_box"
        )
        station_value = _normalized_optional_string(item["station"])
        mapping_value = _normalized_optional_string(item["mapping"])
        station_match = (
            None
            if station_value is None or mapping_value is None
            else (
                station_value.casefold() == "pick station 2".casefold()
                and mapping_value.casefold() == "input_5"
            )
        )
        object_frame = item.get("coordinate_frame", top_frame)
        object_unit = item.get("position_unit", top_unit)
        cost_policy = {
            "policy_version": GEOMETRIC_COST_POLICY_VERSION,
            "metric": GEOMETRIC_COST_METRIC,
            "cost_type": GEOMETRIC_COST_TYPE,
            "robot_coordinate_frame": robot_frame,
            "object_coordinate_frame": object_frame,
            "robot_position_unit": robot_unit,
            "object_position_unit": object_unit,
        }
        cost = estimate_l1_geometric_motion_cost(
            robot_position=robot_position,
            object_position=item["position"],
            policy=cost_policy,
        )
        cost_details = {
            "computed": cost is not None,
            "formula": "sqrt(sum((object_position[i]-end_effector_position[i])^2))",
            "metric": GEOMETRIC_COST_METRIC,
            "cost_type": GEOMETRIC_COST_TYPE if cost is not None else None,
            "robot_position": copy.deepcopy(robot_position),
            "object_position": copy.deepcopy(item["position"]),
            "robot_coordinate_frame": robot_frame,
            "object_coordinate_frame": object_frame,
            "robot_position_unit": robot_unit,
            "object_position_unit": object_unit,
            "result": cost,
            "limitation": (
                "geometric lower bound only; not a reachability or collision result"
            ),
        }
        if cost is None:
            if robot_frame != object_frame:
                cost_details["reason"] = "coordinate_frame_mismatch"
            elif robot_unit != object_unit:
                cost_details["reason"] = "position_unit_mismatch"
            else:
                cost_details["reason"] = "invalid_geometric_input"
        cost_records[instance_id] = cost_details
        safety_available = all(
            item[key] is not None
            for key in ("reachable", "path_clear", "grasp_area_clear")
        )
        observations[instance_id] = {
            "instance_id": instance_id,
            "category_match": category_match,
            "station_match": station_match,
            "visible": item["visible"],
            "visibility_confidence": item["visibility_confidence"],
            "reachable": item["reachable"],
            "path_clear": item["path_clear"],
            "grasp_area_clear": item["grasp_area_clear"],
            "estimated_motion_cost": cost,
            "evidence_source": sources,
            "observation_timestamp": value["captured_at"],
            "coordinate_frame": (
                object_frame if object_frame == robot_frame else None
            ),
            "position_unit": (
                object_unit if object_unit == robot_unit else None
            ),
            "cost_type": GEOMETRIC_COST_TYPE if cost is not None else None,
            "evidence_quality": {
                "category_match": _quality_for_object(
                    source_type=value["source_type"],
                    sources=sources,
                    value_available=category_match is not None,
                ),
                "station_match": _quality_for_object(
                    source_type=value["source_type"],
                    sources=sources,
                    value_available=station_match is not None,
                ),
                "visible": _quality_for_object(
                    source_type=value["source_type"],
                    sources=sources,
                    value_available=item["visible"] is not None,
                ),
                "safety": (
                    "direct"
                    if safety_available
                    and {
                        "reachability_check",
                        "collision_check",
                        "grasp_clearance_check",
                    }.issubset(sources)
                    else "unknown"
                ),
                "motion_cost": "derived" if cost is not None else "unknown",
            },
            "motion_cost_details": cost_details,
        }

    scene_context = build_l1_scene_context_from_metadata(
        {
            "adapter_version": ADAPTER_VERSION,
            "captured_at": value["captured_at"],
            "robot": copy.deepcopy(robot),
            "candidate_observations": observations,
        },
        valid_candidates=valid,
    )
    warnings = list(report.warnings)
    if outside_ids:
        warnings.append(
            "objects outside the configured candidate set were retained as "
            "non-candidates and never adapted for selection"
        )
    adapted = {
        "adapter_version": ADAPTER_VERSION,
        "metadata_version": METADATA_VERSION,
        "captured_at": value["captured_at"],
        "source_type": value["source_type"],
        "coordinate_frame": top_frame,
        "position_unit": top_unit,
        "angle_unit": value["angle_unit"],
        "valid_candidates": list(valid),
        "candidate_set_hash": candidate_set_hash(valid),
        "outside_candidate_ids": outside_ids,
        "robot": copy.deepcopy(robot),
        "candidate_observations": observations,
        "geometric_motion_cost": {
            "policy_version": GEOMETRIC_COST_POLICY_VERSION,
            "metric": GEOMETRIC_COST_METRIC,
            "cost_type": GEOMETRIC_COST_TYPE,
            "records": cost_records,
        },
        "provenance": copy.deepcopy(value["provenance"]),
    }
    return RuntimeMetadataAdaptationResult(
        success=True,
        reason_code=RuntimeMetadataReasonCode.VALID,
        validation_report=report,
        adapted_metadata=adapted,
        candidate_observations=observations,
        scene_context=scene_context,
        errors=(),
        warnings=tuple(warnings),
    )


def build_l1_candidate_observations(
    adapted_metadata: Mapping[str, object],
) -> dict[str, dict[str, Any]]:
    """Return a defensive copy of validated candidate observations."""

    if not isinstance(adapted_metadata, Mapping):
        raise ValueError("adapted_metadata must be a mapping")
    if adapted_metadata.get("adapter_version") != ADAPTER_VERSION:
        raise ValueError("adapted_metadata adapter version mismatch")
    observations = adapted_metadata.get("candidate_observations")
    if not isinstance(observations, Mapping) or not observations:
        raise ValueError("adapted_metadata candidate observations are missing")
    copied = _json_safe_copy(
        dict(observations), label="candidate_observations"
    )
    if set(copied) != set(VALID_L1_CANDIDATE_INSTANCES):
        raise ValueError("candidate observation keys do not match L1 valid set")
    return copied


def build_l1_scene_context_from_metadata(
    adapted_metadata: Mapping[str, object],
    *,
    valid_candidates: Collection[str],
) -> dict[str, Any]:
    """Build an unresolved, non-executable scene context from metadata only."""

    valid = _normalize_valid_candidates(valid_candidates)
    if not isinstance(adapted_metadata, Mapping):
        raise ValueError("adapted_metadata must be a mapping")
    robot = adapted_metadata.get("robot")
    gripper_empty = (
        robot.get("gripper_empty") if isinstance(robot, Mapping) else None
    )
    return {
        "observations_available": True,
        "candidate_instances": list(valid),
        "resolved_object_instance": None,
        "source_area_clear": None,
        "target_area_clear": None,
        "robot_pose_known": isinstance(robot, Mapping),
        "gripper_empty": gripper_empty,
        "obstacles_known": False,
        "selection_reason_code": None,
        "selection_evidence": [],
        "selection_policy": {},
        "selected_at": None,
        "candidate_set_hash": None,
    }


def runtime_metadata_payload_sha256(metadata: Mapping[str, object]) -> str:
    """Hash a canonical, validated JSON-compatible metadata payload."""

    copied = _json_safe_copy(dict(metadata), label="metadata")
    encoded = json.dumps(
        copied,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ADAPTER_VERSION",
    "EVIDENCE_QUALITY_LEVELS",
    "GEOMETRIC_COST_METRIC",
    "GEOMETRIC_COST_POLICY_VERSION",
    "GEOMETRIC_COST_TYPE",
    "METADATA_VERSION",
    "RuntimeMetadataAdaptationResult",
    "RuntimeMetadataReasonCode",
    "RuntimeMetadataValidationReport",
    "SUPPORTED_EVIDENCE_SOURCES",
    "SUPPORTED_SOURCE_TYPES",
    "adapt_l1_runtime_metadata",
    "build_l1_candidate_observations",
    "build_l1_scene_context_from_metadata",
    "estimate_l1_geometric_motion_cost",
    "runtime_metadata_payload_sha256",
    "validate_l1_runtime_metadata",
]
