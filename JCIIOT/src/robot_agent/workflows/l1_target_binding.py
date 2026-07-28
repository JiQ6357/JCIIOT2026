"""Deterministic, offline-only L1 execution-profile target binding.

This module converts an already validated, ready L1 Plan into explicit
candidate-bound execution inputs. It never imports or calls an environment,
policy, network client, or skill implementation, and it does not dispatch the
returned steps.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from robot_agent.workflows.l1_plan_schema_v1 import (
    DIAGNOSTIC_SKILL_SNAPSHOT,
    execution_gate,
)


EXECUTION_PROFILE_FILENAME = "l1_execution_profile_v1.json"
EXECUTION_PROFILE_VERSION = "1.0"
L1_EXECUTION_PROFILE_FILE_SHA256 = (
    "1d85819b5af01e413568811095a6d7d3c93078cec6edae9d9421120b5bd4dfce"
)
VALID_L1_CANDIDATES = (
    "line_5_container_h01_near",
    "line_5_container_h01_far",
)
_PROFILE_PATH = Path(__file__).with_name(EXECUTION_PROFILE_FILENAME)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_SECRET_RE = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|bearer)\s*[:=]\s*[\"']?"
    r"[A-Za-z0-9_.\-]{12,}"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)"
)
_FORBIDDEN_KEYS = frozenset(
    {"action", "action_20d", "actions", "score", "trajectory"}
)
_REQUIRED_PROFILE_FIELDS = frozenset(
    {
        "source_station",
        "source_mapping",
        "destination_station",
        "destination_mapping",
        "approach_target",
        "grasp_target",
        "object_name",
        "left_grasp_site",
        "right_grasp_site",
        "checkpoint_id",
        "checkpoint_sha256",
        "checkpoint_execution_coverage",
        "training_dataset_coverage",
        "policy_binding_mode",
        "success_checker_mode",
        "place_continuity_mode",
        "evidence_ids",
    }
)


class TargetBindingReasonCode:
    """Stable fail-closed reason codes."""

    PROFILE_VALID = "PROFILE_VALID"
    BOUND_SINGLE_EXECUTION_SUPPORTED_CANDIDATE = (
        "BOUND_SINGLE_EXECUTION_SUPPORTED_CANDIDATE"
    )
    BOUND_RUNTIME_SELECTED_SUPPORTED_CANDIDATE = (
        "BOUND_RUNTIME_SELECTED_SUPPORTED_CANDIDATE"
    )
    MULTIPLE_EXECUTION_SUPPORTED_CANDIDATES = (
        "MULTIPLE_EXECUTION_SUPPORTED_CANDIDATES"
    )
    SELECTED_INSTANCE_NOT_VALID = "SELECTED_INSTANCE_NOT_VALID"
    SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED = (
        "SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED"
    )
    EXECUTION_PROFILE_INCOMPLETE = "EXECUTION_PROFILE_INCOMPLETE"
    EXECUTION_PROFILE_HASH_MISMATCH = "EXECUTION_PROFILE_HASH_MISMATCH"
    TARGET_INSTANCE_BINDING_UNVERIFIED = "TARGET_INSTANCE_BINDING_UNVERIFIED"
    POLICY_TRAINING_COVERAGE_UNKNOWN = "POLICY_TRAINING_COVERAGE_UNKNOWN"
    GRASP_SITE_SUPPORT_MISSING = "GRASP_SITE_SUPPORT_MISSING"
    APPROACH_POSE_SUPPORT_MISSING = "APPROACH_POSE_SUPPORT_MISSING"
    PLAN_EXECUTION_GATE_BLOCKED = "PLAN_EXECUTION_GATE_BLOCKED"
    PLAN_INSTANCE_MISMATCH = "PLAN_INSTANCE_MISMATCH"
    INSTANCE_CONTINUITY_VIOLATION = "INSTANCE_CONTINUITY_VIOLATION"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    FORBIDDEN_EXECUTION_FIELD = "FORBIDDEN_EXECUTION_FIELD"
    BOUND_EXECUTION_INPUTS_READY = "BOUND_EXECUTION_INPUTS_READY"


@dataclass(frozen=True)
class ExecutionProfileValidationReport:
    valid: bool
    reason_code: str
    profile_version: str | None
    profile_content_sha256: str | None
    content_hash_verified: bool
    valid_candidates: tuple[str, ...] = ()
    execution_supported_candidates: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TargetBindingDecision:
    status: str
    selected_instance: str | None
    execution_profile_version: str | None
    reason_code: str
    reasons: tuple[str, ...] = ()
    evidence: tuple[dict[str, Any], ...] = ()
    safe_to_build_execution_inputs: bool = False
    blocking_unknowns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundExecutionPlan:
    status: str
    selected_instance: str | None
    execution_profile_version: str | None
    execution_profile_sha256: str | None
    reason_code: str
    reasons: tuple[str, ...] = ()
    steps_to_execute: tuple[dict[str, Any], ...] = ()
    binding_evidence: tuple[dict[str, Any], ...] = ()
    instance_continuity_valid: bool = False
    safe_to_dispatch: bool = False
    blocking_unknowns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _json_safe_copy(value: object, *, label: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc
    if _SECRET_RE.search(encoded):
        raise ValueError(f"{label} contains secret-like data")
    if _ABSOLUTE_PATH_RE.search(encoded):
        raise ValueError(f"{label} contains an absolute/private path")
    return copied


def _profile_content_sha256(profile: Mapping[str, Any]) -> str:
    copied = _json_safe_copy(dict(profile), label="execution_profile")
    provenance = copied.get("provenance")
    if not isinstance(provenance, dict):
        return ""
    provenance["profile_content_sha256"] = ""
    encoded = json.dumps(
        copied,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_vector(value: object, *, length: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == length
        and all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            for item in value
        )
    )


def _first_profile_reason(errors: list[tuple[str, str]]) -> str:
    return (
        errors[0][0]
        if errors
        else TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE
    )


def validate_l1_execution_profile(
    execution_profile: Mapping[str, Any],
) -> ExecutionProfileValidationReport:
    """Validate content integrity and all reviewed support claims."""

    errors: list[tuple[str, str]] = []
    warnings: list[str] = []
    if not isinstance(execution_profile, Mapping):
        return ExecutionProfileValidationReport(
            valid=False,
            reason_code=TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
            profile_version=None,
            profile_content_sha256=None,
            content_hash_verified=False,
            errors=("execution_profile must be a mapping",),
        )
    try:
        profile = _json_safe_copy(
            dict(execution_profile), label="execution_profile"
        )
    except ValueError as exc:
        return ExecutionProfileValidationReport(
            valid=False,
            reason_code=TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
            profile_version=None,
            profile_content_sha256=None,
            content_hash_verified=False,
            errors=(str(exc),),
        )

    version = profile.get("profile_version")
    if version != EXECUTION_PROFILE_VERSION:
        errors.append(
            (
                TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                "$.profile_version must equal 1.0",
            )
        )
    if profile.get("task_id") != "L1":
        errors.append(
            (
                TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                "$.task_id must equal L1",
            )
        )

    valid_candidates = profile.get("valid_candidates")
    valid_tuple = (
        tuple(valid_candidates)
        if isinstance(valid_candidates, list)
        and all(isinstance(item, str) for item in valid_candidates)
        else ()
    )
    if set(valid_tuple) != set(VALID_L1_CANDIDATES) or len(valid_tuple) != 2:
        errors.append(
            (
                TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                "$.valid_candidates must equal the reviewed L1 candidate set",
            )
        )

    supported = profile.get("execution_supported_candidates")
    supported_tuple = (
        tuple(supported)
        if isinstance(supported, list)
        and all(isinstance(item, str) for item in supported)
        else ()
    )
    if not supported_tuple or not set(supported_tuple).issubset(valid_tuple):
        errors.append(
            (
                TargetBindingReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
                "$.execution_supported_candidates must be a non-empty valid subset",
            )
        )

    profiles = profile.get("profiles")
    if not isinstance(profiles, dict) or set(profiles) != set(supported_tuple):
        errors.append(
            (
                TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                "$.profiles must contain exactly the execution-supported candidates",
            )
        )
        profiles = {}

    for instance_id in supported_tuple:
        item = profiles.get(instance_id)
        path = f"$.profiles.{instance_id}"
        if not isinstance(item, dict):
            errors.append(
                (
                    TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                    f"{path} must be an object",
                )
            )
            continue
        missing = sorted(_REQUIRED_PROFILE_FIELDS.difference(item))
        if missing:
            errors.append(
                (
                    TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                    f"{path} missing fields: {missing}",
                )
            )
        if item.get("object_name") != instance_id:
            errors.append(
                (
                    TargetBindingReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
                    f"{path}.object_name must equal the profile instance",
                )
            )
        if (
            item.get("source_station") != "Pick Station 2"
            or item.get("source_mapping") != "input_5"
            or item.get("destination_station") != "Place Station 3"
            or item.get("destination_mapping") != "output_4"
        ):
            errors.append(
                (
                    TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                    f"{path} station mappings are not the reviewed L1 route",
                )
            )
        approach = item.get("approach_target")
        if (
            not isinstance(approach, dict)
            or approach.get("support_status") != "verified"
            or approach.get("evidence_level") not in {"A", "B"}
            or not _finite_vector(approach.get("position_m"), length=3)
            or not isinstance(approach.get("yaw_rad"), (int, float))
            or not math.isfinite(float(approach.get("yaw_rad", math.nan)))
        ):
            errors.append(
                (
                    TargetBindingReasonCode.APPROACH_POSE_SUPPORT_MISSING,
                    f"{path}.approach_target lacks verified pose support",
                )
            )
        grasp = item.get("grasp_target")
        if (
            not isinstance(grasp, dict)
            or grasp.get("support_status") != "verified"
            or grasp.get("evidence_level") not in {"A", "B"}
            or not _finite_vector(
                grasp.get("initial_base_position_m"), length=3
            )
            or not isinstance(
                grasp.get("initial_base_yaw_rad"), (int, float)
            )
            or not math.isfinite(
                float(grasp.get("initial_base_yaw_rad", math.nan))
            )
        ):
            errors.append(
                (
                    TargetBindingReasonCode.APPROACH_POSE_SUPPORT_MISSING,
                    f"{path}.grasp_target lacks verified pose support",
                )
            )
        for site_key in ("left_grasp_site", "right_grasp_site"):
            value = item.get(site_key)
            if not isinstance(value, str) or value != f"{instance_id}_{site_key}":
                errors.append(
                    (
                        TargetBindingReasonCode.GRASP_SITE_SUPPORT_MISSING,
                        f"{path}.{site_key} is missing or inconsistent",
                    )
                )
        if item.get("policy_binding_mode") != "fixed_scene_execution_profile":
            errors.append(
                (
                    TargetBindingReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
                    f"{path}.policy_binding_mode must be fixed_scene_execution_profile",
                )
            )
        checkpoint_coverage = item.get("checkpoint_execution_coverage")
        training_coverage = item.get("training_dataset_coverage")
        if "verified" not in {checkpoint_coverage, training_coverage}:
            errors.append(
                (
                    TargetBindingReasonCode.POLICY_TRAINING_COVERAGE_UNKNOWN,
                    f"{path} has no verified checkpoint or training coverage",
                )
            )
        if training_coverage == "unknown":
            warnings.append(
                f"{instance_id}: direct training-dataset coverage remains unknown; "
                "checkpoint execution evidence supplies the support claim"
            )
        if (
            item.get("success_checker_mode")
            != "bimanual_fingerpad_contact_and_lift"
            or item.get("place_continuity_mode") != "backend_held_crate_name"
        ):
            errors.append(
                (
                    TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                    f"{path} success or place-continuity mode is incomplete",
                )
            )
        evidence_ids = item.get("evidence_ids")
        if (
            not isinstance(evidence_ids, list)
            or not evidence_ids
            or not all(isinstance(value, str) and value for value in evidence_ids)
        ):
            errors.append(
                (
                    TargetBindingReasonCode.EXECUTION_PROFILE_INCOMPLETE,
                    f"{path}.evidence_ids must be non-empty",
                )
            )

    provenance = profile.get("provenance")
    expected_content_hash = (
        provenance.get("profile_content_sha256")
        if isinstance(provenance, dict)
        else None
    )
    actual_content_hash = _profile_content_sha256(profile)
    content_hash_verified = (
        isinstance(expected_content_hash, str)
        and bool(_SHA256_RE.fullmatch(expected_content_hash))
        and expected_content_hash == actual_content_hash
    )
    if not content_hash_verified:
        errors.insert(
            0,
            (
                TargetBindingReasonCode.EXECUTION_PROFILE_HASH_MISMATCH,
                "$.provenance.profile_content_sha256 does not match profile content",
            ),
        )

    error_messages = tuple(dict.fromkeys(message for _, message in errors))
    return ExecutionProfileValidationReport(
        valid=not errors,
        reason_code=(
            TargetBindingReasonCode.PROFILE_VALID
            if not errors
            else _first_profile_reason(errors)
        ),
        profile_version=version if isinstance(version, str) else None,
        profile_content_sha256=(
            expected_content_hash
            if isinstance(expected_content_hash, str)
            else None
        ),
        content_hash_verified=content_hash_verified,
        valid_candidates=valid_tuple,
        execution_supported_candidates=supported_tuple,
        errors=error_messages,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def load_l1_execution_profile(
    path: Path | None = None,
) -> dict[str, Any]:
    """Load the frozen profile and verify both file and content hashes."""

    profile_path = path or _PROFILE_PATH
    raw = profile_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != L1_EXECUTION_PROFILE_FILE_SHA256:
        raise ValueError("L1 execution profile file SHA-256 mismatch")
    value = json.loads(raw.decode("utf-8"))
    report = validate_l1_execution_profile(value)
    if not report.valid:
        raise ValueError(
            "L1 execution profile validation failed: "
            + "; ".join(report.errors)
        )
    return value


def _unsupported_evidence(
    profile: Mapping[str, Any], instance_id: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    unsupported = profile.get("unsupported_candidates")
    item = (
        unsupported.get(instance_id)
        if isinstance(unsupported, Mapping)
        else None
    )
    reason_codes = (
        tuple(item.get("reason_codes", ()))
        if isinstance(item, Mapping)
        and isinstance(item.get("reason_codes"), list)
        else ()
    )
    unknowns = (
        tuple(item.get("blocking_unknowns", ()))
        if isinstance(item, Mapping)
        and isinstance(item.get("blocking_unknowns"), list)
        else ()
    )
    return reason_codes, unknowns


def resolve_l1_execution_candidate(
    *,
    valid_candidates: Collection[str],
    execution_profile: Mapping[str, Any],
    runtime_selection: str | None = None,
) -> TargetBindingDecision:
    """Resolve only from reviewed profile support, never names or distance."""

    report = validate_l1_execution_profile(execution_profile)
    if not report.valid:
        return TargetBindingDecision(
            status="invalid",
            selected_instance=None,
            execution_profile_version=report.profile_version,
            reason_code=report.reason_code,
            reasons=report.errors,
            safe_to_build_execution_inputs=False,
            blocking_unknowns=report.errors,
        )
    if (
        isinstance(valid_candidates, (str, bytes))
        or not isinstance(valid_candidates, Collection)
        or not all(
            isinstance(item, str) and item
            for item in valid_candidates
        )
    ):
        return TargetBindingDecision(
            status="invalid",
            selected_instance=None,
            execution_profile_version=report.profile_version,
            reason_code=TargetBindingReasonCode.SELECTED_INSTANCE_NOT_VALID,
            reasons=("valid_candidates must be a collection of candidate IDs",),
        )
    requested_valid = tuple(valid_candidates)
    if (
        len(set(requested_valid)) != len(requested_valid)
        or not set(requested_valid).issubset(report.valid_candidates)
    ):
        return TargetBindingDecision(
            status="invalid",
            selected_instance=None,
            execution_profile_version=report.profile_version,
            reason_code=TargetBindingReasonCode.SELECTED_INSTANCE_NOT_VALID,
            reasons=("valid_candidates are outside the reviewed profile set",),
        )

    supported = tuple(
        item
        for item in report.execution_supported_candidates
        if item in requested_valid
    )
    if runtime_selection is not None:
        if runtime_selection not in requested_valid:
            return TargetBindingDecision(
                status="invalid",
                selected_instance=None,
                execution_profile_version=report.profile_version,
                reason_code=TargetBindingReasonCode.SELECTED_INSTANCE_NOT_VALID,
                reasons=("runtime selection is not a valid candidate",),
            )
        if runtime_selection not in supported:
            reason_codes, unknowns = _unsupported_evidence(
                execution_profile, runtime_selection
            )
            reason_code = (
                reason_codes[0]
                if reason_codes
                else TargetBindingReasonCode.SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED
            )
            return TargetBindingDecision(
                status="unsupported",
                selected_instance=None,
                execution_profile_version=report.profile_version,
                reason_code=reason_code,
                reasons=(
                    "runtime selection is valid but not execution-supported",
                    *reason_codes,
                ),
                safe_to_build_execution_inputs=False,
                blocking_unknowns=unknowns,
            )
        item = execution_profile["profiles"][runtime_selection]
        return TargetBindingDecision(
            status="bound",
            selected_instance=runtime_selection,
            execution_profile_version=report.profile_version,
            reason_code=(
                TargetBindingReasonCode.BOUND_RUNTIME_SELECTED_SUPPORTED_CANDIDATE
            ),
            reasons=(
                "candidate bound from explicit runtime selection plus verified "
                "execution-profile support",
            ),
            evidence=tuple(
                {"evidence_id": evidence_id}
                for evidence_id in item["evidence_ids"]
            ),
            safe_to_build_execution_inputs=True,
        )

    if len(supported) == 1:
        selected = supported[0]
        item = execution_profile["profiles"][selected]
        return TargetBindingDecision(
            status="bound",
            selected_instance=selected,
            execution_profile_version=report.profile_version,
            reason_code=(
                TargetBindingReasonCode.BOUND_SINGLE_EXECUTION_SUPPORTED_CANDIDATE
            ),
            reasons=(
                "exactly one valid candidate has a complete reviewed execution "
                "profile; binding does not use name, distance, ordering, or defaults",
            ),
            evidence=tuple(
                {"evidence_id": evidence_id}
                for evidence_id in item["evidence_ids"]
            ),
            safe_to_build_execution_inputs=True,
        )
    if len(supported) > 1:
        return TargetBindingDecision(
            status="ambiguous",
            selected_instance=None,
            execution_profile_version=report.profile_version,
            reason_code=(
                TargetBindingReasonCode.MULTIPLE_EXECUTION_SUPPORTED_CANDIDATES
            ),
            reasons=("multiple candidates have verified execution profiles",),
            blocking_unknowns=("runtime selection is required",),
        )
    return TargetBindingDecision(
        status="unsupported",
        selected_instance=None,
        execution_profile_version=report.profile_version,
        reason_code=TargetBindingReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
        reasons=("no valid candidate has verified execution support",),
        blocking_unknowns=("TARGET_INSTANCE_BINDING_UNVERIFIED",),
    )


def _contains_forbidden_key(value: object) -> bool:
    if isinstance(value, Mapping):
        if any(key in _FORBIDDEN_KEYS for key in value):
            return True
        return any(_contains_forbidden_key(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def validate_instance_continuity(
    steps_to_execute: Collection[Mapping[str, Any]],
    *,
    selected_instance: str,
) -> tuple[bool, tuple[str, ...]]:
    """Check explicit selected/held object continuity across four L1 steps."""

    if (
        isinstance(steps_to_execute, (str, bytes))
        or not isinstance(steps_to_execute, Collection)
    ):
        return False, ("steps_to_execute must be a collection",)
    steps = list(steps_to_execute)
    if [step.get("skill") for step in steps] != [
        "move",
        "pick_up",
        "move",
        "place_down",
    ]:
        return False, ("bound L1 skill sequence is not move/pick_up/move/place_down",)
    checks = {
        "$[0].inputs.selected_instance": steps[0]
        .get("inputs", {})
        .get("selected_instance"),
        "$[1].inputs.object_name": steps[1]
        .get("inputs", {})
        .get("object_name"),
        "$[1].inputs.backend_held_object_expected": steps[1]
        .get("inputs", {})
        .get("backend_held_object_expected"),
        "$[2].inputs.held_object_expected": steps[2]
        .get("inputs", {})
        .get("held_object_expected"),
        "$[3].inputs.held_object_expected": steps[3]
        .get("inputs", {})
        .get("held_object_expected"),
    }
    errors = tuple(
        f"{path} must equal {selected_instance}"
        for path, value in checks.items()
        if value != selected_instance
    )
    return not errors, errors


def _blocked_plan(
    *,
    profile_version: str | None,
    profile_hash: str | None,
    reason_code: str,
    reasons: Collection[str],
    selected_instance: str | None = None,
    blocking_unknowns: Collection[str] = (),
) -> BoundExecutionPlan:
    return BoundExecutionPlan(
        status="blocked",
        selected_instance=selected_instance,
        execution_profile_version=profile_version,
        execution_profile_sha256=profile_hash,
        reason_code=reason_code,
        reasons=tuple(reasons),
        steps_to_execute=(),
        binding_evidence=(),
        instance_continuity_valid=False,
        safe_to_dispatch=False,
        blocking_unknowns=tuple(blocking_unknowns),
    )


def bind_l1_plan_to_execution_inputs(
    *,
    validated_plan: Mapping[str, Any],
    selected_instance: str,
    execution_profile: Mapping[str, Any],
) -> BoundExecutionPlan:
    """Build explicit offline inputs after every Plan and profile gate passes."""

    report = validate_l1_execution_profile(execution_profile)
    profile_hash = report.profile_content_sha256
    if not report.valid:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=report.reason_code,
            reasons=report.errors,
            blocking_unknowns=report.errors,
        )
    decision = resolve_l1_execution_candidate(
        valid_candidates=report.valid_candidates,
        execution_profile=execution_profile,
        runtime_selection=selected_instance,
    )
    if not decision.safe_to_build_execution_inputs:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=decision.reason_code,
            reasons=decision.reasons,
            blocking_unknowns=decision.blocking_unknowns,
        )
    if not isinstance(validated_plan, Mapping):
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_EXECUTION_GATE_BLOCKED,
            reasons=("validated_plan must be a mapping",),
            selected_instance=selected_instance,
        )
    try:
        plan = _json_safe_copy(dict(validated_plan), label="validated_plan")
    except ValueError as exc:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_EXECUTION_GATE_BLOCKED,
            reasons=(str(exc),),
            selected_instance=selected_instance,
        )
    if _contains_forbidden_key(plan):
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.FORBIDDEN_EXECUTION_FIELD,
            reasons=("Plan contains action, trajectory, or score fields",),
            selected_instance=selected_instance,
        )
    gate = execution_gate(
        plan, allowed_skills=DIAGNOSTIC_SKILL_SNAPSHOT
    )
    if not gate.allowed:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_EXECUTION_GATE_BLOCKED,
            reasons=(gate.reason_code, *gate.reasons),
            selected_instance=selected_instance,
        )
    task = plan.get("task")
    if (
        not isinstance(task, Mapping)
        or task.get("resolved_object_instance") != selected_instance
    ):
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_INSTANCE_MISMATCH,
            reasons=(
                "$.task.resolved_object_instance must equal selected_instance",
            ),
            selected_instance=selected_instance,
        )
    source_steps = plan.get("plan")
    if not isinstance(source_steps, list):
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_EXECUTION_GATE_BLOCKED,
            reasons=("$.plan must be an array",),
            selected_instance=selected_instance,
        )
    skills = [step.get("skill") for step in source_steps if isinstance(step, dict)]
    unknown = sorted(
        {
            value
            for value in skills
            if value not in DIAGNOSTIC_SKILL_SNAPSHOT
        }
    )
    if unknown:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.UNKNOWN_SKILL,
            reasons=(f"unknown skills: {unknown}",),
            selected_instance=selected_instance,
        )
    operational = [
        step
        for step in source_steps
        if isinstance(step, dict)
        and step.get("skill") in {"move", "pick_up", "place_down"}
    ]
    if [step.get("skill") for step in operational] != [
        "move",
        "pick_up",
        "move",
        "place_down",
    ]:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.PLAN_EXECUTION_GATE_BLOCKED,
            reasons=(
                "ready L1 Plan must contain one move/pick_up/move/place_down chain",
            ),
            selected_instance=selected_instance,
        )

    profile = execution_profile["profiles"][selected_instance]
    evidence = [
        {"evidence_id": value} for value in profile["evidence_ids"]
    ]
    profile_id = f"L1:{selected_instance}:v{report.profile_version}"
    bound_steps = [
        {
            "step": 1,
            "skill": "move",
            "purpose": operational[0]["purpose"],
            "inputs": {
                "target": profile["source_mapping"],
                "station": profile["source_station"],
                "source_mapping": profile["source_mapping"],
                "approach_target": copy.deepcopy(profile["approach_target"]),
                "selected_instance": selected_instance,
                "execution_profile_id": profile_id,
            },
            "binding_evidence": copy.deepcopy(evidence),
        },
        {
            "step": 2,
            "skill": "pick_up",
            "purpose": operational[1]["purpose"],
            "inputs": {
                "target": profile["source_mapping"],
                "source_mapping": profile["source_mapping"],
                "object_name": selected_instance,
                "grasp_target": copy.deepcopy(profile["grasp_target"]),
                "grasp_initial_base_pose": {
                    "position": copy.deepcopy(
                        profile["grasp_target"]["initial_base_position_m"]
                    ),
                    "orientation": [
                        0.0,
                        0.0,
                        profile["grasp_target"]["initial_base_yaw_rad"],
                    ],
                },
                "left_grasp_site": profile["left_grasp_site"],
                "right_grasp_site": profile["right_grasp_site"],
                "selected_instance": selected_instance,
                "backend_held_object_expected": selected_instance,
                "require_explicit_object_name": True,
                "execution_profile_id": profile_id,
            },
            "binding_evidence": copy.deepcopy(evidence),
        },
        {
            "step": 3,
            "skill": "move",
            "purpose": operational[2]["purpose"],
            "inputs": {
                "target": profile["destination_mapping"],
                "station": profile["destination_station"],
                "destination_mapping": profile["destination_mapping"],
                "held_object_expected": selected_instance,
                "execution_profile_id": profile_id,
            },
            "binding_evidence": copy.deepcopy(evidence),
        },
        {
            "step": 4,
            "skill": "place_down",
            "purpose": operational[3]["purpose"],
            "inputs": {
                "target": profile["destination_mapping"],
                "station": profile["destination_station"],
                "destination_mapping": profile["destination_mapping"],
                "held_object_expected": selected_instance,
                "verify_backend_held_object": True,
                "execution_profile_id": profile_id,
            },
            "binding_evidence": copy.deepcopy(evidence),
        },
    ]
    continuity_valid, continuity_errors = validate_instance_continuity(
        bound_steps, selected_instance=selected_instance
    )
    if not continuity_valid:
        return _blocked_plan(
            profile_version=report.profile_version,
            profile_hash=profile_hash,
            reason_code=TargetBindingReasonCode.INSTANCE_CONTINUITY_VIOLATION,
            reasons=continuity_errors,
            selected_instance=selected_instance,
        )
    return BoundExecutionPlan(
        status="bound",
        selected_instance=selected_instance,
        execution_profile_version=report.profile_version,
        execution_profile_sha256=profile_hash,
        reason_code=TargetBindingReasonCode.BOUND_EXECUTION_INPUTS_READY,
        reasons=(
            "offline execution inputs were deterministically bound; no skill "
            "was dispatched",
        ),
        steps_to_execute=tuple(bound_steps),
        binding_evidence=tuple(evidence),
        instance_continuity_valid=True,
        safe_to_dispatch=False,
        blocking_unknowns=(),
    )


__all__ = [
    "BoundExecutionPlan",
    "EXECUTION_PROFILE_FILENAME",
    "EXECUTION_PROFILE_VERSION",
    "ExecutionProfileValidationReport",
    "L1_EXECUTION_PROFILE_FILE_SHA256",
    "TargetBindingDecision",
    "TargetBindingReasonCode",
    "VALID_L1_CANDIDATES",
    "bind_l1_plan_to_execution_inputs",
    "load_l1_execution_profile",
    "resolve_l1_execution_candidate",
    "validate_instance_continuity",
    "validate_l1_execution_profile",
]
