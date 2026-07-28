"""Fail-closed L1 dispatch preparation without implicit execution.

The module validates a persisted L1 Plan, binds it to the reviewed execution
profile, separates workflow-only evidence from the inputs accepted by current
skills, and produces an explicit dispatch authorization decision.  It imports
no environment, policy, core, or skill implementation.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .l1_plan_schema_v1 import execution_gate, validate_l1_plan
from .l1_target_binding import (
    L1_EXECUTION_PROFILE_FILE_SHA256,
    TargetBindingReasonCode,
    bind_l1_plan_to_execution_inputs,
    resolve_l1_execution_candidate,
    validate_l1_execution_profile,
)


DISPATCH_VERSION = "1.0"
_PROFILE_PATH = Path(__file__).with_name("l1_execution_profile_v1.json")
_FORBIDDEN_KEYS = frozenset(
    {"action", "action_20d", "actions", "score", "trajectory"}
)
_OPERATIONAL_SKILLS = ("move", "pick_up", "move", "place_down")
_VERIFIED_POLICY_BINDING_MODE = "fixed_scene_execution_profile"


class DispatchStatus:
    INVALID_INPUT = "INVALID_INPUT"
    PLAN_SCHEMA_INVALID = "PLAN_SCHEMA_INVALID"
    PLAN_SEMANTIC_NONCOMPLIANT = "PLAN_SEMANTIC_NONCOMPLIANT"
    PLAN_NOT_READY = "PLAN_NOT_READY"
    EXECUTION_GATE_BLOCKED = "EXECUTION_GATE_BLOCKED"
    PROFILE_INTEGRITY_FAILED = "PROFILE_INTEGRITY_FAILED"
    PROFILE_INVALID = "PROFILE_INVALID"
    TARGET_BINDING_BLOCKED = "TARGET_BINDING_BLOCKED"
    INSTANCE_CONTINUITY_VIOLATION = "INSTANCE_CONTINUITY_VIOLATION"
    SKILL_INPUT_SCHEMA_INVALID = "SKILL_INPUT_SCHEMA_INVALID"
    READY_NOT_DISPATCHED = "READY_NOT_DISPATCHED"
    DISPATCHER_NOT_PROVIDED = "DISPATCHER_NOT_PROVIDED"
    DISPATCH_AUTHORIZED = "DISPATCH_AUTHORIZED"
    DISPATCH_FAILED = "DISPATCH_FAILED"


class DispatchReasonCode:
    AMBIGUOUS_PLAN_NOT_DISPATCHABLE = "AMBIGUOUS_PLAN_NOT_DISPATCHABLE"
    CANDIDATE_PLAN_NOT_DISPATCHABLE = "CANDIDATE_PLAN_NOT_DISPATCHABLE"
    EXECUTION_PROFILE_HASH_MISMATCH = "EXECUTION_PROFILE_HASH_MISMATCH"
    SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED = (
        "SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED"
    )
    TARGET_INSTANCE_BINDING_UNVERIFIED = "TARGET_INSTANCE_BINDING_UNVERIFIED"
    POLICY_BINDING_MODE_UNVERIFIED = "POLICY_BINDING_MODE_UNVERIFIED"
    APPROACH_POSE_SUPPORT_MISSING = "APPROACH_POSE_SUPPORT_MISSING"
    GRASP_SITE_SUPPORT_MISSING = "GRASP_SITE_SUPPORT_MISSING"
    CHECKPOINT_SUPPORT_MISSING = "CHECKPOINT_SUPPORT_MISSING"
    INSTANCE_CONTINUITY_VIOLATION = "INSTANCE_CONTINUITY_VIOLATION"
    LEGACY_DEFAULT_BINDING_FORBIDDEN = "LEGACY_DEFAULT_BINDING_FORBIDDEN"
    SKILL_INPUT_MISSING = "SKILL_INPUT_MISSING"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    DISPATCH_DISABLED = "DISPATCH_DISABLED"
    DISPATCHER_NOT_PROVIDED = "DISPATCHER_NOT_PROVIDED"
    READY_FOR_CONTROLLED_DISPATCH = "READY_FOR_CONTROLLED_DISPATCH"
    INVALID_INPUT = "INVALID_INPUT"
    PLAN_SCHEMA_INVALID = "PLAN_SCHEMA_INVALID"
    PLAN_SEMANTIC_NONCOMPLIANT = "PLAN_SEMANTIC_NONCOMPLIANT"
    EXECUTION_GATE_BLOCKED = "EXECUTION_GATE_BLOCKED"
    PROFILE_INVALID = "PROFILE_INVALID"
    FORBIDDEN_EXECUTION_FIELD = "FORBIDDEN_EXECUTION_FIELD"
    DISPATCHER_ERROR = "DISPATCHER_ERROR"


@dataclass(frozen=True)
class DispatchInputValidationReport:
    valid: bool
    status: str
    reason_code: str
    selected_instance: str | None
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    plan_validation: dict[str, Any] = field(default_factory=dict)
    execution_gate: dict[str, Any] = field(default_factory=dict)
    profile_validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchPreparationResult:
    prepared: bool
    status: str
    reason_code: str
    selected_instance: str | None
    bound_execution_plan: dict[str, Any] | None = None
    executable_steps: tuple[dict[str, Any], ...] = ()
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchAuthorization:
    dispatch_authorized: bool
    status: str
    reason_code: str
    selected_instance: str | None
    bound_execution_plan: dict[str, Any] | None = None
    executable_steps: tuple[dict[str, Any], ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SafeDispatchResult:
    dispatch_authorized: bool
    dispatcher_called: bool
    status: str
    reason_code: str
    selected_instance: str | None
    bound_execution_plan: dict[str, Any] | None = None
    executable_steps: tuple[dict[str, Any], ...] = ()
    dispatcher_result: Any = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _json_copy(value: object, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be strict JSON data") from exc


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contains_forbidden_key(value: object) -> bool:
    if isinstance(value, Mapping):
        if any(key in _FORBIDDEN_KEYS for key in value):
            return True
        return any(_contains_forbidden_key(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _coerce_allowed_skills(value: Collection[str]) -> frozenset[str] | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Collection):
        return None
    result = frozenset(item for item in value if isinstance(item, str) and item)
    if not result or len(result) != len(value):
        return None
    return result


def _blocked_validation(
    *,
    status: str,
    reason_code: str,
    selected_instance: str | None,
    checks: dict[str, bool],
    reasons: Collection[str],
    plan_validation: Mapping[str, Any] | None = None,
    gate: Mapping[str, Any] | None = None,
    profile_validation: Mapping[str, Any] | None = None,
) -> DispatchInputValidationReport:
    return DispatchInputValidationReport(
        valid=False,
        status=status,
        reason_code=reason_code,
        selected_instance=selected_instance,
        checks=checks,
        reasons=tuple(str(item) for item in reasons),
        plan_validation=dict(plan_validation or {}),
        execution_gate=dict(gate or {}),
        profile_validation=dict(profile_validation or {}),
    )


def _profile_failure_reason(
    reason_code: str,
    errors: Collection[str] = (),
) -> str:
    if any("policy_binding_mode" in str(error) for error in errors):
        return DispatchReasonCode.POLICY_BINDING_MODE_UNVERIFIED
    mapping = {
        TargetBindingReasonCode.APPROACH_POSE_SUPPORT_MISSING:
            DispatchReasonCode.APPROACH_POSE_SUPPORT_MISSING,
        TargetBindingReasonCode.GRASP_SITE_SUPPORT_MISSING:
            DispatchReasonCode.GRASP_SITE_SUPPORT_MISSING,
        TargetBindingReasonCode.POLICY_TRAINING_COVERAGE_UNKNOWN:
            DispatchReasonCode.CHECKPOINT_SUPPORT_MISSING,
        TargetBindingReasonCode.EXECUTION_PROFILE_HASH_MISMATCH:
            DispatchReasonCode.EXECUTION_PROFILE_HASH_MISMATCH,
        TargetBindingReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED:
            DispatchReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
    }
    return mapping.get(reason_code, DispatchReasonCode.PROFILE_INVALID)


def validate_l1_dispatch_inputs(
    *,
    persisted_plan: object,
    execution_profile: object,
    allowed_skills: Collection[str],
) -> DispatchInputValidationReport:
    """Validate every input needed before deterministic target binding."""

    checks = {
        "input_is_mapping": isinstance(persisted_plan, Mapping)
        and isinstance(execution_profile, Mapping),
        "allowed_skills_nonempty": False,
        "no_forbidden_execution_fields": False,
        "plan_schema_valid": False,
        "plan_semantic_compliant": False,
        "plan_ready": False,
        "candidate_plan_excluded": False,
        "execution_gate_allowed": False,
        "profile_file_integrity": False,
        "profile_content_valid": False,
        "selected_instance_present": False,
        "selected_instance_valid": False,
        "selected_instance_execution_supported": False,
        "policy_binding_mode_verified": False,
        "approach_pose_support_verified": False,
        "grasp_site_support_verified": False,
        "checkpoint_support_verified": False,
        "no_blocking_unknowns": False,
    }
    selected_instance: str | None = None
    if isinstance(persisted_plan, Mapping):
        task = persisted_plan.get("task")
        if isinstance(task, Mapping) and isinstance(
            task.get("resolved_object_instance"), str
        ):
            selected_instance = task["resolved_object_instance"]

    allowed = _coerce_allowed_skills(allowed_skills)
    checks["allowed_skills_nonempty"] = allowed is not None
    if not checks["input_is_mapping"]:
        return _blocked_validation(
            status=DispatchStatus.INVALID_INPUT,
            reason_code=DispatchReasonCode.INVALID_INPUT,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("persisted_plan and execution_profile must be mappings",),
        )
    if allowed is None:
        return _blocked_validation(
            status=DispatchStatus.INVALID_INPUT,
            reason_code=DispatchReasonCode.INVALID_INPUT,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("allowed_skills must be an explicit non-empty collection",),
        )
    try:
        plan = _json_copy(persisted_plan, label="persisted_plan")
        profile = _json_copy(execution_profile, label="execution_profile")
    except ValueError as exc:
        return _blocked_validation(
            status=DispatchStatus.INVALID_INPUT,
            reason_code=DispatchReasonCode.INVALID_INPUT,
            selected_instance=selected_instance,
            checks=checks,
            reasons=(str(exc),),
        )

    checks["no_forbidden_execution_fields"] = not _contains_forbidden_key(plan)
    if not checks["no_forbidden_execution_fields"]:
        return _blocked_validation(
            status=DispatchStatus.PLAN_SEMANTIC_NONCOMPLIANT,
            reason_code=DispatchReasonCode.FORBIDDEN_EXECUTION_FIELD,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("Plan contains action, trajectory, or score fields",),
        )

    plan_report = validate_l1_plan(plan, allowed_skills=allowed)
    gate = execution_gate(plan, allowed_skills=allowed)
    plan_dict = plan_report.to_dict()
    gate_dict = gate.to_dict()
    checks["plan_schema_valid"] = plan_report.schema_valid
    checks["plan_semantic_compliant"] = plan_report.semantic_compliant
    checks["plan_ready"] = (
        plan_report.status == "ready" and plan_report.executable
    )
    candidate_plan = plan.get("candidate_plan")
    checks["candidate_plan_excluded"] = candidate_plan == []
    checks["execution_gate_allowed"] = gate.allowed
    if not plan_report.schema_valid:
        return _blocked_validation(
            status=DispatchStatus.PLAN_SCHEMA_INVALID,
            reason_code=DispatchReasonCode.PLAN_SCHEMA_INVALID,
            selected_instance=selected_instance,
            checks=checks,
            reasons=plan_report.errors,
            plan_validation=plan_dict,
            gate=gate_dict,
        )
    if not plan_report.semantic_compliant:
        reason = (
            DispatchReasonCode.UNKNOWN_SKILL
            if not plan_report.checks.get("skills_registered", False)
            else DispatchReasonCode.PLAN_SEMANTIC_NONCOMPLIANT
        )
        return _blocked_validation(
            status=DispatchStatus.PLAN_SEMANTIC_NONCOMPLIANT,
            reason_code=reason,
            selected_instance=selected_instance,
            checks=checks,
            reasons=plan_report.errors,
            plan_validation=plan_dict,
            gate=gate_dict,
        )
    if plan_report.status == "ambiguous":
        reason = (
            DispatchReasonCode.CANDIDATE_PLAN_NOT_DISPATCHABLE
            if candidate_plan
            else DispatchReasonCode.AMBIGUOUS_PLAN_NOT_DISPATCHABLE
        )
        return _blocked_validation(
            status=DispatchStatus.PLAN_NOT_READY,
            reason_code=reason,
            selected_instance=selected_instance,
            checks=checks,
            reasons=gate.reasons,
            plan_validation=plan_dict,
            gate=gate_dict,
        )
    if not checks["plan_ready"] or not checks["candidate_plan_excluded"]:
        return _blocked_validation(
            status=DispatchStatus.PLAN_NOT_READY,
            reason_code=(
                DispatchReasonCode.CANDIDATE_PLAN_NOT_DISPATCHABLE
                if candidate_plan
                else DispatchReasonCode.EXECUTION_GATE_BLOCKED
            ),
            selected_instance=selected_instance,
            checks=checks,
            reasons=gate.reasons,
            plan_validation=plan_dict,
            gate=gate_dict,
        )
    if not gate.allowed:
        return _blocked_validation(
            status=DispatchStatus.EXECUTION_GATE_BLOCKED,
            reason_code=DispatchReasonCode.EXECUTION_GATE_BLOCKED,
            selected_instance=selected_instance,
            checks=checks,
            reasons=gate.reasons,
            plan_validation=plan_dict,
            gate=gate_dict,
        )

    try:
        actual_profile_file_hash = _file_sha256(_PROFILE_PATH)
    except OSError as exc:
        actual_profile_file_hash = f"unavailable:{type(exc).__name__}"
    checks["profile_file_integrity"] = (
        actual_profile_file_hash == L1_EXECUTION_PROFILE_FILE_SHA256
    )
    if not checks["profile_file_integrity"]:
        return _blocked_validation(
            status=DispatchStatus.PROFILE_INTEGRITY_FAILED,
            reason_code=DispatchReasonCode.EXECUTION_PROFILE_HASH_MISMATCH,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("Frozen execution profile file hash mismatch",),
            plan_validation=plan_dict,
            gate=gate_dict,
        )

    raw_valid_candidates = profile.get("valid_candidates")
    raw_supported_candidates = profile.get("execution_supported_candidates")
    checks["selected_instance_present"] = selected_instance is not None
    checks["selected_instance_valid"] = (
        isinstance(raw_valid_candidates, list)
        and selected_instance in raw_valid_candidates
    )
    checks["selected_instance_execution_supported"] = (
        isinstance(raw_supported_candidates, list)
        and selected_instance in raw_supported_candidates
    )
    if (
        checks["selected_instance_present"]
        and checks["selected_instance_valid"]
        and not checks["selected_instance_execution_supported"]
    ):
        return _blocked_validation(
            status=DispatchStatus.TARGET_BINDING_BLOCKED,
            reason_code=DispatchReasonCode.SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("selected instance lacks reviewed execution support",),
            plan_validation=plan_dict,
            gate=gate_dict,
        )

    profile_report = validate_l1_execution_profile(profile)
    profile_dict = profile_report.to_dict()
    checks["profile_content_valid"] = profile_report.valid
    if not profile_report.valid:
        reason = _profile_failure_reason(
            profile_report.reason_code,
            profile_report.errors,
        )
        return _blocked_validation(
            status=(
                DispatchStatus.PROFILE_INTEGRITY_FAILED
                if reason == DispatchReasonCode.EXECUTION_PROFILE_HASH_MISMATCH
                else DispatchStatus.PROFILE_INVALID
            ),
            reason_code=reason,
            selected_instance=selected_instance,
            checks=checks,
            reasons=profile_report.errors,
            plan_validation=plan_dict,
            gate=gate_dict,
            profile_validation=profile_dict,
        )

    checks["selected_instance_present"] = selected_instance is not None
    checks["selected_instance_valid"] = (
        selected_instance in profile_report.valid_candidates
    )
    checks["selected_instance_execution_supported"] = (
        selected_instance in profile_report.execution_supported_candidates
    )
    if not checks["selected_instance_present"]:
        return _blocked_validation(
            status=DispatchStatus.TARGET_BINDING_BLOCKED,
            reason_code=DispatchReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED,
            selected_instance=None,
            checks=checks,
            reasons=("resolved_object_instance is required",),
            plan_validation=plan_dict,
            gate=gate_dict,
            profile_validation=profile_dict,
        )
    if not checks["selected_instance_execution_supported"]:
        return _blocked_validation(
            status=DispatchStatus.TARGET_BINDING_BLOCKED,
            reason_code=DispatchReasonCode.SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED,
            selected_instance=selected_instance,
            checks=checks,
            reasons=("selected instance lacks reviewed execution support",),
            plan_validation=plan_dict,
            gate=gate_dict,
            profile_validation=profile_dict,
        )

    selected_profile = profile["profiles"].get(selected_instance, {})
    checks["policy_binding_mode_verified"] = (
        selected_profile.get("policy_binding_mode")
        == _VERIFIED_POLICY_BINDING_MODE
    )
    checks["approach_pose_support_verified"] = (
        selected_profile.get("approach_target", {}).get("support_status")
        == "verified"
        and selected_profile.get("grasp_target", {}).get("support_status")
        == "verified"
    )
    checks["grasp_site_support_verified"] = bool(
        selected_profile.get("left_grasp_site")
        and selected_profile.get("right_grasp_site")
    )
    checks["checkpoint_support_verified"] = bool(
        selected_profile.get("checkpoint_id")
        and selected_profile.get("checkpoint_sha256")
        and selected_profile.get("checkpoint_execution_coverage") == "verified"
    )
    checks["no_blocking_unknowns"] = True
    support_failures = (
        (
            "policy_binding_mode_verified",
            DispatchReasonCode.POLICY_BINDING_MODE_UNVERIFIED,
        ),
        (
            "approach_pose_support_verified",
            DispatchReasonCode.APPROACH_POSE_SUPPORT_MISSING,
        ),
        (
            "grasp_site_support_verified",
            DispatchReasonCode.GRASP_SITE_SUPPORT_MISSING,
        ),
        (
            "checkpoint_support_verified",
            DispatchReasonCode.CHECKPOINT_SUPPORT_MISSING,
        ),
    )
    for check_name, reason in support_failures:
        if not checks[check_name]:
            return _blocked_validation(
                status=DispatchStatus.PROFILE_INVALID,
                reason_code=reason,
                selected_instance=selected_instance,
                checks=checks,
                reasons=(f"{check_name} failed",),
                plan_validation=plan_dict,
                gate=gate_dict,
                profile_validation=profile_dict,
            )

    return DispatchInputValidationReport(
        valid=True,
        status="VALID",
        reason_code=DispatchReasonCode.READY_FOR_CONTROLLED_DISPATCH,
        selected_instance=selected_instance,
        checks=checks,
        reasons=("All dispatch input gates passed.",),
        plan_validation=plan_dict,
        execution_gate=gate_dict,
        profile_validation=profile_dict,
    )


def _skill_contract_steps(
    bound_steps: Collection[Mapping[str, Any]],
    *,
    selected_instance: str,
) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...], str | None]:
    source = list(bound_steps)
    if [step.get("skill") for step in source] != list(_OPERATIONAL_SKILLS):
        return (), ("bound skill sequence is not the reviewed L1 sequence",), (
            DispatchReasonCode.SKILL_INPUT_MISSING
        )
    result: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, step in enumerate(source):
        inputs = step.get("inputs")
        if not isinstance(inputs, Mapping):
            errors.append(f"$[{index}].inputs must be a mapping")
            continue
        workflow_inputs = copy.deepcopy(dict(inputs))
        skill = step.get("skill")
        if skill == "move":
            target = inputs.get("target")
            if not isinstance(target, str) or not target:
                errors.append(f"$[{index}].inputs.target is required")
            skill_inputs = {"target": target}
        elif skill == "pick_up":
            required = {
                "target": inputs.get("target"),
                "object_name": inputs.get("object_name"),
                "grasp_initial_base_pose": inputs.get(
                    "grasp_initial_base_pose"
                ),
            }
            if required["object_name"] != selected_instance:
                errors.append(
                    f"$[{index}].inputs.object_name must equal selected_instance"
                )
            if not isinstance(required["target"], str):
                errors.append(f"$[{index}].inputs.target is required")
            if not isinstance(required["grasp_initial_base_pose"], Mapping):
                errors.append(
                    f"$[{index}].inputs.grasp_initial_base_pose is required"
                )
            if inputs.get("require_explicit_object_name") is not True:
                errors.append(
                    f"$[{index}] would permit legacy object-name fallback"
                )
            if inputs.get("backend_held_object_expected") != selected_instance:
                errors.append(
                    f"$[{index}].inputs.backend_held_object_expected mismatch"
                )
            skill_inputs = required
        elif skill == "place_down":
            target = inputs.get("target")
            if not isinstance(target, str) or not target:
                errors.append(f"$[{index}].inputs.target is required")
            if inputs.get("held_object_expected") != selected_instance:
                errors.append(
                    f"$[{index}].inputs.held_object_expected mismatch"
                )
            if inputs.get("verify_backend_held_object") is not True:
                errors.append(
                    f"$[{index}] requires backend held-object verification"
                )
            skill_inputs = {"target": target}
        else:
            return (), (f"unknown skill: {skill!r}",), (
                DispatchReasonCode.UNKNOWN_SKILL
            )
        if skill == "move" and index == 0:
            if inputs.get("selected_instance") != selected_instance:
                errors.append(
                    "$[0].inputs.selected_instance must be explicit"
                )
        if skill == "move" and index == 2:
            if inputs.get("held_object_expected") != selected_instance:
                errors.append(
                    "$[2].inputs.held_object_expected must be explicit"
                )
        result.append(
            {
                "step": index + 1,
                "skill": skill,
                "purpose": step.get("purpose", ""),
                "workflow_inputs": workflow_inputs,
                "skill_inputs": copy.deepcopy(skill_inputs),
                "binding_evidence": copy.deepcopy(
                    step.get("binding_evidence", [])
                ),
            }
        )
    if errors:
        legacy = any(
            token in error
            for error in errors
            for token in (
                "legacy",
                "selected_instance",
                "object_name",
                "held_object_expected",
                "backend held-object",
            )
        )
        return (), tuple(errors), (
            DispatchReasonCode.LEGACY_DEFAULT_BINDING_FORBIDDEN
            if legacy
            else DispatchReasonCode.SKILL_INPUT_MISSING
        )
    return tuple(result), (), None


def _blocked_preparation(
    report: DispatchInputValidationReport,
) -> DispatchPreparationResult:
    return DispatchPreparationResult(
        prepared=False,
        status=report.status,
        reason_code=report.reason_code,
        selected_instance=report.selected_instance,
        bound_execution_plan=None,
        executable_steps=(),
        checks=copy.deepcopy(report.checks),
        reasons=report.reasons,
    )


def prepare_l1_bound_execution_plan(
    *,
    persisted_plan: object,
    execution_profile: object,
    allowed_skills: Collection[str],
    runtime_selection: str | None = None,
) -> DispatchPreparationResult:
    """Create an immutable-by-copy BoundExecutionPlan; never dispatch."""

    report = validate_l1_dispatch_inputs(
        persisted_plan=persisted_plan,
        execution_profile=execution_profile,
        allowed_skills=allowed_skills,
    )
    if not report.valid:
        return _blocked_preparation(report)
    selected_instance = report.selected_instance
    if runtime_selection is not None:
        if runtime_selection != selected_instance:
            return DispatchPreparationResult(
                prepared=False,
                status=DispatchStatus.INSTANCE_CONTINUITY_VIOLATION,
                reason_code=DispatchReasonCode.INSTANCE_CONTINUITY_VIOLATION,
                selected_instance=runtime_selection,
                checks=copy.deepcopy(report.checks),
                reasons=(
                    "runtime_selection differs from Plan resolved instance",
                ),
            )
        selected_instance = runtime_selection
    assert selected_instance is not None
    profile = _json_copy(execution_profile, label="execution_profile")
    decision = resolve_l1_execution_candidate(
        valid_candidates=profile["valid_candidates"],
        execution_profile=profile,
        runtime_selection=selected_instance,
    )
    if not decision.safe_to_build_execution_inputs:
        return DispatchPreparationResult(
            prepared=False,
            status=DispatchStatus.TARGET_BINDING_BLOCKED,
            reason_code=(
                DispatchReasonCode.SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED
                if decision.reason_code
                == TargetBindingReasonCode.SELECTED_INSTANCE_NOT_EXECUTION_SUPPORTED
                else DispatchReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED
            ),
            selected_instance=selected_instance,
            checks=copy.deepcopy(report.checks),
            reasons=decision.reasons,
        )
    bound = bind_l1_plan_to_execution_inputs(
        validated_plan=_json_copy(persisted_plan, label="persisted_plan"),
        selected_instance=selected_instance,
        execution_profile=profile,
    )
    if bound.status != "bound":
        status = (
            DispatchStatus.INSTANCE_CONTINUITY_VIOLATION
            if bound.reason_code
            == TargetBindingReasonCode.INSTANCE_CONTINUITY_VIOLATION
            else DispatchStatus.TARGET_BINDING_BLOCKED
        )
        return DispatchPreparationResult(
            prepared=False,
            status=status,
            reason_code=(
                DispatchReasonCode.INSTANCE_CONTINUITY_VIOLATION
                if status == DispatchStatus.INSTANCE_CONTINUITY_VIOLATION
                else DispatchReasonCode.TARGET_INSTANCE_BINDING_UNVERIFIED
            ),
            selected_instance=selected_instance,
            checks=copy.deepcopy(report.checks),
            reasons=bound.reasons,
        )
    steps, contract_errors, contract_reason = _skill_contract_steps(
        bound.steps_to_execute,
        selected_instance=selected_instance,
    )
    if contract_errors:
        return DispatchPreparationResult(
            prepared=False,
            status=DispatchStatus.SKILL_INPUT_SCHEMA_INVALID,
            reason_code=contract_reason or DispatchReasonCode.SKILL_INPUT_MISSING,
            selected_instance=selected_instance,
            checks=copy.deepcopy(report.checks),
            reasons=contract_errors,
        )
    profile_item = profile["profiles"][selected_instance]
    continuity = {
        "valid": True,
        "selected_instance": selected_instance,
        "source_move_instance": steps[0]["workflow_inputs"][
            "selected_instance"
        ],
        "pick_object_name": steps[1]["workflow_inputs"]["object_name"],
        "backend_held_object_expected": steps[1]["workflow_inputs"][
            "backend_held_object_expected"
        ],
        "destination_held_object_expected": steps[2]["workflow_inputs"][
            "held_object_expected"
        ],
        "place_held_object_expected": steps[3]["workflow_inputs"][
            "held_object_expected"
        ],
    }
    bound_plan = {
        "binding_version": DISPATCH_VERSION,
        "task_id": "L1",
        "selected_instance": selected_instance,
        "execution_profile_version": profile["profile_version"],
        "execution_profile_sha256": L1_EXECUTION_PROFILE_FILE_SHA256,
        "execution_profile_content_sha256": bound.execution_profile_sha256,
        "policy_binding_mode": profile_item["policy_binding_mode"],
        "steps": copy.deepcopy(list(steps)),
        "continuity": continuity,
        "binding_evidence": copy.deepcopy(list(bound.binding_evidence)),
        "dispatch_authorized": False,
    }
    return DispatchPreparationResult(
        prepared=True,
        status=DispatchStatus.READY_NOT_DISPATCHED,
        reason_code=DispatchReasonCode.DISPATCH_DISABLED,
        selected_instance=selected_instance,
        bound_execution_plan=bound_plan,
        executable_steps=steps,
        checks=copy.deepcopy(report.checks),
        reasons=("Bound plan prepared without dispatch.",),
    )


def authorize_l1_dispatch(
    *,
    persisted_plan: object,
    execution_profile: object,
    allowed_skills: Collection[str],
    runtime_selection: str | None = None,
    execute: bool = False,
) -> DispatchAuthorization:
    """Authorize only an explicitly requested dispatch; default is disabled."""

    prepared = prepare_l1_bound_execution_plan(
        persisted_plan=persisted_plan,
        execution_profile=execution_profile,
        allowed_skills=allowed_skills,
        runtime_selection=runtime_selection,
    )
    if not prepared.prepared:
        return DispatchAuthorization(
            dispatch_authorized=False,
            status=prepared.status,
            reason_code=prepared.reason_code,
            selected_instance=prepared.selected_instance,
            bound_execution_plan=None,
            executable_steps=(),
            reasons=prepared.reasons,
        )
    bound_plan = copy.deepcopy(prepared.bound_execution_plan)
    if not execute:
        assert bound_plan is not None
        bound_plan["dispatch_authorized"] = True
        return DispatchAuthorization(
            dispatch_authorized=True,
            status=DispatchStatus.READY_NOT_DISPATCHED,
            reason_code=DispatchReasonCode.READY_FOR_CONTROLLED_DISPATCH,
            selected_instance=prepared.selected_instance,
            bound_execution_plan=bound_plan,
            executable_steps=copy.deepcopy(prepared.executable_steps),
            reasons=(
                "All authorization gates passed; execute=False keeps the "
                "validated steps undispatched.",
            ),
        )
    assert bound_plan is not None
    bound_plan["dispatch_authorized"] = True
    return DispatchAuthorization(
        dispatch_authorized=True,
        status=DispatchStatus.DISPATCH_AUTHORIZED,
        reason_code=DispatchReasonCode.READY_FOR_CONTROLLED_DISPATCH,
        selected_instance=prepared.selected_instance,
        bound_execution_plan=bound_plan,
        executable_steps=copy.deepcopy(prepared.executable_steps),
        reasons=("All gates passed for an injected controlled dispatcher.",),
    )


def run_l1_safe_dispatch(
    *,
    persisted_plan: object,
    execution_profile: object,
    allowed_skills: Collection[str],
    dispatcher: Callable[[dict[str, Any]], Any] | None = None,
    runtime_selection: str | None = None,
    execute: bool = False,
) -> SafeDispatchResult:
    """Reserved dependency-injected dispatch entry point.

    No repository dispatcher is imported.  Tests may provide a mock callable.
    """

    authorization = authorize_l1_dispatch(
        persisted_plan=persisted_plan,
        execution_profile=execution_profile,
        allowed_skills=allowed_skills,
        runtime_selection=runtime_selection,
        execute=execute,
    )
    if not authorization.dispatch_authorized:
        return SafeDispatchResult(
            dispatch_authorized=False,
            dispatcher_called=False,
            status=authorization.status,
            reason_code=authorization.reason_code,
            selected_instance=authorization.selected_instance,
            bound_execution_plan=authorization.bound_execution_plan,
            executable_steps=authorization.executable_steps,
            reasons=authorization.reasons,
        )
    if not execute:
        return SafeDispatchResult(
            dispatch_authorized=True,
            dispatcher_called=False,
            status=DispatchStatus.READY_NOT_DISPATCHED,
            reason_code=DispatchReasonCode.READY_FOR_CONTROLLED_DISPATCH,
            selected_instance=authorization.selected_instance,
            bound_execution_plan=authorization.bound_execution_plan,
            executable_steps=authorization.executable_steps,
            reasons=authorization.reasons,
        )
    if dispatcher is None:
        return SafeDispatchResult(
            dispatch_authorized=False,
            dispatcher_called=False,
            status=DispatchStatus.DISPATCHER_NOT_PROVIDED,
            reason_code=DispatchReasonCode.DISPATCHER_NOT_PROVIDED,
            selected_instance=authorization.selected_instance,
            bound_execution_plan=authorization.bound_execution_plan,
            executable_steps=(),
            reasons=("execute=True requires an injected dispatcher.",),
        )
    try:
        result = dispatcher(copy.deepcopy(authorization.bound_execution_plan))
    except Exception as exc:
        return SafeDispatchResult(
            dispatch_authorized=False,
            dispatcher_called=True,
            status=DispatchStatus.DISPATCH_FAILED,
            reason_code=DispatchReasonCode.DISPATCHER_ERROR,
            selected_instance=authorization.selected_instance,
            bound_execution_plan=authorization.bound_execution_plan,
            executable_steps=(),
            reasons=(f"dispatcher raised {type(exc).__name__}",),
        )
    return SafeDispatchResult(
        dispatch_authorized=True,
        dispatcher_called=True,
        status=DispatchStatus.DISPATCH_AUTHORIZED,
        reason_code=DispatchReasonCode.READY_FOR_CONTROLLED_DISPATCH,
        selected_instance=authorization.selected_instance,
        bound_execution_plan=authorization.bound_execution_plan,
        executable_steps=authorization.executable_steps,
        dispatcher_result=_json_copy(result, label="dispatcher_result"),
        reasons=("Injected dispatcher returned without an exception.",),
    )


__all__ = [
    "DISPATCH_VERSION",
    "DispatchAuthorization",
    "DispatchInputValidationReport",
    "DispatchPreparationResult",
    "DispatchReasonCode",
    "DispatchStatus",
    "SafeDispatchResult",
    "authorize_l1_dispatch",
    "prepare_l1_bound_execution_plan",
    "run_l1_safe_dispatch",
    "validate_l1_dispatch_inputs",
]
