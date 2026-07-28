"""Offline-only L1 dispatch compilation and held-object safety contracts.

The adapter accepts an already authorized ``BoundExecutionPlan`` and compiles
the four reviewed L1 calls without importing a skill, backend, environment, or
policy implementation.  Real dispatch is deliberately impossible here.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

from robot_agent.workflows.l1_target_binding import (
    L1_EXECUTION_PROFILE_FILE_SHA256,
    validate_l1_execution_profile,
)


EXPECTED_L1_DISPATCH_SKILLS = ("move", "pick_up", "move", "place_down")
EXPECTED_POLICY_BINDING_MODE = "fixed_scene_execution_profile"

_FORBIDDEN_EXECUTION_KEYS = frozenset(
    {"action", "action_20d", "actions", "trajectory", "score"}
)
_WORKFLOW_ONLY_FIELDS = frozenset(
    {
        "selected_instance",
        "held_object_expected",
        "held_object_expected_before",
        "held_object_expected_after",
        "execution_profile_id",
        "execution_profile_sha256",
        "binding_evidence",
        "policy_binding_mode",
        "dispatch_authorized",
        "workflow_execution_allowed",
        "source_mapping",
        "destination_mapping",
    }
)
_ALLOWED_SKILL_INPUTS = {
    "move": frozenset({"target"}),
    "pick_up": frozenset(
        {"target", "object_name", "grasp_initial_base_pose"}
    ),
    "place_down": frozenset({"target"}),
}


class DispatchAdapterReasonCode:
    """Stable fail-closed adapter reason codes."""

    BOUND_PLAN_INVALID = "BOUND_PLAN_INVALID"
    PROFILE_INTEGRITY_FAILED = "PROFILE_INTEGRITY_FAILED"
    DISPATCH_SEQUENCE_INVALID = "DISPATCH_SEQUENCE_INVALID"
    DISPATCH_SKILL_UNSUPPORTED = "DISPATCH_SKILL_UNSUPPORTED"
    SKILL_INPUT_INVALID = "SKILL_INPUT_INVALID"
    WORKFLOW_FIELD_LEAK_TO_SKILL = "WORKFLOW_FIELD_LEAK_TO_SKILL"
    LEGACY_DEFAULT_BINDING_FORBIDDEN = "LEGACY_DEFAULT_BINDING_FORBIDDEN"
    HELD_OBJECT_STATE_VALID = "HELD_OBJECT_STATE_VALID"
    HELD_OBJECT_STATE_UNKNOWN = "HELD_OBJECT_STATE_UNKNOWN"
    HELD_OBJECT_EXPECTED_EMPTY = "HELD_OBJECT_EXPECTED_EMPTY"
    HELD_OBJECT_EXPECTED_PRESENT = "HELD_OBJECT_EXPECTED_PRESENT"
    HELD_OBJECT_INSTANCE_MISMATCH = "HELD_OBJECT_INSTANCE_MISMATCH"
    HELD_OBJECT_TRANSITION_INVALID = "HELD_OBJECT_TRANSITION_INVALID"
    PICK_UP_RESULT_OBJECT_UNVERIFIED = "PICK_UP_RESULT_OBJECT_UNVERIFIED"
    PLACE_DOWN_RELEASE_UNVERIFIED = "PLACE_DOWN_RELEASE_UNVERIFIED"
    DISPATCH_DISABLED = "DISPATCH_DISABLED"
    DISPATCHER_NOT_PROVIDED = "DISPATCHER_NOT_PROVIDED"
    DRY_RUN_READY = "DRY_RUN_READY"
    MOCK_DISPATCH_COMPLETED = "MOCK_DISPATCH_COMPLETED"
    MOCK_DISPATCH_FAILED = "MOCK_DISPATCH_FAILED"
    REAL_DISPATCH_FORBIDDEN = "REAL_DISPATCH_FORBIDDEN"


class HeldObjectState:
    """Normalized held-object states used by the offline contract."""

    EMPTY = "EMPTY"
    HOLDING_EXPECTED_OBJECT = "HOLDING_EXPECTED_OBJECT"
    HOLDING_UNEXPECTED_OBJECT = "HOLDING_UNEXPECTED_OBJECT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class HeldObjectObservation:
    """A runtime observation supplied by a future backend isolation layer."""

    status: str
    held_object: str | None
    source: str
    timestamp: str
    evidence: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class HeldObjectStateProvider(Protocol):
    """Protocol only; workflow code must never read backend private fields."""

    def get_held_object(self) -> HeldObjectObservation:
        ...


@dataclass(frozen=True)
class DispatchCall:
    dispatch_index: int
    plan_step: int
    skill: str
    purpose: str
    skill_inputs: dict[str, Any]
    workflow_assertions: dict[str, Any]
    pre_dispatch_checks: tuple[str, ...]
    post_dispatch_checks: tuple[str, ...]
    held_object_before: str | None
    held_object_after_expected: str | None
    binding_evidence: tuple[dict[str, Any], ...]
    safe_to_dispatch: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchAdapterValidation:
    valid: bool
    safe_to_dispatch: bool
    reason_code: str
    selected_instance: str | None
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchCompilationResult:
    valid: bool
    safe_to_dispatch: bool
    reason_code: str
    selected_instance: str | None
    dispatch_calls: tuple[DispatchCall, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "dispatch_calls": [item.to_dict() for item in self.dispatch_calls],
        }


@dataclass(frozen=True)
class HeldObjectTransitionReport:
    valid: bool
    safe_to_dispatch: bool
    reason_code: str
    selected_instance: str | None
    transitions: tuple[dict[str, Any], ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HeldObjectGateResult:
    valid: bool
    safe_to_continue: bool
    reason_code: str
    expected_object: str | None
    observed_state: str
    observed_object: str | None
    phase: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchDryRunResult:
    status: str
    safe_to_dispatch: bool
    reason_code: str
    selected_instance: str | None
    dispatch_calls: tuple[DispatchCall, ...] = ()
    dry_run_trace: tuple[dict[str, Any], ...] = ()
    dispatcher_called: bool = False
    calls_completed: int = 0
    physical_execution_claimed: bool = False
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "dispatch_calls": [item.to_dict() for item in self.dispatch_calls],
        }


class OfflineMockDispatcher:
    """Explicitly permitted in-memory mock; never resolves or imports skills."""

    __l1_offline_mock__ = True

    def __init__(self, *, fail_at_dispatch_index: int | None = None) -> None:
        self.fail_at_dispatch_index = fail_at_dispatch_index
        self.calls: list[dict[str, Any]] = []

    def __call__(self, dispatch_call: dict[str, Any]) -> dict[str, Any]:
        copied = _json_copy(dispatch_call, label="dispatch_call")
        index = copied.get("dispatch_index")
        if index == self.fail_at_dispatch_index:
            raise RuntimeError(f"controlled mock failure at dispatch {index}")
        self.calls.append(copied)
        return {
            "mock": True,
            "accepted": True,
            "dispatch_index": index,
            "skill": copied.get("skill"),
            "physical_execution": False,
        }


def _json_copy(value: object, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc


def _contains_forbidden_execution_key(value: object) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _FORBIDDEN_EXECUTION_KEYS:
                return True
            if _contains_forbidden_execution_key(item):
                return True
    elif isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return any(_contains_forbidden_execution_key(item) for item in value)
    return False


def _blocked_validation(
    reason_code: str,
    *reasons: str,
    selected_instance: str | None = None,
    checks: dict[str, bool] | None = None,
) -> DispatchAdapterValidation:
    return DispatchAdapterValidation(
        valid=False,
        safe_to_dispatch=False,
        reason_code=reason_code,
        selected_instance=selected_instance,
        checks=checks or {},
        reasons=tuple(reasons),
    )


def _blocked_compilation(
    reason_code: str,
    *reasons: str,
    selected_instance: str | None = None,
) -> DispatchCompilationResult:
    return DispatchCompilationResult(
        valid=False,
        safe_to_dispatch=False,
        reason_code=reason_code,
        selected_instance=selected_instance,
        dispatch_calls=(),
        reasons=tuple(reasons),
    )


def _blocked_dry_run(
    reason_code: str,
    *reasons: str,
    selected_instance: str | None = None,
    trace: tuple[dict[str, Any], ...] = (),
    dispatcher_called: bool = False,
    calls_completed: int = 0,
) -> DispatchDryRunResult:
    return DispatchDryRunResult(
        status="blocked",
        safe_to_dispatch=False,
        reason_code=reason_code,
        selected_instance=selected_instance,
        dispatch_calls=(),
        dry_run_trace=trace,
        dispatcher_called=dispatcher_called,
        calls_completed=calls_completed,
        physical_execution_claimed=False,
        reasons=tuple(reasons),
    )


def _expected_grasp_pose(profile: Mapping[str, Any]) -> dict[str, Any]:
    grasp = profile["grasp_target"]
    return {
        "position": copy.deepcopy(grasp["initial_base_position_m"]),
        "orientation": [0.0, 0.0, grasp["initial_base_yaw_rad"]],
    }


def _validate_skill_input_keys(
    skill: str,
    inputs: Mapping[str, Any],
) -> tuple[str | None, tuple[str, ...]]:
    if skill not in _ALLOWED_SKILL_INPUTS:
        return (
            DispatchAdapterReasonCode.DISPATCH_SKILL_UNSUPPORTED,
            (f"unsupported skill: {skill}",),
        )
    keys = set(inputs)
    leaks = sorted(keys & _WORKFLOW_ONLY_FIELDS)
    if leaks:
        return (
            DispatchAdapterReasonCode.WORKFLOW_FIELD_LEAK_TO_SKILL,
            (f"workflow-only fields leaked to {skill}: {leaks}",),
        )
    unknown = sorted(keys - _ALLOWED_SKILL_INPUTS[skill])
    if unknown:
        return (
            DispatchAdapterReasonCode.SKILL_INPUT_INVALID,
            (f"unsupported {skill} inputs: {unknown}",),
        )
    return None, ()


def validate_l1_bound_plan_for_dispatch(
    *,
    bound_execution_plan: object,
    execution_profile: object,
) -> DispatchAdapterValidation:
    """Validate the complete authorized bound plan before call compilation."""

    checks = {
        "input_is_mapping": False,
        "profile_integrity": False,
        "profile_hashes_match": False,
        "dispatch_authorized": False,
        "selected_instance_supported": False,
        "sequence_exact": False,
        "step_contracts": False,
        "instance_continuity": False,
        "no_forbidden_outputs": False,
    }
    if not isinstance(bound_execution_plan, Mapping):
        return _blocked_validation(
            DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
            "bound_execution_plan must be a mapping",
            checks=checks,
        )
    if not isinstance(execution_profile, Mapping):
        return _blocked_validation(
            DispatchAdapterReasonCode.PROFILE_INTEGRITY_FAILED,
            "execution_profile must be a mapping",
            checks=checks,
        )
    try:
        plan = _json_copy(
            dict(bound_execution_plan), label="bound_execution_plan"
        )
        profile = _json_copy(
            dict(execution_profile), label="execution_profile"
        )
    except ValueError as exc:
        return _blocked_validation(
            DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
            str(exc),
            checks=checks,
        )
    checks["input_is_mapping"] = True
    checks["no_forbidden_outputs"] = not _contains_forbidden_execution_key(
        plan
    )
    if not checks["no_forbidden_outputs"]:
        return _blocked_validation(
            DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
            "bound plan contains action, trajectory, or score data",
            checks=checks,
        )

    profile_report = validate_l1_execution_profile(profile)
    checks["profile_integrity"] = profile_report.valid
    if not profile_report.valid:
        return _blocked_validation(
            DispatchAdapterReasonCode.PROFILE_INTEGRITY_FAILED,
            *profile_report.errors,
            checks=checks,
        )

    selected = plan.get("selected_instance")
    checks["selected_instance_supported"] = (
        isinstance(selected, str)
        and selected in profile_report.execution_supported_candidates
    )
    if not checks["selected_instance_supported"]:
        return _blocked_validation(
            DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
            "selected_instance is absent or not execution-supported",
            selected_instance=selected if isinstance(selected, str) else None,
            checks=checks,
        )
    selected_profile = profile["profiles"][selected]
    checks["profile_hashes_match"] = (
        plan.get("execution_profile_version")
        == profile_report.profile_version
        and plan.get("execution_profile_sha256")
        == L1_EXECUTION_PROFILE_FILE_SHA256
        and plan.get("execution_profile_content_sha256")
        == profile_report.profile_content_sha256
        and plan.get("policy_binding_mode")
        == selected_profile.get("policy_binding_mode")
        == EXPECTED_POLICY_BINDING_MODE
    )
    if not checks["profile_hashes_match"]:
        return _blocked_validation(
            DispatchAdapterReasonCode.PROFILE_INTEGRITY_FAILED,
            "bound plan execution-profile metadata does not match the frozen profile",
            selected_instance=selected,
            checks=checks,
        )
    checks["dispatch_authorized"] = plan.get("dispatch_authorized") is True
    if not checks["dispatch_authorized"]:
        return _blocked_validation(
            DispatchAdapterReasonCode.DISPATCH_DISABLED,
            "bound plan is not authorized by Safe Dispatch",
            selected_instance=selected,
            checks=checks,
        )

    steps = plan.get("steps")
    if not isinstance(steps, list):
        return _blocked_validation(
            DispatchAdapterReasonCode.DISPATCH_SEQUENCE_INVALID,
            "$.steps must be an array",
            selected_instance=selected,
            checks=checks,
        )
    actual_skills = [
        item.get("skill") if isinstance(item, Mapping) else None
        for item in steps
    ]
    actual_numbers = [
        item.get("step") if isinstance(item, Mapping) else None
        for item in steps
    ]
    checks["sequence_exact"] = (
        tuple(actual_skills) == EXPECTED_L1_DISPATCH_SKILLS
        and actual_numbers == [1, 2, 3, 4]
    )
    if not checks["sequence_exact"]:
        reason = (
            DispatchAdapterReasonCode.DISPATCH_SKILL_UNSUPPORTED
            if any(
                skill not in _ALLOWED_SKILL_INPUTS
                for skill in actual_skills
                if isinstance(skill, str)
            )
            else DispatchAdapterReasonCode.DISPATCH_SEQUENCE_INVALID
        )
        return _blocked_validation(
            reason,
            f"expected {list(EXPECTED_L1_DISPATCH_SKILLS)}, got {actual_skills}",
            selected_instance=selected,
            checks=checks,
        )

    expected_inputs = (
        {"target": selected_profile["source_mapping"]},
        {
            "target": selected_profile["source_mapping"],
            "object_name": selected,
            "grasp_initial_base_pose": _expected_grasp_pose(selected_profile),
        },
        {"target": selected_profile["destination_mapping"]},
        {"target": selected_profile["destination_mapping"]},
    )
    for index, (step, expected) in enumerate(
        zip(steps, expected_inputs, strict=True), start=1
    ):
        if not isinstance(step, Mapping):
            return _blocked_validation(
                DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
                f"step {index} must be a mapping",
                selected_instance=selected,
                checks=checks,
            )
        skill = step["skill"]
        skill_inputs = step.get("skill_inputs")
        workflow_inputs = step.get("workflow_inputs")
        if not isinstance(skill_inputs, Mapping) or not isinstance(
            workflow_inputs, Mapping
        ):
            return _blocked_validation(
                DispatchAdapterReasonCode.SKILL_INPUT_INVALID,
                f"step {index} inputs must be mappings",
                selected_instance=selected,
                checks=checks,
            )
        reason, errors = _validate_skill_input_keys(skill, skill_inputs)
        if reason is not None:
            return _blocked_validation(
                reason,
                *errors,
                selected_instance=selected,
                checks=checks,
            )
        if skill == "pick_up":
            object_name = skill_inputs.get("object_name")
            if (
                not isinstance(object_name, str)
                or not object_name.strip()
                or object_name != selected
            ):
                return _blocked_validation(
                    DispatchAdapterReasonCode.LEGACY_DEFAULT_BINDING_FORBIDDEN,
                    "pick_up.object_name must explicitly equal selected_instance",
                    selected_instance=selected,
                    checks=checks,
                )
        if dict(skill_inputs) != expected:
            return _blocked_validation(
                DispatchAdapterReasonCode.SKILL_INPUT_INVALID,
                f"step {index} skill_inputs differ from the reviewed profile",
                selected_instance=selected,
                checks=checks,
            )
        evidence = step.get("binding_evidence")
        if not isinstance(evidence, list) or not evidence:
            return _blocked_validation(
                DispatchAdapterReasonCode.BOUND_PLAN_INVALID,
                f"step {index} has no binding evidence",
                selected_instance=selected,
                checks=checks,
            )

    checks["step_contracts"] = True
    continuity = plan.get("continuity")
    continuity_values = (
        continuity
        if isinstance(continuity, Mapping)
        else {}
    )
    checks["instance_continuity"] = (
        continuity_values.get("valid") is True
        and all(
            continuity_values.get(key) == selected
            for key in (
                "selected_instance",
                "source_move_instance",
                "pick_object_name",
                "backend_held_object_expected",
                "destination_held_object_expected",
                "place_held_object_expected",
            )
        )
    )
    if not checks["instance_continuity"]:
        return _blocked_validation(
            DispatchAdapterReasonCode.HELD_OBJECT_TRANSITION_INVALID,
            "bound plan instance continuity is missing or inconsistent",
            selected_instance=selected,
            checks=checks,
        )
    return DispatchAdapterValidation(
        valid=True,
        safe_to_dispatch=True,
        reason_code=DispatchAdapterReasonCode.DRY_RUN_READY,
        selected_instance=selected,
        checks=checks,
        reasons=("authorized bound plan passed all offline adapter gates",),
    )


def _workflow_assertions(
    *,
    step: Mapping[str, Any],
    selected_instance: str,
    profile: Mapping[str, Any],
    profile_sha256: str,
    before: str | None,
    after: str | None,
) -> dict[str, Any]:
    workflow = step["workflow_inputs"]
    assertions = {
        "selected_instance": selected_instance,
        "execution_profile_id": workflow.get("execution_profile_id"),
        "execution_profile_sha256": profile_sha256,
        "policy_binding_mode": profile["policy_binding_mode"],
        "held_object_expected_before": before,
        "held_object_expected_after": after,
    }
    for key in ("source_mapping", "destination_mapping"):
        value = workflow.get(key)
        if value is not None:
            assertions[key] = value
    return assertions


def compile_l1_dispatch_calls(
    *,
    bound_execution_plan: object,
    execution_profile: object,
) -> DispatchCompilationResult:
    """Compile the four skill calls only after full bound-plan validation."""

    validation = validate_l1_bound_plan_for_dispatch(
        bound_execution_plan=bound_execution_plan,
        execution_profile=execution_profile,
    )
    if not validation.valid or not validation.safe_to_dispatch:
        return _blocked_compilation(
            validation.reason_code,
            *validation.reasons,
            selected_instance=validation.selected_instance,
        )
    plan = _json_copy(
        bound_execution_plan, label="bound_execution_plan"
    )
    profile_doc = _json_copy(execution_profile, label="execution_profile")
    selected = validation.selected_instance
    assert selected is not None
    profile = profile_doc["profiles"][selected]
    held_pairs = (
        (None, None),
        (None, selected),
        (selected, selected),
        (selected, None),
    )
    calls: list[DispatchCall] = []
    for index, (step, held) in enumerate(
        zip(plan["steps"], held_pairs, strict=True), start=1
    ):
        before, after = held
        pre_checks = (
            (
                "held_object status must be known",
                "held_object must be empty",
            )
            if before is None
            else (
                "held_object status must be known",
                f"held_object must equal {selected}",
            )
        )
        if after is None:
            post_checks = (
                "held_object status must be known",
                "held_object must be empty",
            )
        elif step["skill"] == "pick_up":
            post_checks = (
                "pick_up result object must be verified",
                f"held_object must equal {selected}",
            )
        else:
            post_checks = (
                "held_object status must be known",
                f"held_object must remain {selected}",
            )
        calls.append(
            DispatchCall(
                dispatch_index=index,
                plan_step=step["step"],
                skill=step["skill"],
                purpose=step.get("purpose", ""),
                skill_inputs=copy.deepcopy(step["skill_inputs"]),
                workflow_assertions=_workflow_assertions(
                    step=step,
                    selected_instance=selected,
                    profile=profile,
                    profile_sha256=plan["execution_profile_sha256"],
                    before=before,
                    after=after,
                ),
                pre_dispatch_checks=pre_checks,
                post_dispatch_checks=post_checks,
                held_object_before=before,
                held_object_after_expected=after,
                binding_evidence=tuple(
                    copy.deepcopy(step["binding_evidence"])
                ),
                safe_to_dispatch=True,
            )
        )
    transition = validate_l1_held_object_transitions(
        dispatch_calls=calls,
        selected_instance=selected,
    )
    if not transition.valid:
        return _blocked_compilation(
            transition.reason_code,
            *transition.reasons,
            selected_instance=selected,
        )
    return DispatchCompilationResult(
        valid=True,
        safe_to_dispatch=True,
        reason_code=DispatchAdapterReasonCode.DRY_RUN_READY,
        selected_instance=selected,
        dispatch_calls=tuple(calls),
        reasons=("four dispatch calls compiled without skill execution",),
    )


def validate_l1_held_object_transitions(
    *,
    dispatch_calls: Sequence[DispatchCall | Mapping[str, Any]],
    selected_instance: str,
) -> HeldObjectTransitionReport:
    """Validate the static EMPTY→HOLDING→EMPTY L1 transition contract."""

    if not isinstance(selected_instance, str) or not selected_instance:
        return HeldObjectTransitionReport(
            valid=False,
            safe_to_dispatch=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_TRANSITION_INVALID,
            selected_instance=None,
            reasons=("selected_instance must be a non-empty string",),
        )
    expected = (
        (None, None),
        (None, selected_instance),
        (selected_instance, selected_instance),
        (selected_instance, None),
    )
    if len(dispatch_calls) != 4:
        return HeldObjectTransitionReport(
            valid=False,
            safe_to_dispatch=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_TRANSITION_INVALID,
            selected_instance=selected_instance,
            reasons=("held-object contract requires exactly four calls",),
        )
    transitions: list[dict[str, Any]] = []
    for index, (call, pair) in enumerate(
        zip(dispatch_calls, expected, strict=True), start=1
    ):
        data = call.to_dict() if isinstance(call, DispatchCall) else call
        if not isinstance(data, Mapping):
            return HeldObjectTransitionReport(
                valid=False,
                safe_to_dispatch=False,
                reason_code=(
                    DispatchAdapterReasonCode.HELD_OBJECT_TRANSITION_INVALID
                ),
                selected_instance=selected_instance,
                reasons=(f"dispatch call {index} must be a mapping",),
            )
        actual = (
            data.get("held_object_before"),
            data.get("held_object_after_expected"),
        )
        if actual != pair:
            return HeldObjectTransitionReport(
                valid=False,
                safe_to_dispatch=False,
                reason_code=(
                    DispatchAdapterReasonCode.HELD_OBJECT_TRANSITION_INVALID
                ),
                selected_instance=selected_instance,
                reasons=(
                    f"dispatch call {index} transition {actual} != {pair}",
                ),
            )
        before_state = (
            HeldObjectState.EMPTY
            if pair[0] is None
            else HeldObjectState.HOLDING_EXPECTED_OBJECT
        )
        after_state = (
            HeldObjectState.EMPTY
            if pair[1] is None
            else HeldObjectState.HOLDING_EXPECTED_OBJECT
        )
        transitions.append(
            {
                "dispatch_index": index,
                "skill": data.get("skill"),
                "before": before_state,
                "after_expected": after_state,
                "before_object": pair[0],
                "after_object_expected": pair[1],
            }
        )
    return HeldObjectTransitionReport(
        valid=True,
        safe_to_dispatch=True,
        reason_code=DispatchAdapterReasonCode.HELD_OBJECT_STATE_VALID,
        selected_instance=selected_instance,
        transitions=tuple(transitions),
        reasons=("EMPTY → EMPTY → HOLDING → HOLDING → EMPTY is valid",),
    )


def validate_l1_runtime_held_object_gate(
    *,
    provider: HeldObjectStateProvider,
    expected_object: str | None,
    selected_instance: str,
    phase: str,
) -> HeldObjectGateResult:
    """Evaluate one future runtime held-object check via an injected provider."""

    try:
        observation = provider.get_held_object()
    except Exception as exc:
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_STATE_UNKNOWN,
            expected_object=expected_object,
            observed_state=HeldObjectState.UNKNOWN,
            observed_object=None,
            phase=phase,
            reasons=(f"provider raised {type(exc).__name__}",),
        )
    if (
        not isinstance(observation, HeldObjectObservation)
        or observation.status not in {"known", "unknown", "error"}
    ):
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_STATE_UNKNOWN,
            expected_object=expected_object,
            observed_state=HeldObjectState.UNKNOWN,
            observed_object=None,
            phase=phase,
            reasons=("provider returned an invalid observation",),
        )
    if observation.status != "known":
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_STATE_UNKNOWN,
            expected_object=expected_object,
            observed_state=HeldObjectState.UNKNOWN,
            observed_object=observation.held_object,
            phase=phase,
            reasons=(f"held-object status is {observation.status}",),
        )
    actual = observation.held_object
    if expected_object is None and actual is not None:
        state = (
            HeldObjectState.HOLDING_EXPECTED_OBJECT
            if actual == selected_instance
            else HeldObjectState.HOLDING_UNEXPECTED_OBJECT
        )
        reason = (
            DispatchAdapterReasonCode.PLACE_DOWN_RELEASE_UNVERIFIED
            if phase == "place_down_after"
            else DispatchAdapterReasonCode.HELD_OBJECT_EXPECTED_EMPTY
        )
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=reason,
            expected_object=None,
            observed_state=state,
            observed_object=actual,
            phase=phase,
            reasons=("held-object state must be empty",),
        )
    if expected_object is not None and actual is None:
        reason = (
            DispatchAdapterReasonCode.PICK_UP_RESULT_OBJECT_UNVERIFIED
            if phase == "pick_up_after"
            else DispatchAdapterReasonCode.HELD_OBJECT_EXPECTED_PRESENT
        )
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=reason,
            expected_object=expected_object,
            observed_state=HeldObjectState.EMPTY,
            observed_object=None,
            phase=phase,
            reasons=("expected held object is absent",),
        )
    if expected_object is not None and actual != expected_object:
        return HeldObjectGateResult(
            valid=False,
            safe_to_continue=False,
            reason_code=DispatchAdapterReasonCode.HELD_OBJECT_INSTANCE_MISMATCH,
            expected_object=expected_object,
            observed_state=HeldObjectState.HOLDING_UNEXPECTED_OBJECT,
            observed_object=actual,
            phase=phase,
            reasons=("held object does not match the frozen instance",),
        )
    state = (
        HeldObjectState.EMPTY
        if actual is None
        else HeldObjectState.HOLDING_EXPECTED_OBJECT
    )
    return HeldObjectGateResult(
        valid=True,
        safe_to_continue=True,
        reason_code=DispatchAdapterReasonCode.HELD_OBJECT_STATE_VALID,
        expected_object=expected_object,
        observed_state=state,
        observed_object=actual,
        phase=phase,
        reasons=("held-object observation matches the contract",),
    )


def run_l1_dispatch_dry_run(
    *,
    bound_execution_plan: object,
    execution_profile: object,
    dispatcher: object | None = None,
    execute: bool = False,
) -> DispatchDryRunResult:
    """Compile and optionally feed calls to the explicit in-memory mock only."""

    compilation = compile_l1_dispatch_calls(
        bound_execution_plan=bound_execution_plan,
        execution_profile=execution_profile,
    )
    if not compilation.valid:
        return _blocked_dry_run(
            compilation.reason_code,
            *compilation.reasons,
            selected_instance=compilation.selected_instance,
        )
    trace = tuple(
        {
            "dispatch_index": call.dispatch_index,
            "skill": call.skill,
            "skill_inputs": copy.deepcopy(call.skill_inputs),
            "pre_dispatch_checks": list(call.pre_dispatch_checks),
            "post_dispatch_checks": list(call.post_dispatch_checks),
            "would_dispatch": False,
            "physical_execution": False,
        }
        for call in compilation.dispatch_calls
    )
    if not execute:
        return DispatchDryRunResult(
            status=DispatchAdapterReasonCode.DRY_RUN_READY,
            safe_to_dispatch=True,
            reason_code=DispatchAdapterReasonCode.DRY_RUN_READY,
            selected_instance=compilation.selected_instance,
            dispatch_calls=compilation.dispatch_calls,
            dry_run_trace=trace,
            dispatcher_called=False,
            calls_completed=0,
            physical_execution_claimed=False,
            reasons=(
                "execute=False; calls were validated and compiled only",
            ),
        )
    if dispatcher is None:
        return _blocked_dry_run(
            DispatchAdapterReasonCode.DISPATCHER_NOT_PROVIDED,
            "execute=True requires the explicit OfflineMockDispatcher",
            selected_instance=compilation.selected_instance,
        )
    if not isinstance(dispatcher, OfflineMockDispatcher):
        return _blocked_dry_run(
            DispatchAdapterReasonCode.REAL_DISPATCH_FORBIDDEN,
            "only OfflineMockDispatcher is permitted by this module",
            selected_instance=compilation.selected_instance,
        )
    completed: list[dict[str, Any]] = []
    for call in compilation.dispatch_calls:
        try:
            result = dispatcher(copy.deepcopy(call.to_dict()))
        except Exception as exc:
            return _blocked_dry_run(
                DispatchAdapterReasonCode.MOCK_DISPATCH_FAILED,
                f"mock dispatcher raised {type(exc).__name__}",
                selected_instance=compilation.selected_instance,
                trace=tuple(completed),
                dispatcher_called=True,
                calls_completed=len(completed),
            )
        completed.append(
            {
                "dispatch_index": call.dispatch_index,
                "skill": call.skill,
                "mock_result": _json_copy(result, label="mock_result"),
                "physical_execution": False,
            }
        )
    return DispatchDryRunResult(
        status=DispatchAdapterReasonCode.MOCK_DISPATCH_COMPLETED,
        safe_to_dispatch=True,
        reason_code=DispatchAdapterReasonCode.MOCK_DISPATCH_COMPLETED,
        selected_instance=compilation.selected_instance,
        dispatch_calls=compilation.dispatch_calls,
        dry_run_trace=tuple(completed),
        dispatcher_called=True,
        calls_completed=len(completed),
        physical_execution_claimed=False,
        reasons=("four in-memory mock calls completed; no skill was loaded",),
    )


__all__ = [
    "DispatchAdapterReasonCode",
    "DispatchAdapterValidation",
    "DispatchCall",
    "DispatchCompilationResult",
    "DispatchDryRunResult",
    "EXPECTED_L1_DISPATCH_SKILLS",
    "HeldObjectGateResult",
    "HeldObjectObservation",
    "HeldObjectState",
    "HeldObjectStateProvider",
    "HeldObjectTransitionReport",
    "OfflineMockDispatcher",
    "compile_l1_dispatch_calls",
    "run_l1_dispatch_dry_run",
    "validate_l1_bound_plan_for_dispatch",
    "validate_l1_held_object_transitions",
    "validate_l1_runtime_held_object_gate",
]
