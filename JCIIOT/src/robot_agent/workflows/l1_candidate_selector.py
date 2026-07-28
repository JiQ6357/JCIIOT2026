"""Deterministic, offline-only candidate selection for the JCIIOT L1 task.

This module is pure data processing. It does not import or call an API, VLM,
MuJoCo environment, physics policy, skill, thread, or subprocess.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any


SELECTION_POLICY_VERSION = "l1_candidate_selection_v1"
DEFAULT_SELECTION_POLICY: dict[str, Any] = {
    "policy_version": SELECTION_POLICY_VERSION,
    "visibility_confidence_threshold": 0.80,
    "motion_cost_tie_tolerance": 0.05,
    "tie_breaker": "lexicographic_instance_id",
    "require_complete_safety_evidence": True,
}

_POLICY_KEYS = frozenset(DEFAULT_SELECTION_POLICY)
_REQUIRED_OBSERVATION_KEYS = frozenset(
    {
        "instance_id",
        "category_match",
        "station_match",
        "visible",
        "visibility_confidence",
        "reachable",
        "path_clear",
        "grasp_area_clear",
        "estimated_motion_cost",
        "evidence_source",
        "observation_timestamp",
    }
)
_OPTIONAL_OBSERVATION_KEYS = frozenset(
    {
        "coordinate_frame",
        "position_unit",
        "cost_type",
        "evidence_quality",
        "motion_cost_details",
    }
)
_OBSERVATION_KEYS = _REQUIRED_OBSERVATION_KEYS | _OPTIONAL_OBSERVATION_KEYS
_SECRET_RE = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|bearer)\s*[:=]\s*[\"']?"
    r"[A-Za-z0-9_.\-]{12,}"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)"
)


class CandidateSelectionReasonCode:
    """Stable reason codes for local selection and audit records."""

    SELECTED_UNIQUE_ELIGIBLE = "SELECTED_UNIQUE_ELIGIBLE"
    SELECTED_LOWEST_MOTION_COST = "SELECTED_LOWEST_MOTION_COST"
    SELECTED_DETERMINISTIC_TIE_BREAK = "SELECTED_DETERMINISTIC_TIE_BREAK"
    AMBIGUOUS_INSUFFICIENT_SAFETY_EVIDENCE = (
        "AMBIGUOUS_INSUFFICIENT_SAFETY_EVIDENCE"
    )
    AMBIGUOUS_INSUFFICIENT_CANDIDATE_EVIDENCE = (
        "AMBIGUOUS_INSUFFICIENT_CANDIDATE_EVIDENCE"
    )
    AMBIGUOUS_MOTION_COST_UNAVAILABLE = "AMBIGUOUS_MOTION_COST_UNAVAILABLE"
    NO_ELIGIBLE_CANDIDATE = "NO_ELIGIBLE_CANDIDATE"
    INVALID_VALID_CANDIDATES = "INVALID_VALID_CANDIDATES"
    INVALID_CANDIDATE_OBSERVATIONS = "INVALID_CANDIDATE_OBSERVATIONS"
    OBSERVATION_OUTSIDE_VALID_SET = "OBSERVATION_OUTSIDE_VALID_SET"
    INVALID_SELECTION_POLICY = "INVALID_SELECTION_POLICY"


@dataclass(frozen=True)
class CandidateSelectionDecision:
    """Immutable result of one deterministic candidate-selection evaluation."""

    status: str
    selected_instance: str | None
    valid_candidates: tuple[str, ...]
    eligible_candidates: tuple[str, ...]
    rejected_candidates: tuple[dict[str, Any], ...]
    reason_code: str
    reasons: tuple[str, ...]
    evidence: tuple[dict[str, Any], ...]
    safe_to_update_scene_context: bool
    confidence: float
    selection_policy: dict[str, Any]
    candidate_set_hash: str
    selected_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "selected_instance": self.selected_instance,
            "valid_candidates": list(self.valid_candidates),
            "eligible_candidates": list(self.eligible_candidates),
            "rejected_candidates": copy.deepcopy(list(self.rejected_candidates)),
            "reason_code": self.reason_code,
            "reasons": list(self.reasons),
            "evidence": copy.deepcopy(list(self.evidence)),
            "safe_to_update_scene_context": self.safe_to_update_scene_context,
            "confidence": self.confidence,
            "selection_policy": copy.deepcopy(self.selection_policy),
            "candidate_set_hash": self.candidate_set_hash,
            "selected_at": self.selected_at,
        }


def candidate_set_hash(valid_candidates: Collection[str]) -> str:
    """Return a stable hash of a candidate set, independent of input order."""

    values = _normalize_valid_candidates(valid_candidates)
    encoded = json.dumps(
        sorted(values),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_safe_copy(value: object, *, label: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc
    text = json.dumps(copied, ensure_ascii=False, sort_keys=True)
    if _SECRET_RE.search(text):
        raise ValueError(f"{label} contains secret-like data")
    if _ABSOLUTE_PATH_RE.search(text):
        raise ValueError(f"{label} contains an absolute/private path")
    return copied


def _normalize_valid_candidates(
    valid_candidates: Collection[str],
) -> tuple[str, ...]:
    if isinstance(valid_candidates, (str, bytes)) or not isinstance(
        valid_candidates, Collection
    ):
        raise ValueError("valid_candidates must be a non-empty collection")
    values: list[str] = []
    for item in valid_candidates:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("valid_candidates must contain non-empty strings")
        value = item.strip()
        if value in values:
            raise ValueError("valid_candidates must not contain duplicates")
        values.append(value)
    if not values:
        raise ValueError("valid_candidates must be non-empty")
    _json_safe_copy(values, label="valid_candidates")
    return tuple(values)


def _normalize_policy(selection_policy: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(selection_policy, Mapping):
        raise ValueError("selection_policy must be a mapping")
    unknown = set(selection_policy).difference(_POLICY_KEYS)
    missing = _POLICY_KEYS.difference(selection_policy)
    if unknown or missing:
        raise ValueError(
            f"selection_policy keys mismatch; missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )
    policy = _json_safe_copy(dict(selection_policy), label="selection_policy")
    if policy["policy_version"] != SELECTION_POLICY_VERSION:
        raise ValueError("selection_policy version is unsupported")
    threshold = policy["visibility_confidence_threshold"]
    tolerance = policy["motion_cost_tie_tolerance"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ValueError("visibility_confidence_threshold must be within [0, 1]")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or float(tolerance) < 0.0
    ):
        raise ValueError("motion_cost_tie_tolerance must be finite and non-negative")
    if policy["tie_breaker"] != "lexicographic_instance_id":
        raise ValueError("only lexicographic_instance_id tie-breaker is allowed")
    if policy["require_complete_safety_evidence"] is not True:
        raise ValueError("complete safety evidence must remain required")
    policy["visibility_confidence_threshold"] = float(threshold)
    policy["motion_cost_tie_tolerance"] = float(tolerance)
    return policy


def _normalize_observations(
    candidate_observations: (
        Collection[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]]
    ),
) -> tuple[dict[str, Any], ...]:
    keyed_observations: Mapping[str, Mapping[str, Any]] | None = None
    if isinstance(candidate_observations, Mapping):
        keyed_observations = candidate_observations
        observation_values: Collection[Mapping[str, Any]] = tuple(
            candidate_observations.values()
        )
    else:
        observation_values = candidate_observations
    if isinstance(observation_values, (str, bytes)) or not isinstance(
        observation_values, Collection
    ):
        raise ValueError("candidate_observations must be a collection")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(observation_values):
        if not isinstance(value, Mapping):
            raise ValueError(f"candidate_observations[{index}] must be a mapping")
        unknown = set(value).difference(_OBSERVATION_KEYS)
        missing = _REQUIRED_OBSERVATION_KEYS.difference(value)
        if unknown or missing:
            raise ValueError(
                f"candidate_observations[{index}] keys mismatch; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        item = _json_safe_copy(
            dict(value),
            label=f"candidate_observations[{index}]",
        )
        for key in _OPTIONAL_OBSERVATION_KEYS:
            item.setdefault(key, None)
        instance_id = item["instance_id"]
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError("instance_id must be a non-empty string")
        instance_id = instance_id.strip()
        if keyed_observations is not None:
            matching_keys = [
                key
                for key, candidate in keyed_observations.items()
                if candidate is value
            ]
            if (
                len(matching_keys) != 1
                or not isinstance(matching_keys[0], str)
                or matching_keys[0] != instance_id
            ):
                raise ValueError(
                    "candidate observation mapping keys must equal instance_id"
                )
        if instance_id in seen:
            raise ValueError("candidate observation IDs must be unique")
        seen.add(instance_id)
        item["instance_id"] = instance_id
        for key in ("category_match", "station_match", "visible"):
            if item[key] is not None and not isinstance(item[key], bool):
                raise ValueError(f"{key} must be boolean or null")
        confidence = item["visibility_confidence"]
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0.0 <= float(confidence) <= 1.0
        ):
            raise ValueError("visibility_confidence must be null or within [0, 1]")
        item["visibility_confidence"] = (
            None if confidence is None else float(confidence)
        )
        for key in ("reachable", "path_clear", "grasp_area_clear"):
            if item[key] is not None and not isinstance(item[key], bool):
                raise ValueError(f"{key} must be boolean or null")
        cost = item["estimated_motion_cost"]
        if cost is not None and (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(float(cost))
            or float(cost) < 0.0
        ):
            raise ValueError(
                "estimated_motion_cost must be finite, non-negative, or null"
            )
        item["estimated_motion_cost"] = None if cost is None else float(cost)
        sources = item["evidence_source"]
        if not isinstance(sources, list) or not all(
            isinstance(source, str) and source.strip() for source in sources
        ):
            raise ValueError("evidence_source must be a list of non-empty strings")
        item["evidence_source"] = [source.strip() for source in sources]
        timestamp = item["observation_timestamp"]
        if timestamp is not None and (
            not isinstance(timestamp, str) or not timestamp.strip()
        ):
            raise ValueError("observation_timestamp must be a non-empty string or null")
        item["observation_timestamp"] = (
            None if timestamp is None else timestamp.strip()
        )
        for key in ("coordinate_frame", "position_unit", "cost_type"):
            if item[key] is not None and (
                not isinstance(item[key], str) or not item[key].strip()
            ):
                raise ValueError(f"{key} must be a non-empty string or null")
            item[key] = None if item[key] is None else item[key].strip()
        for key in ("evidence_quality", "motion_cost_details"):
            if item[key] is not None and not isinstance(item[key], Mapping):
                raise ValueError(f"{key} must be a mapping or null")
        normalized.append(item)
    return tuple(normalized)


def _invalid_decision(
    *,
    reason_code: str,
    reason: str,
    valid_candidates: tuple[str, ...] = (),
    rejected_candidates: tuple[dict[str, Any], ...] = (),
    selection_policy: Mapping[str, Any] | None = None,
) -> CandidateSelectionDecision:
    valid_hash = (
        candidate_set_hash(valid_candidates) if valid_candidates else ""
    )
    return CandidateSelectionDecision(
        status="invalid_input",
        selected_instance=None,
        valid_candidates=valid_candidates,
        eligible_candidates=(),
        rejected_candidates=rejected_candidates,
        reason_code=reason_code,
        reasons=(reason,),
        evidence=(),
        safe_to_update_scene_context=False,
        confidence=0.0,
        selection_policy=copy.deepcopy(dict(selection_policy or {})),
        candidate_set_hash=valid_hash,
        selected_at=None,
    )


def select_l1_candidate(
    *,
    valid_candidates: Collection[str],
    candidate_observations: (
        Collection[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]]
    ),
    selection_policy: Mapping[str, Any],
) -> CandidateSelectionDecision:
    """Select one valid L1 instance using explicit, deterministic evidence."""

    try:
        valid = _normalize_valid_candidates(valid_candidates)
    except ValueError as exc:
        return _invalid_decision(
            reason_code=CandidateSelectionReasonCode.INVALID_VALID_CANDIDATES,
            reason=str(exc),
        )
    try:
        policy = _normalize_policy(selection_policy)
    except ValueError as exc:
        return _invalid_decision(
            reason_code=CandidateSelectionReasonCode.INVALID_SELECTION_POLICY,
            reason=str(exc),
            valid_candidates=valid,
        )
    try:
        observations = _normalize_observations(candidate_observations)
    except ValueError as exc:
        return _invalid_decision(
            reason_code=CandidateSelectionReasonCode.INVALID_CANDIDATE_OBSERVATIONS,
            reason=str(exc),
            valid_candidates=valid,
            selection_policy=policy,
        )

    outside = sorted(
        item["instance_id"]
        for item in observations
        if item["instance_id"] not in valid
    )
    if outside:
        rejected = tuple(
            {
                "instance_id": instance_id,
                "reason_codes": [
                    CandidateSelectionReasonCode.OBSERVATION_OUTSIDE_VALID_SET
                ],
                "reasons": ["candidate is outside the configured valid set"],
            }
            for instance_id in outside
        )
        return _invalid_decision(
            reason_code=CandidateSelectionReasonCode.OBSERVATION_OUTSIDE_VALID_SET,
            reason="candidate observations contain an instance outside the valid set",
            valid_candidates=valid,
            rejected_candidates=rejected,
            selection_policy=policy,
        )

    by_id = {item["instance_id"]: item for item in observations}
    threshold = policy["visibility_confidence_threshold"]
    rejected: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    evaluation_evidence: list[dict[str, Any]] = []
    unresolved_by_candidate: dict[str, list[str]] = {}
    for instance_id in valid:
        item = by_id.get(instance_id)
        reason_codes: list[str] = []
        reasons: list[str] = []
        unresolved_codes: list[str] = []
        if item is None:
            reason_codes.append("MISSING_OBSERVATION")
            reasons.append("no current observation was supplied")
        else:
            checks = (
                ("CATEGORY_MISMATCH", "category_match", "category does not match"),
                ("STATION_MISMATCH", "station_match", "station does not match"),
                ("NOT_VISIBLE", "visible", "candidate is not visible"),
            )
            for code, key, message in checks:
                if item[key] is False:
                    reason_codes.append(code)
                    reasons.append(message)
                elif item[key] is None:
                    unresolved_codes.append(f"{key.upper()}_EVIDENCE_MISSING")
            if item["visibility_confidence"] is None:
                unresolved_codes.append("VISIBILITY_CONFIDENCE_MISSING")
            elif item["visibility_confidence"] < threshold:
                reason_codes.append("LOW_VISIBILITY_CONFIDENCE")
                reasons.append(
                    "visibility confidence is below the fixed threshold"
                )
            for code, key, message in (
                ("UNREACHABLE", "reachable", "candidate is unreachable"),
                ("PATH_BLOCKED", "path_clear", "candidate path is blocked"),
                (
                    "GRASP_AREA_BLOCKED",
                    "grasp_area_clear",
                    "candidate grasp area is blocked",
                ),
            ):
                if item[key] is False:
                    reason_codes.append(code)
                    reasons.append(message)
                elif item[key] is None:
                    unresolved_codes.append(f"{key.upper()}_EVIDENCE_MISSING")
        if reason_codes:
            rejected.append(
                {
                    "instance_id": instance_id,
                    "reason_codes": reason_codes,
                    "reasons": reasons,
                }
            )
        else:
            eligible.append(item)
            if unresolved_codes:
                unresolved_by_candidate[instance_id] = unresolved_codes
        evaluation_evidence.append(
            {
                "instance_id": instance_id,
                "eligible": not reason_codes,
                "reason_codes": reason_codes,
                "unresolved_reason_codes": unresolved_codes,
                "observation": copy.deepcopy(item),
            }
        )

    valid_hash = candidate_set_hash(valid)
    eligible_ids = tuple(item["instance_id"] for item in eligible)
    if not eligible:
        return CandidateSelectionDecision(
            status="no_valid_candidate",
            selected_instance=None,
            valid_candidates=valid,
            eligible_candidates=(),
            rejected_candidates=tuple(rejected),
            reason_code=CandidateSelectionReasonCode.NO_ELIGIBLE_CANDIDATE,
            reasons=("no candidate satisfies the mandatory eligibility checks",),
            evidence=tuple(evaluation_evidence),
            safe_to_update_scene_context=False,
            confidence=0.0,
            selection_policy=policy,
            candidate_set_hash=valid_hash,
            selected_at=None,
        )

    if unresolved_by_candidate:
        unresolved_codes = {
            code
            for codes in unresolved_by_candidate.values()
            for code in codes
        }
        safety_only = unresolved_codes.issubset(
            {
                "REACHABLE_EVIDENCE_MISSING",
                "PATH_CLEAR_EVIDENCE_MISSING",
                "GRASP_AREA_CLEAR_EVIDENCE_MISSING",
            }
        )
        return CandidateSelectionDecision(
            status="ambiguous",
            selected_instance=None,
            valid_candidates=valid,
            eligible_candidates=eligible_ids,
            rejected_candidates=tuple(rejected),
            reason_code=(
                CandidateSelectionReasonCode.AMBIGUOUS_INSUFFICIENT_SAFETY_EVIDENCE
                if safety_only
                else CandidateSelectionReasonCode.AMBIGUOUS_INSUFFICIENT_CANDIDATE_EVIDENCE
            ),
            reasons=(
                "one or more non-rejected candidates lack required current "
                "selection evidence",
            ),
            evidence=tuple(evaluation_evidence),
            safe_to_update_scene_context=False,
            confidence=0.0,
            selection_policy=policy,
            candidate_set_hash=valid_hash,
            selected_at=None,
        )

    selected: dict[str, Any] | None = None
    reason_code: str
    reasons: tuple[str, ...]
    if len(eligible) == 1:
        selected = eligible[0]
        reason_code = CandidateSelectionReasonCode.SELECTED_UNIQUE_ELIGIBLE
        reasons = ("exactly one candidate passed all eligibility and safety checks",)
    else:
        if any(item["estimated_motion_cost"] is None for item in eligible):
            return CandidateSelectionDecision(
                status="ambiguous",
                selected_instance=None,
                valid_candidates=valid,
                eligible_candidates=eligible_ids,
                rejected_candidates=tuple(rejected),
                reason_code=(
                    CandidateSelectionReasonCode.AMBIGUOUS_MOTION_COST_UNAVAILABLE
                ),
                reasons=(
                    "multiple safe candidates remain but comparable motion cost "
                    "evidence is incomplete",
                ),
                evidence=tuple(evaluation_evidence),
                safe_to_update_scene_context=False,
                confidence=0.0,
                selection_policy=policy,
                candidate_set_hash=valid_hash,
                selected_at=None,
            )
        minimum_cost = min(item["estimated_motion_cost"] for item in eligible)
        tied = sorted(
            (
                item
                for item in eligible
                if abs(item["estimated_motion_cost"] - minimum_cost)
                <= policy["motion_cost_tie_tolerance"]
            ),
            key=lambda item: item["instance_id"],
        )
        selected = tied[0]
        if len(tied) == 1:
            reason_code = CandidateSelectionReasonCode.SELECTED_LOWEST_MOTION_COST
            reasons = (
                "all candidates had complete safety and motion-cost evidence; "
                "the minimum-cost candidate was selected",
            )
        else:
            reason_code = (
                CandidateSelectionReasonCode.SELECTED_DETERMINISTIC_TIE_BREAK
            )
            reasons = (
                "motion costs were within the fixed tolerance; lexicographic "
                "instance ID order resolved the tie",
            )

    selected_id = selected["instance_id"]
    selected_evidence = copy.deepcopy(evaluation_evidence)
    selected_evidence.append(
        {
            "selection": {
                "selected_instance": selected_id,
                "reason_code": reason_code,
                "visibility_confidence": selected["visibility_confidence"],
                "estimated_motion_cost": selected["estimated_motion_cost"],
                "evidence_source": selected["evidence_source"],
            }
        }
    )
    return CandidateSelectionDecision(
        status="selected",
        selected_instance=selected_id,
        valid_candidates=valid,
        eligible_candidates=eligible_ids,
        rejected_candidates=tuple(rejected),
        reason_code=reason_code,
        reasons=reasons,
        evidence=tuple(selected_evidence),
        safe_to_update_scene_context=True,
        confidence=selected["visibility_confidence"],
        selection_policy=policy,
        candidate_set_hash=valid_hash,
        selected_at=selected["observation_timestamp"],
    )


def apply_candidate_selection_to_scene_context(
    scene_context: Mapping[str, Any],
    decision: CandidateSelectionDecision,
) -> dict[str, Any]:
    """Return a copied scene context with a selected candidate, or null safely."""

    if not isinstance(scene_context, Mapping):
        raise ValueError("scene_context must be a mapping")
    if not isinstance(decision, CandidateSelectionDecision):
        raise ValueError("decision must be CandidateSelectionDecision")
    scene = _json_safe_copy(dict(scene_context), label="scene_context")
    current_candidates = scene.get("candidate_instances")
    if current_candidates is not None:
        if not isinstance(current_candidates, list) or set(current_candidates) != set(
            decision.valid_candidates
        ):
            raise ValueError("scene candidate set does not match decision")
    scene["candidate_instances"] = list(decision.valid_candidates)
    scene["resolved_object_instance"] = None
    scene["selection_reason_code"] = decision.reason_code
    scene["selection_evidence"] = copy.deepcopy(list(decision.evidence))
    scene["selection_policy"] = copy.deepcopy(decision.selection_policy)
    scene["selected_at"] = decision.selected_at
    scene["candidate_set_hash"] = decision.candidate_set_hash

    if decision.status == "selected":
        if (
            not decision.safe_to_update_scene_context
            or decision.selected_instance not in decision.valid_candidates
        ):
            raise ValueError("selected decision is not safe for scene update")
        scene["resolved_object_instance"] = decision.selected_instance
    return scene


__all__ = [
    "CandidateSelectionDecision",
    "CandidateSelectionReasonCode",
    "DEFAULT_SELECTION_POLICY",
    "SELECTION_POLICY_VERSION",
    "apply_candidate_selection_to_scene_context",
    "candidate_set_hash",
    "select_l1_candidate",
]
