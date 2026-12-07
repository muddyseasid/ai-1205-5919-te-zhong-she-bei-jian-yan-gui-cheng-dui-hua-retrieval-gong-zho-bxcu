"""Service facade for M1 multi-turn equipment coreference and offset alignment.

The resolver keeps parameter state *scoped per equipment entity* instead of in one
flat global slot. When the inspector switches to another device, pressure and medium
from the previous device must never leak into the new one; a bare follow-up such as
「安全阀呢」 reuses only the parameters of the equipment currently in focus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .contracts import (
    DialogueTurn,
    ResolvedEquipmentState,
    SpanAnchor,
    TurnResolutionResult,
)
from .turn_lexer import (
    build_aligned_normalization,
    extract_turn_anchors,
    tokenize_boiler_terms,
)

_EQUIPMENT_TYPE_ZH: dict[str, str] = {
    "boiler": "锅炉",
    "steam_drum": "锅筒",
    "pressure_vessel": "压力容器",
    "heat_exchanger": "换热器",
    "safety_valve": "安全阀",
    "weld_seam": "承压焊缝",
}

# Components are inspected *on* a host equipment; they never own an independent
# parameter scope and inherit the host equipment's pressure / medium / tag.
_COMPONENT_TYPES: frozenset[str] = frozenset({"safety_valve", "weld_seam", "steam_drum"})


@dataclass
class _EntityState:
    """Mutable per-equipment accumulation of resolved attributes across turns."""

    equipment_type: str | None = None
    equipment_tag: str | None = None
    pressure_mpa: float | None = None
    medium: str | None = None
    standard_hints: list[str] | None = None
    introduced_turn: int | None = None

    def entity_key(self) -> str:
        if self.equipment_tag is not None:
            return f"tag:{self.equipment_tag}"
        return f"type:{self.equipment_type}"


class VesselTurnResolverService:
    """Resolve equipment coreferences across turns while preserving exact raw char/byte spans."""

    def resolve_turns(
        self,
        current_query: str,
        history: Sequence[DialogueTurn | str] = (),
    ) -> TurnResolutionResult:
        """Merge prior dialogue context into current query and verify every span anchor."""
        # Per-equipment registry: entity_key -> accumulated state. Parameters stay scoped
        # to the device they were stated on, so switching devices cannot bleed stale values.
        registry: dict[str, _EntityState] = {}
        focal_key: str | None = None
        std_hints: list[str] = []

        def _register(info: dict[str, object], turn_no: int) -> str | None:
            """Upsert the equipment mentioned in one turn into the scoped registry."""
            eq_type = info["equipment_type"]
            eq_tag = info["equipment_tag"]
            if eq_type is None and eq_tag is None:
                return focal_key

            is_component = eq_type in _COMPONENT_TYPES
            if is_component and focal_key is not None:
                # A component mention (e.g. safety valve) attaches to the host in focus.
                key = focal_key
                entity = registry[key]
                if eq_type is not None:
                    entity.equipment_type = str(eq_type)
            else:
                provisional = _EntityState(
                    equipment_type=str(eq_type) if eq_type is not None else None,
                    equipment_tag=str(eq_tag) if eq_tag is not None else None,
                    introduced_turn=turn_no,
                )
                key = provisional.entity_key()
                entity = registry.get(key)
                if entity is None:
                    entity = provisional
                    registry[key] = entity
                else:
                    # Same device seen again: fill in any newly stated attributes.
                    if eq_type is not None:
                        entity.equipment_type = str(eq_type)
                    if eq_tag is not None:
                        entity.equipment_tag = str(eq_tag)

            if info["pressure_mpa"] is not None:
                entity.pressure_mpa = float(info["pressure_mpa"])  # type: ignore[arg-type]
            if info["medium"] is not None:
                entity.medium = str(info["medium"])
            if entity.standard_hints is None:
                entity.standard_hints = []
            for hint in info["standard_hints"]:  # type: ignore[attr-defined]
                if hint not in entity.standard_hints:
                    entity.standard_hints.append(hint)
                if hint not in std_hints:
                    std_hints.append(hint)
            return key

        # ---- Walk history turns in order, building the scoped registry ----
        for idx, item in enumerate(history):
            utterance = item.utterance if isinstance(item, DialogueTurn) else str(item)
            turn_no = item.turn_index if isinstance(item, DialogueTurn) else idx
            aligned_hist = build_aligned_normalization(utterance)
            _, hist_info = extract_turn_anchors(aligned_hist)
            new_key = _register(hist_info, turn_no)
            if new_key is not None:
                focal_key = new_key

        # ---- Process the current turn ----
        aligned_cur = build_aligned_normalization(current_query)
        cur_anchors, cur_info = extract_turn_anchors(aligned_cur)

        cur_type = cur_info["equipment_type"]
        cur_tag = cur_info["equipment_tag"]
        cur_is_component = cur_type in _COMPONENT_TYPES
        cur_names_device = cur_type is not None or cur_tag is not None
        has_anaphora = bool(cur_info["has_anaphora"])

        # Decide which entity the current turn refers to.
        anaphora_resolved = False
        resolved_from_turn: int | None = None

        if cur_names_device and not cur_is_component:
            # Explicit host equipment: resolve against its own scoped state (creating an
            # empty scope for a brand-new device, so no stale parameters are inherited).
            provisional = _EntityState(
                equipment_type=str(cur_type) if cur_type is not None else None,
                equipment_tag=str(cur_tag) if cur_tag is not None else None,
            )
            focal_key = provisional.entity_key()
            focal = registry.get(focal_key)
            if focal is None:
                focal = provisional
                registry[focal_key] = focal
            else:
                if cur_type is not None:
                    focal.equipment_type = str(cur_type)
                if cur_tag is not None:
                    focal.equipment_tag = str(cur_tag)
            # Reuse carried-over attributes only when this exact device was seen before.
            if focal.introduced_turn is not None:
                anaphora_resolved = True
                resolved_from_turn = focal.introduced_turn
        elif cur_names_device and cur_is_component:
            # Component mention. With anaphora or an existing host in focus, attach to that
            # host and inherit its parameters; otherwise start a fresh, empty component.
            if focal_key is not None and (has_anaphora or len(history) > 0):
                focal = registry[focal_key]
                focal.equipment_type = str(cur_type)
                anaphora_resolved = True
                resolved_from_turn = focal.introduced_turn
            else:
                focal = _EntityState(equipment_type=str(cur_type))
                focal_key = focal.entity_key()
                registry[focal_key] = focal
        elif has_anaphora and focal_key is not None:
            # Pure anaphora with no explicit device: continue the equipment in focus.
            focal = registry[focal_key]
            anaphora_resolved = True
            resolved_from_turn = focal.introduced_turn
        elif focal_key is not None:
            # No explicit device and no marker, but history exists: stay on the focal device.
            focal = registry[focal_key]
        else:
            # No context at all: whatever the current turn itself states.
            focal = _EntityState(
                equipment_type=str(cur_type) if cur_type is not None else None,
                equipment_tag=str(cur_tag) if cur_tag is not None else None,
            )
            focal_key = focal.entity_key()

        # Apply attributes stated explicitly in the current turn to the focal entity.
        if cur_info["pressure_mpa"] is not None:
            focal.pressure_mpa = float(cur_info["pressure_mpa"])  # type: ignore[arg-type]
        if cur_info["medium"] is not None:
            focal.medium = str(cur_info["medium"])
        if focal.standard_hints is None:
            focal.standard_hints = []
        for hint in cur_info["standard_hints"]:  # type: ignore[attr-defined]
            if hint not in focal.standard_hints:
                focal.standard_hints.append(hint)
            if hint not in std_hints:
                std_hints.append(hint)

        # resolved_from_turn should point at where the *carried-over* parameters came from.
        if anaphora_resolved and resolved_from_turn is None:
            resolved_from_turn = focal.introduced_turn

        state = ResolvedEquipmentState(
            equipment_type=focal.equipment_type,
            equipment_tag=focal.equipment_tag,
            pressure_mpa=focal.pressure_mpa,
            medium=focal.medium,
            standard_hints=tuple(std_hints),
            anaphora_resolved=anaphora_resolved,
            resolved_from_turn=resolved_from_turn if anaphora_resolved else None,
        )

        # Build the context prefix strictly from the focal device's own scoped attributes.
        context_prefixes: list[str] = []
        if focal.equipment_type and str(focal.equipment_type) not in str(cur_info["equipment_type"]):
            context_prefixes.append(_EQUIPMENT_TYPE_ZH.get(focal.equipment_type, focal.equipment_type))
        if focal.equipment_tag and focal.equipment_tag not in aligned_cur.norm_text.upper():
            context_prefixes.append(focal.equipment_tag)
        if focal.pressure_mpa is not None and cur_info["pressure_mpa"] is None:
            context_prefixes.append(f"{focal.pressure_mpa}MPa")
        if focal.medium and cur_info["medium"] is None:
            context_prefixes.append(focal.medium)

        rewritten = (
            f"[{' '.join(context_prefixes)}] {aligned_cur.norm_text}"
            if context_prefixes
            else aligned_cur.norm_text
        )

        verified = all(anchor.verify_against(current_query) for anchor in cur_anchors)
        tokens = tokenize_boiler_terms(rewritten)

        return TurnResolutionResult(
            raw_query=current_query,
            normalized_query=aligned_cur.norm_text,
            rewritten_query=rewritten,
            equipment_state=state,
            anchors=tuple(cur_anchors),
            query_tokens=tokens,
            alignment_verified=verified,
        )

    def verify_anchors(self, raw_text: str, anchors: Sequence[SpanAnchor]) -> bool:
        """Validate every anchor against raw string character and UTF-8 byte offsets."""
        return all(anchor.verify_against(raw_text) for anchor in anchors)
