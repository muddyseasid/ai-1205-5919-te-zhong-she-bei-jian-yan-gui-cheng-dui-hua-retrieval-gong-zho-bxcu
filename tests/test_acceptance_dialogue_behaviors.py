"""Acceptance tests for the six multi-turn / authorization / caching behaviors.

These tests pin the behaviors demanded by the inspection dialogue specification:

1. A bare follow-up 「安全阀呢」 reuses only the focal equipment's parameters and the
   system can still ground a citation (no context clearing, no stale-device guessing).
2. Switching to another device must never carry over the previous device's pressure/medium.
3. Sparse vs. rich trade authorizations both still retrieve valid clauses for normal
   in-domain phrasing, while out-of-domain questions are rejected.
4. Small-then-large ``top_k`` retrieval and a changed pressure must return exactly the
   same entries (and order) as a direct retrieval, thanks to cache-key scoping.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from boiler_inspect_rag.cli import BoilerInspectEngine
from boiler_inspect_rag.pressure_clause_search import PressureClauseSearchService
from boiler_inspect_rag.standard_supersede_dag import StandardSupersedeDagService
from boiler_inspect_rag.trade_role_acl_gate import (
    InspectorCredential,
    TradeRoleAclGateService,
)
from boiler_inspect_rag.vessel_turn_resolver import VesselTurnResolverService


class TestBareSafetyValveFollowUp(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = VesselTurnResolverService()

    def test_bare_valve_question_reuses_focal_device_parameters(self) -> None:
        """「安全阀呢」 keeps the host equipment tag/pressure/medium and flags anaphora."""
        history = ["准备定检蒸汽锅炉 GL-2024-09，工作压力 2.5MPa，介质为饱和蒸汽。"]
        res = self.resolver.resolve_turns("安全阀呢", history=history)
        state = res.equipment_state
        self.assertTrue(state.anaphora_resolved)
        self.assertEqual(state.resolved_from_turn, 0)
        self.assertEqual(state.equipment_tag, "GL-2024-09")
        self.assertEqual(state.equipment_type, "safety_valve")
        self.assertAlmostEqual(state.pressure_mpa or 0.0, 2.5, places=4)
        self.assertEqual(state.medium, "饱和蒸汽")
        # The rewritten query must carry the host device's scoped parameters explicitly.
        self.assertIn("GL-2024-09", res.rewritten_query)
        self.assertIn("2.5MPa", res.rewritten_query)

    def test_bare_valve_followup_still_produces_grounded_citation(self) -> None:
        """End-to-end: a bare valve follow-up yields a VERIFIED checklist with exact spans."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = BoilerInspectEngine(db_path=Path(tmpdir) / "bare_valve.db")
            try:
                out = engine.ask(
                    inspector_id="INSP-3108",
                    certified_trades=["BOILER_PERIODIC"],
                    history=["准备定检蒸汽锅炉 GL-2024-09，工作压力 2.5MPa，介质为饱和蒸汽。"],
                    query="安全阀呢",
                    session_id="SES-BARE-VALVE",
                )
                self.assertEqual(out["checklist"]["status"], "VERIFIED")
                self.assertTrue(out["checklist"]["all_spans_grounded"])
                self.assertTrue(out["checklist"]["zero_unauthorized_citations"])
                # Every cited step carries verifiable char/byte offsets into clause text.
                for step in out["checklist"]["steps"]:
                    self.assertTrue(step["span_verified"])
                    self.assertIn("evidence_quote", step)
            finally:
                engine.close()


class TestDeviceSwitchParameterIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = VesselTurnResolverService()

    def test_new_device_does_not_inherit_stale_pressure_or_medium(self) -> None:
        """Retrieval for another device must not be scoped by the old pressure/medium."""
        history = ["蒸汽锅炉 GL-2024-09 工作压力 2.5MPa 介质饱和蒸汽"]
        res = self.resolver.resolve_turns("查压力容器 PV-900 的耐压试验", history=history)
        state = res.equipment_state
        self.assertEqual(state.equipment_type, "pressure_vessel")
        self.assertEqual(state.equipment_tag, "PV-900")
        self.assertIsNone(state.pressure_mpa)
        self.assertIsNone(state.medium)
        self.assertNotIn("2.5MPa", res.rewritten_query)
        self.assertNotIn("饱和蒸汽", res.rewritten_query)

    def test_switching_back_restores_original_device_scope(self) -> None:
        """Returning to a previously mentioned device restores its own parameters."""
        history = [
            "蒸汽锅炉 GL-2024-09 工作压力 2.5MPa 介质饱和蒸汽",
            "压力容器 PV-900 设计压力 1.6MPa 介质液氨",
        ]
        back = self.resolver.resolve_turns("回到 GL-2024-09 继续查", history=history)
        self.assertEqual(back.equipment_state.equipment_tag, "GL-2024-09")
        self.assertAlmostEqual(back.equipment_state.pressure_mpa or 0.0, 2.5, places=4)
        self.assertEqual(back.equipment_state.medium, "饱和蒸汽")

        vessel = self.resolver.resolve_turns("PV-900 还有什么核查项", history=history)
        self.assertEqual(vessel.equipment_state.equipment_tag, "PV-900")
        self.assertAlmostEqual(vessel.equipment_state.pressure_mpa or 0.0, 1.6, places=4)
        self.assertEqual(vessel.equipment_state.medium, "液氨")

    def test_end_to_end_device_search_excludes_old_pressure_bonus(self) -> None:
        """The pressure bonus in ranking must not fire for a device that stated no pressure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = BoilerInspectEngine(db_path=Path(tmpdir) / "switch.db")
            try:
                out = engine.ask(
                    inspector_id="INSP-4205",
                    certified_trades=["VESSEL_COMPREHENSIVE", "SAFETY_VALVE_BENCH"],
                    history=["蒸汽锅炉 GL-2024-09 工作压力 2.5MPa 介质饱和蒸汽"],
                    query="查压力容器 PV-900 的耐压试验",
                    session_id="SES-SWITCH",
                )
                # Turn resolution confirms no stale pressure reached the retrieval layer.
                self.assertIsNone(out["turn_resolution"]["equipment_state"]["pressure_mpa"])
                self.assertEqual(out["checklist"]["status"], "VERIFIED")
            finally:
                engine.close()


class TestAuthorizationBreadthAndOod(unittest.TestCase):
    def _ask(self, db: Path, trades: list[str], query: str) -> dict:
        engine = BoilerInspectEngine(db_path=Path(db))
        try:
            return engine.ask(inspector_id="INSP-X", certified_trades=trades, query=query)
        finally:
            engine.close()

    def test_sparse_and_rich_authorization_both_retrieve_in_domain(self) -> None:
        """A single-trade inspector and a multi-trade inspector both get valid in-domain hits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sparse = self._ask(Path(tmpdir) / "s.db", ["BOILER_PERIODIC"], "蒸汽锅炉水压试验压力系数")
            self.assertEqual(sparse["checklist"]["status"], "VERIFIED")
            self.assertGreaterEqual(len(sparse["search_response"]["hits"]), 1)

            rich = self._ask(
                Path(tmpdir) / "r.db",
                ["VESSEL_COMPREHENSIVE", "SAFETY_VALVE_BENCH"],
                "安全阀整定压力和密封试验",
            )
            self.assertEqual(rich["checklist"]["status"], "VERIFIED")
            self.assertGreaterEqual(len(rich["search_response"]["hits"]), 1)
            # Rich authorization never leaks clauses outside its certified trades.
            self.assertTrue(rich["checklist"]["zero_unauthorized_citations"])

    def test_out_of_domain_question_rejected_even_with_full_authorization(self) -> None:
        """Finance/noise queries are OOD-abstained regardless of how broad the trade scope is."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ood = self._ask(
                Path(tmpdir) / "ood.db",
                ["VESSEL_COMPREHENSIVE", "SAFETY_VALVE_BENCH", "BOILER_PERIODIC"],
                "今天股市行情和加密货币基金定投怎么选",
            )
            self.assertTrue(ood["search_response"]["is_ood_rejected"])
            self.assertEqual(ood["search_response"]["reason_code"], "ERR_OOD_QUERY_REJECTED")
            self.assertEqual(ood["checklist"]["status"], "OOD_ABSTAIN")
            self.assertEqual(ood["checklist"]["steps"], [])


class TestCacheOrderAndInvalidationConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.dag = StandardSupersedeDagService()
        self.search = PressureClauseSearchService(supersede_service=self.dag)
        self.resolver = VesselTurnResolverService()
        self.gate = TradeRoleAclGateService()
        self.cred = InspectorCredential(
            inspector_id="INSP-3108",
            certified_trades=("BOILER_PERIODIC",),
        )

    def _acl(self, turn):
        return self.gate.filter_authorized_clauses(
            self.cred, self.search.export_security_metadata(), turn.rewritten_query
        )

    def test_small_then_large_top_k_matches_direct_retrieval_order(self) -> None:
        """A cached small-k response must not truncate a later large-k request."""
        turn = self.resolver.resolve_turns("额定蒸汽压力2.5MPa蒸汽锅炉水压试验压力倍数")
        acl = self._acl(turn)

        small = self.search.search(turn, acl, top_k=2)
        small_ids = [h.clause.clause_id for h in small.hits]

        large_after = self.search.search(turn, acl, top_k=5)
        self.assertFalse(large_after.cache_hit)
        large_ids = [h.clause.clause_id for h in large_after.hits]

        # A fresh service (cold cache) requesting top_k=5 directly gives the reference order.
        fresh_dag = StandardSupersedeDagService()
        fresh = PressureClauseSearchService(supersede_service=fresh_dag)
        fresh_acl = TradeRoleAclGateService().filter_authorized_clauses(
            self.cred, fresh.export_security_metadata(), turn.rewritten_query
        )
        direct_ids = [h.clause.clause_id for h in fresh.search(turn, fresh_acl, top_k=5).hits]

        self.assertEqual(large_ids, direct_ids)
        self.assertEqual(small_ids, direct_ids[:2])

    def test_changed_pressure_uses_distinct_cache_entry_and_matches_direct(self) -> None:
        """Changing pressure changes the cache key and the ranking matches a direct query."""
        turn_a = self.resolver.resolve_turns("蒸汽锅炉 GL-2024-09 工作压力 2.5MPa 水压试验压力系数")
        turn_b = self.resolver.resolve_turns("蒸汽锅炉 GL-2024-09 工作压力 6.3MPa 水压试验压力系数")
        acl_a = self._acl(turn_a)
        acl_b = self._acl(turn_b)

        first = self.search.search(turn_a, acl_a, top_k=5)
        second = self.search.search(turn_b, acl_b, top_k=5)
        self.assertFalse(second.cache_hit)
        self.assertEqual(self.search.cache_size, 2)

        fresh = PressureClauseSearchService(supersede_service=StandardSupersedeDagService())
        fresh_acl = TradeRoleAclGateService().filter_authorized_clauses(
            self.cred, fresh.export_security_metadata(), turn_b.rewritten_query
        )
        direct_ids = [h.clause.clause_id for h in fresh.search(turn_b, fresh_acl, top_k=5).hits]
        self.assertEqual([h.clause.clause_id for h in second.hits], direct_ids)
        # The two pressures genuinely produce different rewritten queries (distinct keys).
        self.assertNotEqual(turn_a.rewritten_query, turn_b.rewritten_query)
        self.assertIsInstance(first.hits, tuple)


if __name__ == "__main__":
    unittest.main()
