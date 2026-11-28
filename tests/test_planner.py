"""Tests for the offline statistics exchange planner.

All statistics and plans in these tests are offline snapshots; no live
database is involved.
"""

import unittest

from stats_exchange import (
    CachedPlan,
    ColumnStats,
    ExchangePlanner,
    Relation,
    RelationKind,
    SampleType,
    StatsSnapshot,
)


def make_snapshot(oid, version, replica="r1",
                  sample_type=SampleType.FULL, sample_size=10000,
                  row_estimate=1000.0, columns=(),
                  annotated_compatible=False):
    return StatsSnapshot(
        relation_oid=oid,
        version=version,
        replica=replica,
        sample_type=sample_type,
        sample_size=sample_size,
        row_estimate=row_estimate,
        columns=columns,
        annotated_compatible=annotated_compatible,
    )


class OidIdentityTest(unittest.TestCase):
    """Same-named relations with different OIDs stay distinct."""

    def test_same_name_different_oid_not_merged(self):
        relations = [
            Relation(oid=101, schema="public", name="orders"),
            Relation(oid=202, schema="archive", name="orders"),
        ]
        planner = ExchangePlanner(relations)
        result = planner.plan_exchange([
            make_snapshot(101, version=3, row_estimate=500.0),
            make_snapshot(202, version=7, row_estimate=9000.0),
        ])
        self.assertEqual(result.effective_stats[101].row_estimate, 500.0)
        self.assertEqual(result.effective_stats[202].row_estimate, 9000.0)
        self.assertEqual(result.effective_stats[101].version, 3)
        self.assertEqual(result.effective_stats[202].version, 7)
        self.assertEqual(result.conflicts, [])

    def test_unknown_oid_is_unexchangeable(self):
        # OID reuse: a snapshot arrives for an OID no longer in the catalog.
        planner = ExchangePlanner([
            Relation(oid=101, schema="public", name="orders"),
        ])
        result = planner.plan_exchange([
            make_snapshot(999, version=1, row_estimate=10.0),
        ])
        self.assertEqual(len(result.unexchangeable), 1)
        self.assertEqual(result.unexchangeable[0].key.oid, 999)
        self.assertIn("OID reuse", result.unexchangeable[0].reason)
        self.assertEqual(result.effective_stats, {})

    def test_temp_relation_not_exchanged(self):
        planner = ExchangePlanner([
            Relation(oid=101, schema="public", name="orders"),
            Relation(oid=555, schema="pg_temp_3", name="orders",
                     kind=RelationKind.TEMP),
        ])
        result = planner.plan_exchange([
            make_snapshot(101, version=1),
            make_snapshot(555, version=1),
        ])
        self.assertIn(101, result.effective_stats)
        self.assertNotIn(555, result.effective_stats)
        reasons = [obj.reason for obj in result.unexchangeable]
        self.assertTrue(any("temporary" in r for r in reasons))


class VersionTest(unittest.TestCase):
    """Stale statistics must never override newer versions."""

    def test_stale_version_does_not_override(self):
        planner = ExchangePlanner([
            Relation(oid=101, schema="public", name="orders"),
        ])
        result = planner.plan_exchange([
            make_snapshot(101, version=5, replica="r1",
                          row_estimate=800.0),
            make_snapshot(101, version=2, replica="r2",
                          row_estimate=1.0),
        ])
        stats = result.effective_stats[101]
        self.assertEqual(stats.version, 5)
        self.assertEqual(stats.row_estimate, 800.0)
        self.assertEqual(stats.sources, ("r1",))


class PartitionTest(unittest.TestCase):
    """A partition parent must not assume all children are complete."""

    def setUp(self):
        self.relations = [
            Relation(oid=10, schema="public", name="events",
                     kind=RelationKind.PARTITION_PARENT,
                     children=(11, 12, 13)),
            Relation(oid=11, schema="public", name="events_2025",
                     kind=RelationKind.PARTITION_CHILD, parent_oid=10),
            Relation(oid=12, schema="public", name="events_2026",
                     kind=RelationKind.PARTITION_CHILD, parent_oid=10),
            Relation(oid=13, schema="public", name="events_2027",
                     kind=RelationKind.PARTITION_CHILD, parent_oid=10),
        ]

    def test_lagging_partition_makes_parent_partial(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(10, version=4, row_estimate=3000.0),
            make_snapshot(11, version=4, row_estimate=1000.0),
            make_snapshot(12, version=4, row_estimate=1000.0),
            # Child 13 lags: no snapshot exchanged.
        ])
        status = result.partition_status[10]
        self.assertEqual(status.state, "partial")
        self.assertEqual(status.covered_children, (11, 12))
        self.assertEqual(status.missing_children, (13,))

    def test_all_partitions_covered_makes_parent_complete(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(oid, version=4)
            for oid in (10, 11, 12, 13)
        ])
        status = result.partition_status[10]
        self.assertEqual(status.state, "complete")
        self.assertEqual(status.missing_children, ())


class InheritanceTest(unittest.TestCase):
    """Inheritance children fall back to parent stats, never vice versa."""

    def setUp(self):
        self.relations = [
            Relation(oid=20, schema="public", name="cities",
                     kind=RelationKind.INHERIT_PARENT, children=(21, 22)),
            Relation(oid=21, schema="public", name="cities_capital",
                     kind=RelationKind.INHERIT_CHILD, parent_oid=20),
            Relation(oid=22, schema="public", name="cities_small",
                     kind=RelationKind.INHERIT_CHILD, parent_oid=20),
        ]

    def test_child_without_stats_inherits_with_reduced_confidence(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(20, version=6, row_estimate=4000.0),
        ])
        inherited = result.effective_stats[21]
        self.assertEqual(inherited.inherited_from, 20)
        parent = result.effective_stats[20]
        self.assertLess(inherited.confidence, parent.confidence)
        self.assertEqual(inherited.row_estimate, parent.row_estimate)

    def test_child_with_own_stats_not_overwritten(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(20, version=6, row_estimate=4000.0),
            make_snapshot(21, version=2, row_estimate=50.0),
        ])
        child = result.effective_stats[21]
        self.assertIsNone(child.inherited_from)
        self.assertEqual(child.row_estimate, 50.0)


class HistogramConflictTest(unittest.TestCase):
    """Diverging histogram bounds are preserved with confidence info."""

    def test_conflicting_bounds_kept_with_confidence(self):
        bounds_a = ColumnStats(column="amount",
                               histogram_bounds=(0.0, 100.0, 500.0))
        bounds_b = ColumnStats(column="amount",
                               histogram_bounds=(0.0, 250.0, 900.0))
        planner = ExchangePlanner([
            Relation(oid=101, schema="public", name="orders"),
        ])
        result = planner.plan_exchange([
            make_snapshot(101, version=3, replica="r1",
                          sample_type=SampleType.SAMPLE,
                          sample_size=10000,
                          columns=(bounds_a,)),
            make_snapshot(101, version=3, replica="r2",
                          sample_type=SampleType.SAMPLE,
                          sample_size=5000,
                          columns=(bounds_b,)),
        ])
        conflicts = [c for c in result.conflicts
                     if c.kind == "histogram_bounds"]
        self.assertEqual(len(conflicts), 1)
        conflict = conflicts[0]
        self.assertEqual(conflict.column, "amount")
        variants = {v[0]: v for v in conflict.histogram_variants}
        self.assertEqual(variants["r1"][1], (0.0, 100.0, 500.0))
        self.assertEqual(variants["r2"][1], (0.0, 250.0, 900.0))
        # Confidence is recorded per variant; the larger sample wins.
        self.assertGreater(variants["r1"][2], variants["r2"][2])
        # The effective column keeps the most confident variant.
        effective_col = result.effective_stats[101].columns[0]
        self.assertEqual(effective_col.histogram_bounds,
                         (0.0, 100.0, 500.0))


class SampleTypeMixTest(unittest.TestCase):
    """Mixed sampling methods are not silently merged."""

    def setUp(self):
        self.relations = [
            Relation(oid=101, schema="public", name="orders"),
        ]

    def test_unannotated_mix_is_refused(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(101, version=3, replica="r1",
                          sample_type=SampleType.FULL),
            make_snapshot(101, version=3, replica="r2",
                          sample_type=SampleType.APPROX_HISTOGRAM),
        ])
        self.assertNotIn(101, result.effective_stats)
        conflicts = [c for c in result.conflicts
                     if c.kind == "sample_type"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual({s.replica for s in conflicts[0].sources},
                         {"r1", "r2"})
        self.assertTrue(any(
            "sample types" in obj.reason
            for obj in result.unexchangeable
        ))

    def test_annotated_mix_merges_with_lower_confidence(self):
        planner = ExchangePlanner(self.relations)
        result = planner.plan_exchange([
            make_snapshot(101, version=3, replica="r1",
                          sample_type=SampleType.FULL,
                          row_estimate=1000.0,
                          annotated_compatible=True),
            make_snapshot(101, version=3, replica="r2",
                          sample_type=SampleType.SAMPLE,
                          sample_size=8000,
                          row_estimate=1200.0,
                          annotated_compatible=True),
        ])
        stats = result.effective_stats[101]
        self.assertEqual(result.conflicts, [])
        low, high = stats.deviation
        self.assertEqual((low, high), (1000.0, 1200.0))
        self.assertLess(stats.confidence, 1.0)
        self.assertTrue(low <= stats.row_estimate <= high)


class PlanCacheTest(unittest.TestCase):
    """Only plans whose dependencies really changed are invalidated."""

    def test_selective_invalidation(self):
        relations = [
            Relation(oid=101, schema="public", name="orders"),
            Relation(oid=102, schema="public", name="customers"),
        ]
        plans = [
            CachedPlan(plan_id="p1", statement="SELECT * FROM orders",
                       depends_on=(101,),
                       stats_versions={101: 2}),
            CachedPlan(plan_id="p2", statement="SELECT * FROM customers",
                       depends_on=(102,),
                       stats_versions={102: 4}),
            CachedPlan(plan_id="p3", statement="SELECT 1",
                       depends_on=(), stats_versions={}),
        ]
        planner = ExchangePlanner(relations, plans)
        result = planner.plan_exchange([
            make_snapshot(101, version=3),  # newer than p1's version 2
            make_snapshot(102, version=4),  # same as p2's version
        ])
        self.assertEqual(result.invalidated_plans, ["p1"])

    def test_repeat_execution_is_stable(self):
        relations = [
            Relation(oid=101, schema="public", name="orders"),
        ]
        snapshots = [make_snapshot(101, version=3)]
        plans = [
            CachedPlan(plan_id="p1", statement="SELECT * FROM orders",
                       depends_on=(101,), stats_versions={101: 2}),
        ]
        first = ExchangePlanner(relations, plans).plan_exchange(snapshots)
        second = ExchangePlanner(relations, plans).plan_exchange(snapshots)
        self.assertEqual(first.invalidated_plans, second.invalidated_plans)
        self.assertEqual(
            first.effective_stats[101].row_estimate,
            second.effective_stats[101].row_estimate,
        )
        # After the cache is refreshed to the accepted version, the same
        # exchange invalidates nothing -- no global flush, no churn.
        refreshed = [
            CachedPlan(plan_id="p1", statement="SELECT * FROM orders",
                       depends_on=(101,), stats_versions={101: 3}),
        ]
        third = ExchangePlanner(relations, refreshed).plan_exchange(snapshots)
        self.assertEqual(third.invalidated_plans, [])


if __name__ == "__main__":
    unittest.main()
