"""Statistics exchange planner.

Given offline statistics snapshots collected on several replicas, decide
which statistics each relation object may accept, merge what is safely
mergeable, keep conflicts where it is not, and work out which cached plans
must be invalidated -- never a global cache flush.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import (
    CachedPlan,
    ColumnStats,
    Relation,
    RelationKind,
    RelationKey,
    SampleType,
    StatsSnapshot,
)


@dataclass(frozen=True)
class ConflictSource:
    replica: str
    version: int
    sample_type: SampleType
    detail: str


@dataclass
class Conflict:
    """A divergence between replicas that was preserved, not merged away."""

    relation_oid: int
    kind: str  # "sample_type" | "histogram_bounds"
    column: Optional[str] = None
    sources: Tuple[ConflictSource, ...] = ()
    # For histogram conflicts: (replica, bounds, confidence) per source.
    histogram_variants: Tuple[Tuple[str, Tuple[float, ...], float], ...] = ()


@dataclass
class EffectiveStats:
    """The statistics a relation object ends up with after exchange."""

    relation_oid: int
    version: int
    sample_type: SampleType
    row_estimate: float
    deviation: Tuple[float, float]  # (low, high) around row_estimate
    confidence: float  # 0.0 .. 1.0
    columns: Tuple[ColumnStats, ...] = ()
    sources: Tuple[str, ...] = ()  # replicas that contributed
    inherited_from: Optional[int] = None  # parent OID when inherited


@dataclass
class PartitionStatus:
    parent_oid: int
    state: str  # "complete" | "partial" | "empty"
    covered_children: Tuple[int, ...] = ()
    missing_children: Tuple[int, ...] = ()


@dataclass
class UnexchangeableObject:
    key: RelationKey
    reason: str


@dataclass
class ExchangeResult:
    effective_stats: Dict[int, EffectiveStats] = field(default_factory=dict)
    conflicts: List[Conflict] = field(default_factory=list)
    partition_status: Dict[int, PartitionStatus] = field(default_factory=dict)
    invalidated_plans: List[str] = field(default_factory=list)
    unexchangeable: List[UnexchangeableObject] = field(default_factory=list)


def _confidence(sample_type, sample_size):
    # Full scans are the most trustworthy; approximate histograms the least.
    base = {
        SampleType.FULL: 1.0,
        SampleType.SAMPLE: 0.8,
        SampleType.APPROX_HISTOGRAM: 0.6,
    }[sample_type]
    if sample_type is SampleType.FULL:
        return base
    return base * min(1.0, sample_size / 10000.0)


class ExchangePlanner:
    """Plans the exchange of offline statistics snapshots between replicas."""

    def __init__(self, relations, plans=()):
        # type: (List[Relation], List[CachedPlan]) -> None
        self._relations = {rel.oid: rel for rel in relations}
        self._plans = list(plans)

    def plan_exchange(self, snapshots):
        # type: (List[StatsSnapshot]) -> ExchangeResult
        result = ExchangeResult()
        by_oid = {}  # type: Dict[int, List[StatsSnapshot]]
        for snap in snapshots:
            by_oid.setdefault(snap.relation_oid, []).append(snap)

        for oid in sorted(by_oid):
            self._accept_relation(oid, by_oid[oid], result)

        self._apply_inheritance(result)
        self._evaluate_partition_parents(result)
        self._invalidate_plans(result)
        return result

    # -- per-relation acceptance -------------------------------------------

    def _accept_relation(self, oid, snaps, result):
        rel = self._relations.get(oid)
        if rel is None:
            result.unexchangeable.append(
                UnexchangeableObject(
                    key=RelationKey(oid=oid, schema="<unknown>"),
                    reason="no catalog entry for OID; possible OID reuse",
                )
            )
            return
        if rel.is_temp:
            result.unexchangeable.append(
                UnexchangeableObject(
                    key=rel.key,
                    reason="temporary relation is session-local and "
                    "cannot be exchanged",
                )
            )
            return

        # Stale snapshots never override newer versions.
        newest = max(snap.version for snap in snaps)
        current = [snap for snap in snaps if snap.version == newest]

        sample_types = {snap.sample_type for snap in current}
        if len(sample_types) > 1 and not all(
            snap.annotated_compatible for snap in current
        ):
            # Mixed sampling methods without an explicit compatibility
            # annotation must not be silently merged.
            result.conflicts.append(
                Conflict(
                    relation_oid=oid,
                    kind="sample_type",
                    sources=tuple(
                        ConflictSource(
                            replica=snap.replica,
                            version=snap.version,
                            sample_type=snap.sample_type,
                            detail="sample type mixed without "
                            "compatibility annotation",
                        )
                        for snap in current
                    ),
                )
            )
            result.unexchangeable.append(
                UnexchangeableObject(
                    key=rel.key,
                    reason="conflicting sample types at version %d; "
                    "merge refused" % newest,
                )
            )
            return

        result.effective_stats[oid] = self._merge(oid, newest, current, result)

    def _merge(self, oid, version, snaps, result):
        # Weighted cardinality estimate; deviation keeps the spread of the
        # contributing replicas instead of collapsing to a single number.
        total_weight = sum(max(snap.sample_size, 1) for snap in snaps)
        estimate = sum(
            snap.row_estimate * max(snap.sample_size, 1) for snap in snaps
        ) / float(total_weight)
        low = min(snap.row_estimate for snap in snaps)
        high = max(snap.row_estimate for snap in snaps)
        confidence = max(
            _confidence(snap.sample_type, snap.sample_size) for snap in snaps
        )
        if len({snap.sample_type for snap in snaps}) > 1:
            # Annotated cross-method merge: still possible, but trust it less.
            confidence *= 0.8

        columns = self._merge_columns(oid, snaps, result)
        return EffectiveStats(
            relation_oid=oid,
            version=version,
            sample_type=snaps[0].sample_type,
            row_estimate=estimate,
            deviation=(low, high),
            confidence=confidence,
            columns=columns,
            sources=tuple(sorted(snap.replica for snap in snaps)),
        )

    def _merge_columns(self, oid, snaps, result):
        merged = {}  # type: Dict[str, ColumnStats]
        for snap in snaps:
            for col in snap.columns:
                existing = merged.get(col.column)
                if existing is None:
                    merged[col.column] = col
                    continue
                if (
                    existing.histogram_bounds
                    and col.histogram_bounds
                    and existing.histogram_bounds != col.histogram_bounds
                ):
                    # Keep both boundary sets with per-source confidence
                    # instead of averaging incompatible histograms.
                    result.conflicts.append(
                        Conflict(
                            relation_oid=oid,
                            kind="histogram_bounds",
                            column=col.column,
                            sources=tuple(
                                ConflictSource(
                                    replica=s.replica,
                                    version=s.version,
                                    sample_type=s.sample_type,
                                    detail="histogram bounds differ",
                                )
                                for s in snaps
                                if any(
                                    c.column == col.column for c in s.columns
                                )
                            ),
                            histogram_variants=tuple(
                                (
                                    s.replica,
                                    next(
                                        c.histogram_bounds
                                        for c in s.columns
                                        if c.column == col.column
                                    ),
                                    _confidence(s.sample_type, s.sample_size),
                                )
                                for s in snaps
                                if any(
                                    c.column == col.column for c in s.columns
                                )
                            ),
                        )
                    )
                    # Keep the variant from the most confident snapshot.
                    best = max(
                        (s for s in snaps if any(
                            c.column == col.column for c in s.columns)),
                        key=lambda s: _confidence(
                            s.sample_type, s.sample_size),
                    )
                    merged[col.column] = next(
                        c for c in best.columns if c.column == col.column
                    )
                    continue
                merged[col.column] = ColumnStats(
                    column=col.column,
                    mcv=existing.mcv or col.mcv,
                    histogram_bounds=(
                        existing.histogram_bounds or col.histogram_bounds
                    ),
                    null_frac=max(existing.null_frac, col.null_frac),
                    correlation=(
                        existing.correlation
                        if existing.correlation
                        else col.correlation
                    ),
                )
        return tuple(merged[name] for name in sorted(merged))

    # -- inheritance ---------------------------------------------------------

    def _apply_inheritance(self, result):
        for rel in sorted(
            self._relations.values(), key=lambda r: r.oid
        ):
            if rel.kind is not RelationKind.INHERIT_CHILD:
                continue
            if rel.oid in result.effective_stats:
                continue
            parent = self._relations.get(rel.parent_oid)
            if parent is None:
                continue
            parent_stats = result.effective_stats.get(parent.oid)
            if parent_stats is None:
                continue
            # Inherited statistics describe the parent, not the child: they
            # are a fallback with reduced confidence, never treated as the
            # child's own measurement.
            result.effective_stats[rel.oid] = EffectiveStats(
                relation_oid=rel.oid,
                version=parent_stats.version,
                sample_type=parent_stats.sample_type,
                row_estimate=parent_stats.row_estimate,
                deviation=parent_stats.deviation,
                confidence=parent_stats.confidence * 0.5,
                columns=parent_stats.columns,
                sources=parent_stats.sources,
                inherited_from=parent.oid,
            )

    # -- partition parents ---------------------------------------------------

    def _evaluate_partition_parents(self, result):
        for rel in sorted(
            self._relations.values(), key=lambda r: r.oid
        ):
            if rel.kind is not RelationKind.PARTITION_PARENT:
                continue
            covered = tuple(
                child
                for child in rel.children
                if child in result.effective_stats
                and result.effective_stats[child].inherited_from is None
            )
            missing = tuple(
                child for child in rel.children if child not in covered
            )
            if not rel.children:
                state = "empty"
            elif missing:
                # A parent must never assume unmeasured partitions are
                # complete; lagging children make the parent partial.
                state = "partial"
            else:
                state = "complete"
            result.partition_status[rel.oid] = PartitionStatus(
                parent_oid=rel.oid,
                state=state,
                covered_children=covered,
                missing_children=missing,
            )

    # -- plan cache invalidation ---------------------------------------------

    def _invalidate_plans(self, result):
        unexchangeable_oids = {
            obj.key.oid for obj in result.unexchangeable
        }
        conflicted_oids = {
            conflict.relation_oid for conflict in result.conflicts
        }
        for plan in self._plans:
            if self._plan_is_stale(
                plan, result, unexchangeable_oids, conflicted_oids
            ):
                result.invalidated_plans.append(plan.plan_id)
        result.invalidated_plans.sort()

    @staticmethod
    def _plan_is_stale(plan, result, unexchangeable_oids, conflicted_oids):
        for oid in plan.depends_on:
            if oid in unexchangeable_oids or oid in conflicted_oids:
                return True
            effective = result.effective_stats.get(oid)
            if effective is None:
                continue
            used = plan.stats_versions.get(oid)
            # Invalidate only when the plan was built against an older
            # statistics version than the one now accepted.
            if used is not None and effective.version > used:
                return True
        return False
