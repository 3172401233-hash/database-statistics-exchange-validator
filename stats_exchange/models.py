"""Data model for the offline statistics exchange planner.

All statistics and cached plans handled here are offline snapshots; nothing
in this module talks to a live database.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple


class SampleType(Enum):
    """How a statistics snapshot was collected on a replica."""

    FULL = "full"
    SAMPLE = "sample"
    APPROX_HISTOGRAM = "approx_histogram"


class RelationKind(Enum):
    REGULAR = "regular"
    PARTITION_PARENT = "partition_parent"
    PARTITION_CHILD = "partition_child"
    INHERIT_PARENT = "inherit_parent"
    INHERIT_CHILD = "inherit_child"
    TEMP = "temp"


@dataclass(frozen=True)
class RelationKey:
    """Identity of a relation object.

    Relations are distinguished by OID (and schema), never by name: replicas
    may hold same-named objects with different OIDs (partitioned tables,
    inheritance children, temp relations, OID reuse after DROP/CREATE).
    """

    oid: int
    schema: str


@dataclass
class Relation:
    oid: int
    schema: str
    name: str
    kind: RelationKind = RelationKind.REGULAR
    parent_oid: Optional[int] = None
    children: Tuple[int, ...] = ()

    @property
    def key(self):
        return RelationKey(oid=self.oid, schema=self.schema)

    @property
    def is_temp(self):
        return self.kind is RelationKind.TEMP


@dataclass(frozen=True)
class ColumnStats:
    column: str
    mcv: Tuple[Tuple[str, float], ...] = ()
    histogram_bounds: Tuple[float, ...] = ()
    null_frac: float = 0.0
    correlation: float = 0.0


@dataclass(frozen=True)
class StatsSnapshot:
    """One replica's statistics snapshot for one relation OID."""

    relation_oid: int
    version: int
    replica: str
    sample_type: SampleType
    sample_size: int
    row_estimate: float
    columns: Tuple[ColumnStats, ...] = ()
    # True when the producer explicitly marked this snapshot as mergeable
    # with other sampling types. Without it, mixed sample types must not be
    # silently merged.
    annotated_compatible: bool = False


@dataclass(frozen=True)
class CachedPlan:
    """A cached plan and the statistics versions it was built against."""

    plan_id: str
    statement: str
    depends_on: Tuple[int, ...] = ()
    stats_versions: Dict[int, int] = field(default_factory=dict)
