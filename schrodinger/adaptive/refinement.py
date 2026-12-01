"""
Refinement Marking Strategies, 2:1 Balanced Mesh Refinement, Controlled Anti-Oscillation
Mesh Coarsening, and Conforming 2D Triangular Uniform Refinement.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.fem.assembly import FEMPotentialLike
from schrodinger.fem.mesh2d import FEMMesh2D
from .grid import AdaptiveGrid
from .indicators import LocalErrorEstimator, LocalErrorReport


class RefinementStrategy(Enum):
    THRESHOLD = "threshold"
    MAX_ERROR = "max_error"
    DORFLER_BULK = "dorfler_bulk"
    REGION_BASED = "region_based"
    POTENTIAL_AWARE = "potential_aware"


@dataclass
class MarkingConfig:
    """Configurable marking parameters preventing uncontrolled refinement."""
    strategy: RefinementStrategy = RefinementStrategy.DORFLER_BULK
    threshold: float = 1e-3             # Used by THRESHOLD
    max_error_fraction: float = 0.5     # Refine cells with eta_i >= frac * max(eta) (MAX_ERROR)
    dorfler_theta: float = 0.6          # Bulk fraction theta in (0, 1] (DORFLER_BULK)
    max_refine_fraction: float = 0.4    # Safety cap: never mark more than this fraction per pass (except REGION_BASED)
    max_refinement_level: int = 6
    min_cell_size: float = 1e-4
    max_cells: int = 800
    focus_regions: Tuple[Tuple[float, float], ...] = ()
    potential_weight: float = 0.35      # Blending weight for POTENTIAL_AWARE strategy

    def __post_init__(self) -> None:
        if not (0.0 < self.dorfler_theta <= 1.0):
            raise InvalidPhysicalParameterError("dorfler_theta must lie in (0, 1].")
        if not (0.0 < self.max_refine_fraction <= 1.0):
            raise InvalidPhysicalParameterError("max_refine_fraction must lie in (0, 1].")
        if self.max_refinement_level < 1:
            raise InvalidPhysicalParameterError("max_refinement_level must be >= 1.")
        if self.min_cell_size <= 0.0:
            raise InvalidPhysicalParameterError("min_cell_size must be > 0.")
        if self.max_cells < 4:
            raise InvalidPhysicalParameterError("max_cells must be >= 4.")


@dataclass
class CoarseningConfig:
    """Controlled coarsening parameters with anti-oscillation hysteresis."""
    enabled: bool = False
    coarsen_threshold_ratio: float = 0.05  # Coarsen sibling pairs when both eta_i <= ratio * max(eta)
    min_cell_age: int = 2                  # Cooldown: cell must survive >= min_cell_age iterations before coarsening
    max_coarsen_fraction: float = 0.25
    min_cells: int = 6


@dataclass
class RefinementDecision:
    """Result of marking pass listing cells selected for refinement and coarsening."""
    cells_to_refine: np.ndarray
    cells_to_coarsen: np.ndarray
    strategy_used: RefinementStrategy
    blocked_by_max_level: int
    blocked_by_min_size: int
    blocked_by_max_cells: bool


class RefinementMarker:
    """Marks cells for refinement using Threshold, Max-Error, Dorfler bulk, Region, or Potential-Aware rules."""

    @staticmethod
    def mark(
        grid: AdaptiveGrid,
        error_report: LocalErrorReport,
        config: MarkingConfig,
        potential: Optional[FEMPotentialLike] = None
    ) -> RefinementDecision:
        n_cells = grid.num_cells
        eta = error_report.raw_indicators.astype(np.float64)
        if eta.shape != (n_cells,):
            raise InvalidGridError(f"Indicator length {eta.shape} != grid.num_cells ({n_cells}).")

        if n_cells >= config.max_cells:
            return RefinementDecision(
                cells_to_refine=np.array([], dtype=np.int64),
                cells_to_coarsen=np.array([], dtype=np.int64),
                strategy_used=config.strategy,
                blocked_by_max_level=0,
                blocked_by_min_size=0,
                blocked_by_max_cells=True
            )

        # Potential-aware blending if requested
        score = eta.copy()
        if config.strategy == RefinementStrategy.POTENTIAL_AWARE:
            if potential is None:
                raise InvalidPhysicalParameterError("POTENTIAL_AWARE strategy requires `potential` to be provided.")
            pot_rep = LocalErrorEstimator.potential_variation(grid, potential)
            eta_norm = error_report.normalized_indicators
            score = (1.0 - config.potential_weight) * eta_norm + config.potential_weight * pot_rep.normalized_indicators

        # Filter eligible cells respecting max_refinement_level and min_cell_size
        h = grid.cell_lengths.astype(np.float64)
        levels = grid.cell_levels
        eligible = (levels < config.max_refinement_level) & (0.5 * h >= config.min_cell_size)
        blocked_lvl = int(np.sum(levels >= config.max_refinement_level))
        blocked_size = int(np.sum(0.5 * h < config.min_cell_size))

        candidates: List[int] = []
        order_desc = np.argsort(score)[::-1]

        if config.strategy == RefinementStrategy.THRESHOLD:
            candidates = [int(i) for i in order_desc if eligible[i] and eta[i] > config.threshold]
        elif config.strategy == RefinementStrategy.MAX_ERROR:
            mx = float(np.max(eta)) if n_cells > 0 else 0.0
            if mx > 0.0:
                cutoff = config.max_error_fraction * mx
                candidates = [int(i) for i in order_desc if eligible[i] and eta[i] >= cutoff]
        elif config.strategy in (RefinementStrategy.DORFLER_BULK, RefinementStrategy.POTENTIAL_AWARE):
            # Dorfler bulk criterion: smallest set M with sum_{e in M} score_e^2 >= theta * sum_all score_e^2
            sq = score ** 2
            total_sq = float(np.sum(sq))
            if total_sq > 0.0:
                target = config.dorfler_theta * total_sq
                running = 0.0
                for idx in order_desc:
                    if not eligible[idx]:
                        continue
                    candidates.append(int(idx))
                    running += float(sq[idx])
                    if running >= target:
                        break
        elif config.strategy == RefinementStrategy.REGION_BASED:
            centers = grid.cell_centers.astype(np.float64)
            x_l = grid.x[:-1].astype(np.float64)
            x_r = grid.x[1:].astype(np.float64)
            for i in range(n_cells):
                if not eligible[i]:
                    continue
                for (r_a, r_b) in config.focus_regions:
                    if (x_r[i] > r_a and x_l[i] < r_b) or (r_a <= centers[i] <= r_b):
                        candidates.append(i)
                        break

        # Enforce both max_refine_fraction (never blindly refine everything) and max_cells budget
        room = max(0, config.max_cells - n_cells)
        if config.strategy != RefinementStrategy.REGION_BASED:
            frac_cap = max(1, int(math.ceil(config.max_refine_fraction * n_cells)))
            budget = min(room, frac_cap)
        else:
            budget = room

        selected = np.array(sorted(candidates[:budget]), dtype=np.int64)
        return RefinementDecision(
            cells_to_refine=selected,
            cells_to_coarsen=np.array([], dtype=np.int64),
            strategy_used=config.strategy,
            blocked_by_max_level=blocked_lvl,
            blocked_by_min_size=blocked_size,
            blocked_by_max_cells=(room == 0)
        )


class MeshRefinementManager:
    """
    Executes 1D cell bisection with optional 2:1 level-balance enforcement so adjacent
    elements never differ by more than one refinement level (|level(i) - level(i+1)| <= 1).
    """

    @staticmethod
    def enforce_2_to_1_balance(
        grid: AdaptiveGrid,
        marked_cells: Sequence[int],
        max_cells: int
    ) -> Set[int]:
        """Expands `marked_cells` minimally to preserve 2:1 refinement-level balance."""
        n = grid.num_cells
        levels = grid.cell_levels.copy()
        marked: Set[int] = set(int(i) for i in marked_cells if 0 <= int(i) < n)

        changed = True
        while changed:
            changed = False
            for i in list(marked):
                new_lvl = int(levels[i]) + 1
                for nb in (i - 1, i + 1):
                    if 0 <= nb < n and nb not in marked:
                        if new_lvl - int(levels[nb]) > 1 and (n + len(marked) < max_cells):
                            marked.add(nb)
                            changed = True
        return marked

    @classmethod
    def refine(
        cls,
        grid: AdaptiveGrid,
        marked_cells: Sequence[int],
        enforce_balance: bool = True,
        max_cells: int = 2000
    ) -> AdaptiveGrid:
        """Bisects all marked cells, incrementing their refinement levels and resetting their age."""
        if len(marked_cells) == 0:
            return grid
        marked_set = (
            cls.enforce_2_to_1_balance(grid, marked_cells, max_cells=max_cells)
            if enforce_balance
            else set(int(i) for i in marked_cells if 0 <= int(i) < grid.num_cells)
        )
        if not marked_set:
            return grid

        x = grid.x.astype(np.float64)
        levels = grid.cell_levels
        ages = grid.cell_ages

        new_nodes = [float(x[0])]
        new_levels: List[int] = []
        new_ages: List[int] = []

        for i in range(grid.num_cells):
            a, b = float(x[i]), float(x[i + 1])
            if i in marked_set:
                new_nodes.append(0.5 * (a + b))
                new_nodes.append(b)
                lvl = int(levels[i]) + 1
                new_levels.extend([lvl, lvl])
                new_ages.extend([0, 0])
            else:
                new_nodes.append(b)
                new_levels.append(int(levels[i]))
                new_ages.append(int(ages[i]) + 1)

        return AdaptiveGrid(
            nodes=new_nodes,
            cell_levels=new_levels,
            cell_ages=new_ages,
            boundary_condition=grid.boundary_condition,
            precision=grid.precision,
            protected_nodes=grid.protected_coordinates,
            generation=grid.generation + 1
        )


class MeshCoarseningManager:
    """
    Controlled coarsening of adjacent low-error cells with strict safeguards:
      - Never removes boundary nodes or protected potential-feature coordinates.
      - Only merges adjacent cells at the same refinement level (> 0) that have
        survived at least `min_cell_age` iterations (prevents refine/coarsen oscillation).
      - Preserves 2:1 balance with neighbors after merging.
    """

    @staticmethod
    def coarsen(
        grid: AdaptiveGrid,
        error_report: LocalErrorReport,
        config: CoarseningConfig,
        exclude_cells: Optional[Sequence[int]] = None
    ) -> Tuple[AdaptiveGrid, int]:
        if not config.enabled or grid.num_cells <= config.min_cells:
            return grid, 0

        eta = error_report.raw_indicators
        mx = float(np.max(eta)) if eta.size > 0 else 0.0
        if mx <= 0.0:
            return grid, 0

        cutoff = config.coarsen_threshold_ratio * mx
        excluded = set(int(c) for c in (exclude_cells or ()))
        levels = grid.cell_levels
        ages = grid.cell_ages
        x = grid.x.astype(np.float64)
        n_cells = grid.num_cells
        max_merges = max(1, int(math.floor(config.max_coarsen_fraction * n_cells)))

        new_nodes = [float(x[0])]
        new_levels: List[int] = []
        new_ages: List[int] = []
        merges_done = 0
        i = 0

        while i < n_cells:
            can_merge = (
                i + 1 < n_cells
                and merges_done < max_merges
                and (n_cells - merges_done) > config.min_cells
                and i not in excluded
                and (i + 1) not in excluded
                and int(levels[i]) > 0
                and int(levels[i]) == int(levels[i + 1])
                and int(ages[i]) >= config.min_cell_age
                and int(ages[i + 1]) >= config.min_cell_age
                and eta[i] <= cutoff
                and eta[i + 1] <= cutoff
                and not grid.is_node_protected(i + 1)
            )
            # Check 2:1 balance with left/right neighbors after decreasing level by 1
            if can_merge:
                merged_lvl = int(levels[i]) - 1
                if i > 0 and (int(levels[i - 1]) - merged_lvl) > 1:
                    can_merge = False
                if (i + 2) < n_cells and (int(levels[i + 2]) - merged_lvl) > 1:
                    can_merge = False

            if can_merge:
                new_nodes.append(float(x[i + 2]))
                new_levels.append(int(levels[i]) - 1)
                new_ages.append(0)
                merges_done += 1
                i += 2
            else:
                new_nodes.append(float(x[i + 1]))
                new_levels.append(int(levels[i]))
                new_ages.append(int(ages[i]))
                i += 1

        if merges_done == 0:
            return grid, 0

        return (
            AdaptiveGrid(
                nodes=new_nodes,
                cell_levels=new_levels,
                cell_ages=new_ages,
                boundary_condition=grid.boundary_condition,
                precision=grid.precision,
                protected_nodes=grid.protected_coordinates,
                generation=grid.generation + 1
            ),
            merges_done
        )


def refine_fem_mesh_2d_uniform(mesh: FEMMesh2D) -> FEMMesh2D:
    """
    Conforming 1-to-4 red refinement for 2D P1 triangular meshes (`FEMMesh2D`).
    Splits every triangle into 4 congruent counter-clockwise sub-triangles by inserting
    edge midpoints, preserving mesh conformity with zero hanging nodes.

    Note: Local (selective) 2D refinement with hanging-node closure (red-green or
    newest-vertex bisection) is not implemented in v1.3.0 and is documented honestly.
    """
    nodes_list = [mesh.nodes[i].copy() for i in range(mesh.num_nodes)]
    edge_midpoint: Dict[Tuple[int, int], int] = {}

    def _get_midpoint(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key not in edge_midpoint:
            mid = 0.5 * (mesh.nodes[u] + mesh.nodes[v])
            edge_midpoint[key] = len(nodes_list)
            nodes_list.append(mid)
        return edge_midpoint[key]

    new_tris = []
    for tri in mesh.triangles:
        v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
        m01 = _get_midpoint(v0, v1)
        m12 = _get_midpoint(v1, v2)
        m20 = _get_midpoint(v2, v0)
        new_tris.append([v0, m01, m20])
        new_tris.append([m01, v1, m12])
        new_tris.append([m20, m12, v2])
        new_tris.append([m01, m12, m20])

    return FEMMesh2D(
        nodes=np.asarray(nodes_list, dtype=np.float64),
        triangles=np.asarray(new_tris, dtype=np.int64)
    )
