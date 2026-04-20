"""Parametric impeller builder.

Builds a radial-bladed (paddle-wheel style) centrifugal impeller from a
small set of geometric parameters. The geometry comprises:

* a cylindrical hub disk
* an optional raised central boss on top of the hub
* a through-bore down the axis
* N straight radial blades standing on top of the hub
* a circular pattern that replicates the single modelled blade

All dimensions are in inches (matching the rest of the builders package).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

from .extrude import ExtrudeBuilder, ExtrudeType
from .pattern import CircularPatternBuilder
from .sketch import SketchBuilder, SketchPlane


@dataclass
class ImpellerParameters:
    """Geometric parameters defining an impeller (inches, degrees)."""

    hub_radius: float = 2.0
    hub_height: float = 0.25
    boss_radius: float = 0.4
    boss_height: float = 0.75
    bore_radius: float = 0.125
    blade_count: int = 6
    blade_inner_radius: float = 0.4
    blade_outer_radius: float = 2.0
    blade_thickness: float = 0.08
    blade_height: float = 0.5
    name_prefix: str = "Impeller"

    def validate(self) -> None:
        """Check that the parameters describe a buildable impeller."""
        positives = {
            "hub_radius": self.hub_radius,
            "hub_height": self.hub_height,
            "boss_radius": self.boss_radius,
            "bore_radius": self.bore_radius,
            "blade_thickness": self.blade_thickness,
            "blade_height": self.blade_height,
        }
        for field_name, value in positives.items():
            if value <= 0:
                raise ValueError(f"{field_name} must be positive, got {value}")
        if self.boss_height < 0:
            raise ValueError(f"boss_height must be non-negative, got {self.boss_height}")
        if self.blade_count < 1:
            raise ValueError(f"blade_count must be >= 1, got {self.blade_count}")
        if self.bore_radius >= self.boss_radius:
            raise ValueError(
                f"bore_radius ({self.bore_radius}) must be less than "
                f"boss_radius ({self.boss_radius})"
            )
        if self.blade_inner_radius < self.boss_radius:
            raise ValueError(
                f"blade_inner_radius ({self.blade_inner_radius}) must be >= "
                f"boss_radius ({self.boss_radius})"
            )
        if self.blade_outer_radius > self.hub_radius:
            raise ValueError(
                f"blade_outer_radius ({self.blade_outer_radius}) must be <= "
                f"hub_radius ({self.hub_radius})"
            )
        if self.blade_inner_radius >= self.blade_outer_radius:
            raise ValueError(
                f"blade_inner_radius ({self.blade_inner_radius}) must be less "
                f"than blade_outer_radius ({self.blade_outer_radius})"
            )
        if self.blade_thickness > 2.0 * self.blade_inner_radius:
            raise ValueError(
                f"blade_thickness ({self.blade_thickness}) exceeds the space "
                f"available at blade_inner_radius ({self.blade_inner_radius})"
            )


class ImpellerBuilder:
    """Produces the ordered sequence of features that define an impeller.

    Each build-*  method returns a single feature dict compatible with
    ``PartStudioManager.add_feature``. The orchestration function
    :func:`create_impeller` submits them in order while threading the
    returned deterministic feature IDs through the downstream extrudes.
    """

    def __init__(self, params: ImpellerParameters, plane_id: str):
        params.validate()
        self.params = params
        self.plane_id = plane_id

    def _name(self, suffix: str) -> str:
        return f"{self.params.name_prefix}{suffix}"

    def hub_sketch(self) -> Dict[str, Any]:
        sketch = SketchBuilder(
            name=self._name("HubSketch"),
            plane=SketchPlane.TOP,
            plane_id=self.plane_id,
        )
        sketch.add_circle((0.0, 0.0), self.params.hub_radius)
        return sketch.build()

    def hub_extrude(self, sketch_feature_id: str) -> Dict[str, Any]:
        return ExtrudeBuilder(
            name=self._name("Hub"),
            sketch_feature_id=sketch_feature_id,
            depth=self.params.hub_height,
            operation_type=ExtrudeType.NEW,
        ).build()

    def boss_sketch(self) -> Dict[str, Any]:
        sketch = SketchBuilder(
            name=self._name("BossSketch"),
            plane=SketchPlane.TOP,
            plane_id=self.plane_id,
        )
        sketch.add_circle((0.0, 0.0), self.params.boss_radius)
        return sketch.build()

    def boss_extrude(self, sketch_feature_id: str) -> Dict[str, Any]:
        return ExtrudeBuilder(
            name=self._name("Boss"),
            sketch_feature_id=sketch_feature_id,
            depth=self.params.hub_height + self.params.boss_height,
            operation_type=ExtrudeType.ADD,
        ).build()

    def bore_sketch(self) -> Dict[str, Any]:
        sketch = SketchBuilder(
            name=self._name("BoreSketch"),
            plane=SketchPlane.TOP,
            plane_id=self.plane_id,
        )
        sketch.add_circle((0.0, 0.0), self.params.bore_radius)
        return sketch.build()

    def bore_extrude(self, sketch_feature_id: str) -> Dict[str, Any]:
        # Extrude through the full stack (hub + boss) plus a safety margin so
        # the bore is guaranteed to pierce every body.
        depth = self.params.hub_height + self.params.boss_height + self.params.blade_height + 1.0
        return ExtrudeBuilder(
            name=self._name("Bore"),
            sketch_feature_id=sketch_feature_id,
            depth=depth,
            operation_type=ExtrudeType.REMOVE,
        ).build()

    def blade_sketch(self) -> Dict[str, Any]:
        p = self.params
        sketch = SketchBuilder(
            name=self._name("BladeSketch"),
            plane=SketchPlane.TOP,
            plane_id=self.plane_id,
        )
        half_thickness = p.blade_thickness / 2.0
        sketch.add_rectangle(
            corner1=(p.blade_inner_radius, -half_thickness),
            corner2=(p.blade_outer_radius, half_thickness),
        )
        return sketch.build()

    def blade_extrude(self, sketch_feature_id: str) -> Dict[str, Any]:
        p = self.params
        return ExtrudeBuilder(
            name=self._name("Blade"),
            sketch_feature_id=sketch_feature_id,
            depth=p.hub_height + p.boss_height + p.blade_height,
            operation_type=ExtrudeType.ADD,
        ).build()

    def blade_pattern(self, blade_feature_id: str) -> Dict[str, Any]:
        pattern = CircularPatternBuilder(
            name=self._name("BladePattern"),
            count=self.params.blade_count,
        )
        pattern.set_axis("Z")
        pattern.add_feature(blade_feature_id)
        return pattern.build()


class _PartStudioLike(Protocol):
    async def get_plane_id(
        self, document_id: str, workspace_id: str, element_id: str, plane_name: str
    ) -> str: ...

    async def add_feature(
        self, document_id: str, workspace_id: str, element_id: str, feature_data: Dict[str, Any]
    ) -> Dict[str, Any]: ...


def _feature_id(response: Dict[str, Any]) -> str:
    """Pull the deterministic feature ID from an add_feature response."""
    feature = response.get("feature") or {}
    fid = feature.get("featureId") or response.get("featureId")
    if not fid:
        raise RuntimeError(f"add_feature response missing featureId: {response!r}")
    return fid


async def create_impeller(
    partstudio_manager: _PartStudioLike,
    document_id: str,
    workspace_id: str,
    element_id: str,
    params: Optional[ImpellerParameters] = None,
) -> Dict[str, Any]:
    """Build a full impeller in the target Part Studio.

    Parameters
    ----------
    partstudio_manager:
        An :class:`onshape_mcp.api.partstudio.PartStudioManager` (or test
        double) that supports ``get_plane_id`` and ``add_feature``.
    document_id, workspace_id, element_id:
        Target Onshape Part Studio coordinates.
    params:
        Impeller parameters. Defaults to a sensible example impeller if
        omitted.

    Returns
    -------
    dict
        Mapping of stage name (``"hub_sketch"``, ``"hub"``, ``"boss_sketch"``,
        ``"boss"``, ``"bore_sketch"``, ``"bore"``, ``"blade_sketch"``,
        ``"blade"``, ``"blade_pattern"``) to the deterministic feature ID
        Onshape assigned when each feature was created. Boss entries are
        ``None`` if ``boss_height`` is zero.
    """
    if params is None:
        params = ImpellerParameters()
    params.validate()

    plane_id = await partstudio_manager.get_plane_id(document_id, workspace_id, element_id, "Top")
    builder = ImpellerBuilder(params, plane_id=plane_id)

    async def submit(feature: Dict[str, Any]) -> str:
        response = await partstudio_manager.add_feature(
            document_id, workspace_id, element_id, feature
        )
        return _feature_id(response)

    created: Dict[str, Optional[str]] = {}

    created["hub_sketch"] = await submit(builder.hub_sketch())
    created["hub"] = await submit(builder.hub_extrude(created["hub_sketch"]))

    if params.boss_height > 0:
        created["boss_sketch"] = await submit(builder.boss_sketch())
        created["boss"] = await submit(builder.boss_extrude(created["boss_sketch"]))
    else:
        created["boss_sketch"] = None
        created["boss"] = None

    created["bore_sketch"] = await submit(builder.bore_sketch())
    created["bore"] = await submit(builder.bore_extrude(created["bore_sketch"]))

    created["blade_sketch"] = await submit(builder.blade_sketch())
    created["blade"] = await submit(builder.blade_extrude(created["blade_sketch"]))
    created["blade_pattern"] = await submit(builder.blade_pattern(created["blade"]))

    return dict(created)


__all__: List[str] = [
    "ImpellerParameters",
    "ImpellerBuilder",
    "create_impeller",
]
