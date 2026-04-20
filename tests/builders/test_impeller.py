"""Unit tests for the parametric impeller builder."""

from unittest.mock import AsyncMock

import pytest

from onshape_mcp.builders.impeller import (
    ImpellerBuilder,
    ImpellerParameters,
    create_impeller,
)


def _params_by_id(feature_dict):
    return {p["parameterId"]: p for p in feature_dict["feature"]["parameters"]}


class TestImpellerParameters:
    def test_defaults_validate(self):
        ImpellerParameters().validate()

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"hub_radius": 0}, "hub_radius"),
            ({"hub_radius": -1}, "hub_radius"),
            ({"hub_height": 0}, "hub_height"),
            ({"boss_radius": 0}, "boss_radius"),
            ({"bore_radius": 0}, "bore_radius"),
            ({"blade_thickness": 0}, "blade_thickness"),
            ({"blade_height": 0}, "blade_height"),
            ({"boss_height": -0.1}, "boss_height"),
            ({"blade_count": 0}, "blade_count"),
        ],
    )
    def test_rejects_invalid_scalars(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ImpellerParameters(**kwargs).validate()

    def test_bore_must_fit_inside_boss(self):
        with pytest.raises(ValueError, match="bore_radius"):
            ImpellerParameters(bore_radius=0.5, boss_radius=0.4).validate()

    def test_blade_must_start_outside_boss(self):
        with pytest.raises(ValueError, match="blade_inner_radius"):
            ImpellerParameters(boss_radius=0.5, blade_inner_radius=0.4).validate()

    def test_blade_must_end_inside_hub(self):
        with pytest.raises(ValueError, match="blade_outer_radius"):
            ImpellerParameters(hub_radius=1.0, blade_outer_radius=1.5).validate()

    def test_blade_inner_must_be_less_than_outer(self):
        with pytest.raises(ValueError, match="blade_inner_radius"):
            ImpellerParameters(blade_inner_radius=1.0, blade_outer_radius=1.0).validate()

    def test_rejects_blade_too_thick_for_inner_radius(self):
        with pytest.raises(ValueError, match="blade_thickness"):
            ImpellerParameters(blade_inner_radius=0.5, blade_thickness=1.5).validate()

    def test_zero_boss_height_allowed(self):
        ImpellerParameters(boss_height=0).validate()


class TestImpellerBuilder:
    @pytest.fixture
    def plane_id(self):
        return "TOP_PLANE_ID"

    @pytest.fixture
    def params(self):
        return ImpellerParameters(
            hub_radius=3.0,
            hub_height=0.2,
            boss_radius=0.6,
            boss_height=0.4,
            bore_radius=0.25,
            blade_count=5,
            blade_inner_radius=0.7,
            blade_outer_radius=2.8,
            blade_thickness=0.1,
            blade_height=0.5,
            name_prefix="MyImp",
        )

    @pytest.fixture
    def builder(self, params, plane_id):
        return ImpellerBuilder(params, plane_id=plane_id)

    def test_init_validates_params(self, plane_id):
        with pytest.raises(ValueError):
            ImpellerBuilder(ImpellerParameters(hub_radius=-1), plane_id=plane_id)

    def test_hub_sketch_is_top_plane_circle(self, builder, params, plane_id):
        feature = builder.hub_sketch()["feature"]
        assert feature["featureType"] == "newSketch"
        assert feature["name"] == "MyImpHubSketch"
        # Circle geometry lives on the sketch entities
        circles = [e for e in feature["entities"] if "geometry" in e]
        assert circles, "expected at least one curve entity for the hub circle"
        radius_m = circles[0]["geometry"]["radius"]
        assert radius_m == pytest.approx(params.hub_radius * 0.0254)

    def test_hub_extrude_uses_hub_height(self, builder, params):
        feature = builder.hub_extrude("HUB_SK_FID")
        assert feature["feature"]["featureType"] == "extrude"
        assert feature["feature"]["name"] == "MyImpHub"
        pmap = _params_by_id(feature)
        assert pmap["operationType"]["value"] == "NEW"
        assert pmap["depth"]["value"] == pytest.approx(params.hub_height)
        assert pmap["entities"]["queries"][0]["featureId"] == "HUB_SK_FID"

    def test_boss_stack_stops_above_hub(self, builder, params):
        boss = builder.boss_extrude("BOSS_SK_FID")
        pmap = _params_by_id(boss)
        assert pmap["operationType"]["value"] == "ADD"
        # Extruded from the Top plane (z=0), so depth must cover hub+boss.
        assert pmap["depth"]["value"] == pytest.approx(params.hub_height + params.boss_height)

    def test_bore_cut_exceeds_stack(self, builder, params):
        bore = builder.bore_extrude("BORE_SK_FID")
        pmap = _params_by_id(bore)
        assert pmap["operationType"]["value"] == "REMOVE"
        total_stack = params.hub_height + params.boss_height + params.blade_height
        assert pmap["depth"]["value"] > total_stack

    def test_blade_sketch_is_centered_rectangle(self, builder, params):
        feature = builder.blade_sketch()["feature"]
        assert feature["name"] == "MyImpBladeSketch"
        # The sketch must produce four line segments for the rectangle.
        lines = [e for e in feature["entities"] if e.get("btType") == "BTMSketchCurveSegment-155"]
        assert len(lines) == 4
        # X extents in meters must match the inner/outer radii; Y extents match
        # +/- half thickness.
        xs, ys = [], []
        for line in lines:
            g = line["geometry"]
            if "startPoint" in g:
                xs.extend([g["startPoint"][0], g["endPoint"][0]])
                ys.extend([g["startPoint"][1], g["endPoint"][1]])
        if xs:
            assert min(xs) == pytest.approx(params.blade_inner_radius * 0.0254)
            assert max(xs) == pytest.approx(params.blade_outer_radius * 0.0254)
            assert min(ys) == pytest.approx(-params.blade_thickness / 2 * 0.0254)
            assert max(ys) == pytest.approx(params.blade_thickness / 2 * 0.0254)

    def test_blade_extrude_rides_above_boss(self, builder, params):
        blade = builder.blade_extrude("BLADE_SK_FID")
        pmap = _params_by_id(blade)
        assert pmap["operationType"]["value"] == "ADD"
        expected = params.hub_height + params.boss_height + params.blade_height
        assert pmap["depth"]["value"] == pytest.approx(expected)

    def test_blade_pattern_configures_count_and_axis(self, builder, params):
        pat = builder.blade_pattern("BLADE_FID")
        assert pat["feature"]["featureType"] == "circularPattern"
        assert pat["feature"]["name"] == "MyImpBladePattern"
        pmap = _params_by_id(pat)
        assert pmap["instanceCount"]["value"] == params.blade_count
        # Axis query should name the Top plane for a Z-axis rotation.
        axis_query = pmap["axisQuery"]["queries"][0]["queryString"]
        assert "Top" in axis_query
        # The pattern must reference the single blade feature.
        ent_query = pmap["entities"]["queries"][0]["queryString"]
        assert "BLADE_FID" in ent_query

    def test_boss_sketch_uses_boss_radius(self, builder, params):
        feature = builder.boss_sketch()["feature"]
        circles = [e for e in feature["entities"] if "geometry" in e]
        assert circles[0]["geometry"]["radius"] == pytest.approx(params.boss_radius * 0.0254)

    def test_bore_sketch_uses_bore_radius(self, builder, params):
        feature = builder.bore_sketch()["feature"]
        circles = [e for e in feature["entities"] if "geometry" in e]
        assert circles[0]["geometry"]["radius"] == pytest.approx(params.bore_radius * 0.0254)


class _FakePartStudioManager:
    """Records calls and hands back synthetic feature IDs in sequence."""

    def __init__(self):
        self.calls = []
        self._counter = 0

    async def get_plane_id(self, doc, ws, elem, plane):
        self.calls.append(("get_plane_id", doc, ws, elem, plane))
        return "PLANE_ID_123"

    async def add_feature(self, doc, ws, elem, feature_data):
        self._counter += 1
        fid = f"FID_{self._counter:02d}"
        self.calls.append(("add_feature", feature_data["feature"]["name"], fid))
        return {"feature": {"featureId": fid}}


class TestCreateImpeller:
    @pytest.mark.asyncio
    async def test_orchestrates_full_stack(self):
        mgr = _FakePartStudioManager()
        result = await create_impeller(mgr, "doc", "ws", "elem", ImpellerParameters(blade_count=3))

        # Every stage should have a feature ID.
        assert set(result) == {
            "hub_sketch",
            "hub",
            "boss_sketch",
            "boss",
            "bore_sketch",
            "bore",
            "blade_sketch",
            "blade",
            "blade_pattern",
        }
        for stage, fid in result.items():
            assert fid is not None, f"{stage} should have been created"

        # Order: hub first, pattern last, boss before bore, blade before pattern.
        add_calls = [c for c in mgr.calls if c[0] == "add_feature"]
        names = [c[1] for c in add_calls]
        assert names[0].endswith("HubSketch")
        assert names[-1].endswith("BladePattern")
        assert names.index("ImpellerBladeSketch") < names.index("ImpellerBlade")
        assert names.index("ImpellerBlade") < names.index("ImpellerBladePattern")
        assert names.index("ImpellerBossSketch") < names.index("ImpellerBoss")
        assert names.index("ImpellerBoss") < names.index("ImpellerBoreSketch")

    @pytest.mark.asyncio
    async def test_skips_boss_when_height_zero(self):
        mgr = _FakePartStudioManager()
        result = await create_impeller(
            mgr,
            "doc",
            "ws",
            "elem",
            ImpellerParameters(boss_height=0),
        )
        assert result["boss_sketch"] is None
        assert result["boss"] is None
        names = [c[1] for c in mgr.calls if c[0] == "add_feature"]
        assert not any("Boss" in n for n in names)

    @pytest.mark.asyncio
    async def test_default_params_used_when_none(self):
        mgr = _FakePartStudioManager()
        result = await create_impeller(mgr, "d", "w", "e")
        # Default params include a non-zero boss height.
        assert result["boss"] is not None

    @pytest.mark.asyncio
    async def test_propagates_validation_failure(self):
        mgr = _FakePartStudioManager()
        with pytest.raises(ValueError):
            await create_impeller(mgr, "d", "w", "e", ImpellerParameters(hub_radius=-1))
        # No API calls should have been made.
        assert mgr.calls == []

    @pytest.mark.asyncio
    async def test_raises_when_response_missing_feature_id(self):
        mgr = AsyncMock()
        mgr.get_plane_id.return_value = "PLN"
        mgr.add_feature.return_value = {"not_a_feature": True}
        with pytest.raises(RuntimeError, match="featureId"):
            await create_impeller(mgr, "d", "w", "e")

    @pytest.mark.asyncio
    async def test_accepts_top_level_featureid(self):
        mgr = AsyncMock()
        mgr.get_plane_id.return_value = "PLN"
        mgr.add_feature.return_value = {"featureId": "TOP_LEVEL_FID"}
        result = await create_impeller(mgr, "d", "w", "e")
        assert result["hub_sketch"] == "TOP_LEVEL_FID"

    @pytest.mark.asyncio
    async def test_uses_top_plane(self):
        mgr = _FakePartStudioManager()
        await create_impeller(mgr, "DOC", "WS", "ELEM")
        plane_calls = [c for c in mgr.calls if c[0] == "get_plane_id"]
        assert plane_calls == [("get_plane_id", "DOC", "WS", "ELEM", "Top")]
