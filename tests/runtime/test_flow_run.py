import dataclasses
import datetime

import pendulum
import pytest

from prefect import flow, states, tags
from prefect.client.schemas import FlowRun, TaskRun
from prefect.context import FlowRunContext, TaskRunContext
from prefect.flows import Flow
from prefect.runtime import flow_run
from prefect.runtime.flow_run import _cast_env_value


class TestAttributeAccessPatterns:
    async def test_access_unknown_attribute_fails(self):
        with pytest.raises(AttributeError, match="beep"):
            flow_run.beep

    async def test_import_unknown_attribute_fails(self):
        with pytest.raises(ImportError, match="boop"):
            from prefect.runtime.flow_run import boop  # noqa

    async def test_known_attributes_autocomplete(self):
        assert "id" in dir(flow_run)
        assert "foo" not in dir(flow_run)

    async def test_attribute_override_via_env_var(self, monkeypatch):
        monkeypatch.setenv(name="PREFECT__RUNTIME__FLOW_RUN__NEW_KEY", value="foobar")
        assert flow_run.new_key == "foobar"

    @pytest.mark.parametrize(
        "attr, env_value, expected",
        [
            ("id", "abc-123", "abc-123"),
            ("name", "my-run", "my-run"),
            ("flow_name", "my-flow", "my-flow"),
            (
                "scheduled_start_time",
                "2026-01-02T03:04:05+00:00",
                pendulum.datetime(2026, 1, 2, 3, 4, 5, tz="UTC"),
            ),
        ],
    )
    async def test_env_var_override_casts_known_attribute(
        self, monkeypatch, attr, env_value, expected
    ):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__FLOW_RUN__{attr.upper()}", value=env_value
        )
        value = getattr(flow_run, attr)
        assert value == expected
        assert type(value) is type(expected)

    @pytest.mark.parametrize(
        "raw, expected_type, expected_value",
        [
            ("true", bool, True),
            ("False", bool, False),
            ("42", int, 42),
            ("2.5", float, 2.5),
            ("hello", str, "hello"),
        ],
    )
    async def test_env_var_cast_registry_handles_scalars(
        self, monkeypatch, raw, expected_type, expected_value
    ):
        """Directly exercise the type_cast registry for scalar types."""
        from prefect.runtime.flow_run import type_cast

        assert type_cast[expected_type](raw) == expected_value

    @pytest.mark.parametrize("attr", ["tags", "parameters"])
    async def test_env_var_override_rejects_complex_types(self, monkeypatch, attr):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__FLOW_RUN__{attr.upper()}", value="anything"
        )
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            getattr(flow_run, attr)


class TestID:
    """
    This class may appear to reproduce some tests from the AttributeAccessPatterns tests
    but is intended to be copy / pastable for other new attributes to ensure full coverage of
    feature set for each attribute.
    """

    async def test_id_is_attribute(self):
        assert "id" in dir(flow_run)

    async def test_id_is_none_when_not_set(self):
        assert flow_run.id is None

    async def test_id_uses_env_var_when_set(self, monkeypatch):
        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value="foo")
        assert flow_run.id == "foo"

    async def test_id_prioritizes_context_info_over_env_var_dynamically(
        self, monkeypatch
    ):
        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value="foo")

        assert flow_run.id == "foo"

        @flow
        def flow_with_new_id():
            return flow_run.id

        new_id = flow_with_new_id()
        assert isinstance(new_id, str)
        assert flow_with_new_id() != "foo"
        assert flow_run.id == "foo"

    async def test_id_can_be_retrieved_from_task_run_context(self):
        with TaskRunContext.construct(task_run=TaskRun.construct(flow_run_id="foo")):
            assert flow_run.id == "foo"


class TestTags:
    async def test_tags_is_attribute(self):
        assert "tags" in dir(flow_run)

    async def test_tags_is_empty_when_not_set(self):
        assert flow_run.tags == []

    async def test_tags_returns_tags_when_present_dynamically(self):
        assert flow_run.tags == []

        @flow
        def run_with_tags():
            return flow_run.tags

        with tags("foo", "bar"):
            assert set(run_with_tags()) == {"foo", "bar"}

        assert flow_run.tags == []

    async def test_tags_pulls_from_api_when_needed(self, monkeypatch, prefect_client):
        run = await prefect_client.create_flow_run(
            flow=flow(lambda: None, name="test"), tags=["red", "green"]
        )
        assert flow_run.tags == []

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert set(flow_run.tags) == {"red", "green"}


class TestStartTime:
    async def test_scheduled_start_time_is_attribute(self):
        assert "scheduled_start_time" in dir(flow_run)

    async def test_scheduled_start_time_is_timestamp_when_not_set(self):
        assert isinstance(flow_run.scheduled_start_time, datetime.datetime)

    async def test_scheduled_start_time_pulls_from_api_when_needed(
        self, monkeypatch, prefect_client
    ):
        TIMESTAMP = pendulum.now("utc").add(days=7)
        run = await prefect_client.create_flow_run(
            flow=flow(lambda: None, name="test"),
            state=states.Scheduled(scheduled_time=TIMESTAMP),
        )
        assert flow_run.scheduled_start_time != TIMESTAMP

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert flow_run.scheduled_start_time == TIMESTAMP


class TestName:
    async def test_name_is_attribute(self):
        assert "name" in dir(flow_run)

    async def test_name_is_empty_when_not_set(self):
        assert flow_run.name is None

    async def test_name_returns_name_when_present_dynamically(self):
        assert flow_run.name is None

        with FlowRunContext.construct(flow_run=FlowRun.construct(name="foo")):
            assert flow_run.name == "foo"

        assert flow_run.name is None

    async def test_name_pulls_from_api_when_needed(self, monkeypatch, prefect_client):
        run = await prefect_client.create_flow_run(
            flow=flow(lambda: None, name="test"), name="foo"
        )
        assert flow_run.name is None

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert flow_run.name == "foo"


class TestFlowName:
    async def test_flow_name_is_attribute(self):
        assert "flow_name" in dir(flow_run)

    async def test_flow_name_is_empty_when_not_set(self):
        assert flow_run.flow_name is None

    async def test_flow_name_returns_flow_name_when_present_dynamically(self):
        assert flow_run.flow_name is None

        with FlowRunContext.construct(
            flow_run=FlowRun.construct(), flow=Flow(fn=lambda: None, name="foo")
        ):
            assert flow_run.flow_name == "foo"

        assert flow_run.flow_name is None

    async def test_flow_name_pulls_from_api_when_needed(
        self, monkeypatch, prefect_client
    ):
        run = await prefect_client.create_flow_run(
            flow=flow(lambda: None, name="foo"), name="bar"
        )
        assert flow_run.flow_name is None

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert flow_run.flow_name == "foo"


class TestParameters:
    async def test_parameters_is_attribute(self):
        assert "parameters" in dir(flow_run)

    async def test_parameters_is_dict_when_not_set(self):
        assert flow_run.parameters == {}

    async def test_parameters_from_context(self):
        with FlowRunContext.construct(
            flow_run=FlowRun.construct(id="foo"), parameters={"x": "foo", "y": "bar"}
        ):
            assert flow_run.parameters == {"x": "foo", "y": "bar"}

    async def test_parameters_from_api(self, monkeypatch, prefect_client):
        run = await prefect_client.create_flow_run(
            flow=flow(lambda: None, name="foo"), parameters={"x": "foo", "y": "bar"}
        )

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))
        assert flow_run.parameters == {"x": "foo", "y": "bar"}

    async def test_within_flow_run_uses_unserialized_parameters(self):
        @dataclasses.dataclass
        class Foo:
            y: int

        foo = Foo(y=1)

        @flow
        def my_flow(x):
            return flow_run.parameters

        assert my_flow(foo) == {"x": foo}

    async def test_outside_flow_run_uses_serialized_parameters(self, monkeypatch):
        @dataclasses.dataclass
        class Foo:
            y: int

        foo = Foo(y=1)

        @flow
        def my_flow(x):
            return flow_run.get_id()

        flow_run_id = my_flow(foo)

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=flow_run_id)
        assert flow_run.parameters == {"x": {"y": 1}}


# ---------------------------------------------------------------------------
# Typed env-var override tests
# ---------------------------------------------------------------------------


class TestTypedEnvOverrides:
    """Env-var overrides for *known* attributes are cast to the getter's type."""

    @pytest.mark.parametrize(
        "env_value, expected",
        [
            ("abc-123", "abc-123"),
            ("", ""),
        ],
    )
    async def test_str_attribute_passthrough(self, monkeypatch, env_value, expected):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__ID", env_value)
        assert flow_run.id == expected
        assert isinstance(flow_run.id, str)

    async def test_str_attribute_name(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__NAME", "my-run")
        assert flow_run.name == "my-run"

    async def test_str_attribute_flow_name(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__FLOW_NAME", "my-flow")
        assert flow_run.flow_name == "my-flow"

    @pytest.mark.parametrize(
        "env_value, expected",
        [
            ("2026-01-15T08:30:00Z", pendulum.datetime(2026, 1, 15, 8, 30, 0, tz="UTC")),
            ("2024-06-01T00:00:00+05:00", pendulum.datetime(2024, 6, 1, 0, 0, 0, tz=5)),
        ],
    )
    async def test_datetime_attribute_parsed(self, monkeypatch, env_value, expected):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__SCHEDULED_START_TIME", env_value)
        result = flow_run.scheduled_start_time
        assert isinstance(result, pendulum.DateTime)
        assert result == expected


class TestCastEnvValueUnit:
    """Unit tests for the _cast_env_value helper with all supported scalar types."""

    @pytest.mark.parametrize(
        "env_value, expected",
        [
            ("true", True),
            ("True", True),
            ("1", True),
            ("false", False),
            ("False", False),
            ("0", False),
            ("", False),
        ],
    )
    def test_bool_cast(self, env_value, expected):
        def getter() -> bool: ...
        assert _cast_env_value("x", "ENV_X", env_value, getter) is expected

    @pytest.mark.parametrize(
        "env_value, expected",
        [
            ("42", 42),
            ("-1", -1),
            ("0", 0),
        ],
    )
    def test_int_cast(self, env_value, expected):
        def getter() -> int: ...
        result = _cast_env_value("x", "ENV_X", env_value, getter)
        assert result == expected
        assert isinstance(result, int)

    @pytest.mark.parametrize(
        "env_value, expected",
        [
            ("3.14", 3.14),
            ("-0.5", -0.5),
            ("0", 0.0),
        ],
    )
    def test_float_cast(self, env_value, expected):
        def getter() -> float: ...
        result = _cast_env_value("x", "ENV_X", env_value, getter)
        assert result == pytest.approx(expected)
        assert isinstance(result, float)

    def test_str_cast(self):
        def getter() -> str: ...
        assert _cast_env_value("x", "ENV_X", "hello", getter) == "hello"

    def test_datetime_cast(self):
        def getter() -> pendulum.DateTime: ...
        result = _cast_env_value("x", "ENV_X", "2026-01-01T00:00:00Z", getter)
        assert isinstance(result, pendulum.DateTime)
        assert result == pendulum.datetime(2026, 1, 1, 0, 0, 0, tz="UTC")

    def test_optional_str_unwrapped(self):
        from typing import Optional

        def getter() -> Optional[str]: ...
        assert _cast_env_value("x", "ENV_X", "hello", getter) == "hello"

    def test_optional_int_unwrapped(self):
        from typing import Optional

        def getter() -> Optional[int]: ...
        result = _cast_env_value("x", "ENV_X", "7", getter)
        assert result == 7
        assert isinstance(result, int)


class TestComplexTypeEnvOverrideRejected:
    """Env-var overrides for list / dict attributes must raise ValueError."""

    async def test_tags_env_override_rejected(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__TAGS", "a,b,c")
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            flow_run.tags

    async def test_parameters_env_override_rejected(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__PARAMETERS", '{"x": 1}')
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            flow_run.parameters

    def test_list_return_type_rejected(self):
        from typing import List

        def getter() -> List[str]: ...
        with pytest.raises(ValueError, match="cannot be cast"):
            _cast_env_value("x", "ENV_X", "a,b", getter)

    def test_dict_return_type_rejected(self):
        from typing import Dict, Any

        def getter() -> Dict[str, Any]: ...
        with pytest.raises(ValueError, match="cannot be cast"):
            _cast_env_value("x", "ENV_X", "{}", getter)


class TestUnknownAttributeEnvOverride:
    """Unknown attributes still return raw strings via env var."""

    async def test_unknown_attribute_returns_raw_string(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__FLOW_RUN__CUSTOM_THING", "raw-value")
        assert flow_run.custom_thing == "raw-value"
        assert isinstance(flow_run.custom_thing, str)

    async def test_unknown_attribute_without_env_raises(self):
        with pytest.raises(AttributeError, match="no_such_attr"):
            flow_run.no_such_attr
