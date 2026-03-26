import pytest

from prefect.client.schemas import TaskRun
from prefect.context import TaskRunContext
from prefect.runtime import task_run
from prefect.tasks import Task


class TestAttributeAccessPatterns:
    async def test_access_unknown_attribute_fails(self):
        with pytest.raises(AttributeError, match="beep"):
            task_run.beep

    async def test_import_unknown_attribute_fails(self):
        with pytest.raises(ImportError, match="boop"):
            from prefect.runtime.task_run import boop  # noqa

    async def test_known_attributes_autocomplete(self):
        assert "id" in dir(task_run)
        assert "foo" not in dir(task_run)

    async def test_attribute_override_via_env_var(self, monkeypatch):
        monkeypatch.setenv(name="PREFECT__RUNTIME__TASK_RUN__NEW_KEY", value="foobar")
        assert task_run.new_key == "foobar"

    @pytest.mark.parametrize(
        "attr, env_value, expected",
        [
            ("id", "task-xyz", "task-xyz"),
            ("name", "my-task-run", "my-task-run"),
            ("task_name", "my-task", "my-task"),
        ],
    )
    async def test_env_var_override_casts_known_attribute(
        self, monkeypatch, attr, env_value, expected
    ):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__TASK_RUN__{attr.upper()}", value=env_value
        )
        value = getattr(task_run, attr)
        assert value == expected
        assert type(value) is type(expected)

    @pytest.mark.parametrize("attr", ["tags", "parameters"])
    async def test_env_var_override_rejects_complex_types(self, monkeypatch, attr):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__TASK_RUN__{attr.upper()}", value="anything"
        )
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            getattr(task_run, attr)


class TestID:
    async def test_id_is_attribute(self):
        assert "id" in dir(task_run)

    async def test_id_is_none_when_not_set(self):
        assert task_run.id is None

    async def test_id_from_context(self):
        with TaskRunContext.construct(task_run=TaskRun.construct(id="foo")):
            assert task_run.id == "foo"


class TestTags:
    async def test_tags_is_attribute(self):
        assert "tags" in dir(task_run)

    async def test_tags_is_empty_when_not_set(self):
        assert task_run.tags == []

    async def test_tags_returns_tags_when_present_dynamically(self):
        with TaskRunContext.construct(task_run=TaskRun.construct(tags=["foo", "bar"])):
            assert task_run.tags == ["foo", "bar"]


class TestParameters:
    async def test_parameters_is_attribute(self):
        assert "parameters" in dir(task_run)

    async def test_parameters_is_dict_when_not_set(self):
        assert task_run.parameters == {}

    async def test_parameters_from_context(self):
        with TaskRunContext.construct(parameters={"x": "foo", "y": "bar"}):
            assert task_run.parameters == {"x": "foo", "y": "bar"}


class TestName:
    async def test_name_is_attribute(self):
        assert "name" in dir(task_run)

    async def test_name_is_none_when_not_set(self):
        assert task_run.name is None

    async def test_name_from_context(self):
        with TaskRunContext.construct(task_run=TaskRun.construct(name="foo")):
            assert task_run.name == "foo"


class TestTaskName:
    async def test_task_name_is_attribute(self):
        assert "task_name" in dir(task_run)

    async def test_task_name_is_none_when_not_set(self):
        assert task_run.task_name is None

    async def test_task_name_from_context(self):
        with TaskRunContext.construct(task=Task(fn=lambda: None, name="foo")):
            assert task_run.task_name == "foo"


# ---------------------------------------------------------------------------
# Typed env-var override tests
# ---------------------------------------------------------------------------


class TestTypedEnvOverrides:
    @pytest.mark.parametrize(
        "attr, env_suffix, env_value, expected",
        [
            ("id", "ID", "task-abc", "task-abc"),
            ("name", "NAME", "my-task-run", "my-task-run"),
            ("task_name", "TASK_NAME", "my-task", "my-task"),
        ],
    )
    async def test_str_attributes_passthrough(
        self, monkeypatch, attr, env_suffix, env_value, expected
    ):
        monkeypatch.setenv(f"PREFECT__RUNTIME__TASK_RUN__{env_suffix}", env_value)
        assert getattr(task_run, attr) == expected
        assert isinstance(getattr(task_run, attr), str)


class TestComplexTypeEnvOverrideRejected:
    async def test_tags_env_override_rejected(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__TASK_RUN__TAGS", "a,b")
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            task_run.tags

    async def test_parameters_env_override_rejected(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__TASK_RUN__PARAMETERS", '{"x": 1}')
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            task_run.parameters


class TestUnknownAttributeEnvOverride:
    async def test_unknown_attribute_returns_raw_string(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__TASK_RUN__CUSTOM_THING", "raw-value")
        assert task_run.custom_thing == "raw-value"

    async def test_unknown_attribute_without_env_raises(self):
        with pytest.raises(AttributeError, match="no_such_attr"):
            task_run.no_such_attr
