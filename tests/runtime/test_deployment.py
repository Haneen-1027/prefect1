import pytest

from prefect import flow
from prefect.runtime import deployment


@pytest.fixture
async def deployment_id(flow, prefect_client):
    response = await prefect_client.create_deployment(
        name="My Deployment",
        version="gold",
        flow_id=flow.id,
        tags=["foo"],
        parameters={"foo": "bar"},
    )
    return response


class TestAttributeAccessPatterns:
    async def test_access_unknown_attribute_fails(self):
        with pytest.raises(AttributeError, match="beep"):
            deployment.beep

    async def test_import_unknown_attribute_fails(self):
        with pytest.raises(ImportError, match="boop"):
            from prefect.runtime.deployment import boop  # noqa

    async def test_known_attributes_autocomplete(self):
        assert "id" in dir(deployment)
        assert "foo" not in dir(deployment)

    async def test_attribute_override_via_env_var(self, monkeypatch):
        monkeypatch.setenv(name="PREFECT__RUNTIME__DEPLOYMENT__NEW_KEY", value="foobar")
        assert deployment.new_key == "foobar"

    @pytest.mark.parametrize(
        "attr, env_value, expected",
        [
            ("id", "dep-123", "dep-123"),
            ("name", "my-deployment", "my-deployment"),
            ("version", "v1.2.3", "v1.2.3"),
            ("flow_run_id", "fr-456", "fr-456"),
        ],
    )
    async def test_env_var_override_casts_known_attribute(
        self, monkeypatch, attr, env_value, expected
    ):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__DEPLOYMENT__{attr.upper()}", value=env_value
        )
        value = getattr(deployment, attr)
        assert value == expected
        assert type(value) is type(expected)

    @pytest.mark.parametrize("attr", ["parameters"])
    async def test_env_var_override_rejects_complex_types(self, monkeypatch, attr):
        monkeypatch.setenv(
            name=f"PREFECT__RUNTIME__DEPLOYMENT__{attr.upper()}", value="anything"
        )
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            getattr(deployment, attr)


class TestID:
    """
    This class may appear to reproduce some tests from the AttributeAccessPatterns tests
    but is intended to be copy / pastable for other new attributes to ensure full coverage of
    feature set for each attribute.
    """

    async def test_id_is_attribute(self):
        assert "id" in dir(deployment)

    async def test_id_is_none_when_not_set(self, monkeypatch, prefect_client):
        assert deployment.id is None

        run = await prefect_client.create_flow_run(flow=flow(lambda: None, name="test"))
        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert deployment.id is None

    async def test_id_is_loaded_when_run_id_known(
        self, deployment_id, monkeypatch, prefect_client
    ):
        flow_run = await prefect_client.create_flow_run_from_deployment(deployment_id)

        assert deployment.id is None

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(flow_run.id))
        assert deployment.id == str(deployment_id)


class TestName:
    async def test_name_is_attribute(self):
        assert "name" in dir(deployment)

    async def test_name_is_none_when_not_set(self, monkeypatch, prefect_client):
        assert deployment.name is None

        run = await prefect_client.create_flow_run(flow=flow(lambda: None, name="test"))
        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert deployment.name is None

    async def test_name_is_loaded_when_run_name_known(
        self, deployment_id, monkeypatch, prefect_client
    ):
        flow_run = await prefect_client.create_flow_run_from_deployment(deployment_id)

        assert deployment.name is None

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(flow_run.id))
        assert deployment.name == "My Deployment"


class TestVersion:
    async def test_version_is_attribute(self):
        assert "version" in dir(deployment)

    async def test_version_is_none_when_not_set(self, monkeypatch, prefect_client):
        assert deployment.version is None

        run = await prefect_client.create_flow_run(flow=flow(lambda: None, name="test"))

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(run.id))

        assert deployment.version is None

    async def test_version_is_loaded_when_run_version_known(
        self, deployment_id, monkeypatch, prefect_client
    ):
        flow_run = await prefect_client.create_flow_run_from_deployment(deployment_id)

        assert deployment.version is None

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(flow_run.id))
        assert deployment.version == "gold"


class TestFlowRunId:
    async def test_run_id_is_attribute(self):
        assert "flow_run_id" in dir(deployment)

    async def test_run_id_is_none_when_not_set(self):
        assert deployment.flow_run_id is None

    async def test_run_id_uses_env_var_when_set(self, monkeypatch):
        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value="foo")
        assert deployment.flow_run_id == "foo"


class TestParameters:
    async def test_parameters_is_attribute(self):
        assert "parameters" in dir(deployment)

    async def test_parameters_is_empty_when_not_set(self):
        assert deployment.parameters == {}

    async def test_parameters_are_loaded_when_run_id_known(
        self, deployment_id, monkeypatch, prefect_client
    ):
        flow_run = await prefect_client.create_flow_run_from_deployment(deployment_id)

        assert deployment.parameters == {}

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(flow_run.id))
        assert deployment.parameters == {"foo": "bar"}  # see fixture at top of file

        flow_run = await prefect_client.create_flow_run_from_deployment(
            deployment_id, parameters={"foo": 42}
        )

        monkeypatch.setenv(name="PREFECT__FLOW_RUN_ID", value=str(flow_run.id))
        assert deployment.parameters == {"foo": 42}


# ---------------------------------------------------------------------------
# Typed env-var override tests
# ---------------------------------------------------------------------------


class TestTypedEnvOverrides:
    @pytest.mark.parametrize(
        "attr, env_suffix, env_value, expected",
        [
            ("id", "ID", "dep-abc-123", "dep-abc-123"),
            ("name", "NAME", "my-deployment", "my-deployment"),
            ("version", "VERSION", "v2.1", "v2.1"),
            ("flow_run_id", "FLOW_RUN_ID", "run-xyz", "run-xyz"),
        ],
    )
    async def test_str_attributes_passthrough(
        self, monkeypatch, attr, env_suffix, env_value, expected
    ):
        monkeypatch.setenv(f"PREFECT__RUNTIME__DEPLOYMENT__{env_suffix}", env_value)
        assert getattr(deployment, attr) == expected
        assert isinstance(getattr(deployment, attr), str)


class TestComplexTypeEnvOverrideRejected:
    async def test_parameters_env_override_rejected(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__DEPLOYMENT__PARAMETERS", '{"x": 1}')
        with pytest.raises(ValueError, match="cannot be cast from a string"):
            deployment.parameters


class TestUnknownAttributeEnvOverride:
    async def test_unknown_attribute_returns_raw_string(self, monkeypatch):
        monkeypatch.setenv("PREFECT__RUNTIME__DEPLOYMENT__CUSTOM_THING", "raw-value")
        assert deployment.custom_thing == "raw-value"

    async def test_unknown_attribute_without_env_raises(self):
        with pytest.raises(AttributeError, match="no_such_attr"):
            deployment.no_such_attr
