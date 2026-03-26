"""
Access attributes of the current flow run dynamically.

Note that if a flow run cannot be discovered, all attributes will return empty values.

You can mock the runtime attributes for testing purposes by setting environment variables
prefixed with `PREFECT__RUNTIME__FLOW_RUN`.

Available attributes:
    - `id`: the flow run's unique ID
    - `tags`: the flow run's set of tags
    - `scheduled_start_time`: the flow run's expected scheduled start time; defaults to now if not present
"""
import os
from typing import Any, Callable, Dict, List, Optional, Union, get_args, get_origin, get_type_hints

import pendulum

from prefect._internal.concurrency.api import create_call, from_sync
from prefect.client.orchestration import get_client
from prefect.context import FlowRunContext, TaskRunContext

__all__ = ["id", "tags", "scheduled_start_time", "name", "flow_name", "parameters"]

CAST_ERROR = (
    "Environment variable override for runtime attribute {name!r} has type "
    "{real_type!r}, which cannot be cast from a string. Complex types such as "
    "lists and dicts cannot be mocked via `{env_key}`; set the value directly "
    "in a test fixture instead."
)


type_cast: Dict[type, Callable[[str], Any]] = {
    bool: lambda x: x.strip().lower() not in ("false", "0", ""),
    int: int,
    float: float,
    str: str,
    # `pendulum.parse` can return Date/Time/Duration as well, but for the
    # ISO-8601 datetimes we expect here it yields a DateTime instance.
    pendulum.DateTime: pendulum.parse,
}


def _resolve_return_type(func: Callable[[], Any]) -> Any:
    """Return the unwrapped (non-Optional) return type of a getter, or None."""
    hints = get_type_hints(func)
    return_type = hints.get("return")
    if return_type is None:
        return None
    # Unwrap Optional[X] / Union[X, None] -> X
    if get_origin(return_type) is Union:
        non_none = [a for a in get_args(return_type) if a is not type(None)]
        if len(non_none) == 1:
            return_type = non_none[0]
    return return_type


def _cast_env_value(name: str, env_key: str, value: str, func: Callable[[], Any]) -> Any:
    return_type = _resolve_return_type(func)
    if return_type is None:
        return value

    # Generic aliases (List[str], Dict[str, Any]) reduce to their origin.
    base_type = get_origin(return_type) or return_type

    caster = type_cast.get(base_type)
    if caster is None:
        raise ValueError(
            CAST_ERROR.format(name=name, real_type=return_type, env_key=env_key)
        )
    return caster(value)


def __getattr__(name: str) -> Any:
    """
    Attribute accessor for this submodule; note that imports also work with this:

        from prefect.runtime.flow_run import id
    """
    func = FIELDS.get(name)

    # Known attribute: allow env-var override, but cast to the getter's return
    # type and reject complex types we cannot safely parse from a string.
    if func is not None:
        env_key = f"PREFECT__RUNTIME__FLOW_RUN__{name.upper()}"
        if env_key in os.environ:
            return _cast_env_value(name, env_key, os.environ[env_key], func)
        return func()

    # Unknown attribute: preserve the existing escape hatch of returning the
    # raw env-var string if one is set, otherwise behave like a normal module.
    env_key = f"PREFECT__RUNTIME__FLOW_RUN__{name.upper()}"
    if env_key in os.environ:
        return os.environ[env_key]
    raise AttributeError(f"{__name__} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(__all__)


async def _get_flow_run(flow_run_id):
    async with get_client() as client:
        return await client.read_flow_run(flow_run_id)


async def _get_flow_from_run(flow_run_id):
    async with get_client() as client:
        flow_run = await client.read_flow_run(flow_run_id)
        return await client.read_flow(flow_run.flow_id)


def get_id() -> Optional[str]:
    flow_run_ctx = FlowRunContext.get()
    task_run_ctx = TaskRunContext.get()
    if flow_run_ctx is not None:
        return str(flow_run_ctx.flow_run.id)
    if task_run_ctx is not None:
        return str(task_run_ctx.task_run.flow_run_id)
    else:
        return os.getenv("PREFECT__FLOW_RUN_ID")


def get_tags() -> List[str]:
    flow_run_ctx = FlowRunContext.get()
    run_id = get_id()
    if flow_run_ctx is None and run_id is None:
        return []
    elif flow_run_ctx is None:
        flow_run = from_sync.call_soon_in_loop_thread(
            create_call(_get_flow_run, run_id)
        ).result()

        return flow_run.tags
    else:
        return flow_run_ctx.flow_run.tags


def get_name() -> Optional[str]:
    flow_run_ctx = FlowRunContext.get()
    run_id = get_id()
    if flow_run_ctx is None and run_id is None:
        return None
    elif flow_run_ctx is None:
        flow_run = from_sync.call_soon_in_loop_thread(
            create_call(_get_flow_run, run_id)
        ).result()

        return flow_run.name
    else:
        return flow_run_ctx.flow_run.name


def get_flow_name() -> Optional[str]:
    flow_run_ctx = FlowRunContext.get()
    run_id = get_id()
    if flow_run_ctx is None and run_id is None:
        return None
    elif flow_run_ctx is None:
        flow = from_sync.call_soon_in_loop_thread(
            create_call(_get_flow_from_run, run_id)
        ).result()

        return flow.name
    else:
        return flow_run_ctx.flow.name


def get_scheduled_start_time() -> pendulum.DateTime:
    flow_run_ctx = FlowRunContext.get()
    run_id = get_id()
    if flow_run_ctx is None and run_id is None:
        return pendulum.now("utc")
    elif flow_run_ctx is None:
        flow_run = from_sync.call_soon_in_loop_thread(
            create_call(_get_flow_run, run_id)
        ).result()

        return flow_run.expected_start_time
    else:
        return flow_run_ctx.flow_run.expected_start_time


def get_parameters() -> Dict[str, Any]:
    flow_run_ctx = FlowRunContext.get()
    run_id = get_id()
    if flow_run_ctx is not None:
        # Use the unserialized parameters from the context if available
        return flow_run_ctx.parameters
    elif run_id is not None:
        flow_run = from_sync.call_soon_in_loop_thread(
            create_call(_get_flow_run, run_id)
        ).result()

        return flow_run.parameters
    else:
        return {}


FIELDS = {
    "id": get_id,
    "tags": get_tags,
    "scheduled_start_time": get_scheduled_start_time,
    "name": get_name,
    "flow_name": get_flow_name,
    "parameters": get_parameters,
}
