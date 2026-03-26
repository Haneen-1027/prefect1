"""
Access attributes of the current task run dynamically.

Note that if a task run cannot be discovered, all attributes will return empty values.

You can mock the runtime attributes for testing purposes by setting environment variables
prefixed with `PREFECT__RUNTIME__TASK_RUN`.

Available attributes:
    - `id`: the task run's unique ID
    - `name`: the name of the task run
    - `tags`: the task run's set of tags
    - `parameters`: the parameters the task was called with
"""
import os
from typing import Any, Dict, List, Optional

from prefect.context import TaskRunContext
from prefect.runtime.flow_run import _cast_env_value

__all__ = ["id", "tags", "name", "parameters", "task_name"]


def __getattr__(name: str) -> Any:
    """
    Attribute accessor for this submodule; note that imports also work with this:

        from prefect.runtime.task_run import id
    """
    func = FIELDS.get(name)

    # Known attribute: allow env-var override, but cast to the getter's return
    # type and reject complex types we cannot safely parse from a string.
    if func is not None:
        env_key = f"PREFECT__RUNTIME__TASK_RUN__{name.upper()}"
        if env_key in os.environ:
            return _cast_env_value(name, env_key, os.environ[env_key], func)
        return func()

    # Unknown attribute: preserve the existing escape hatch of returning the
    # raw env-var string if one is set, otherwise behave like a normal module.
    env_key = f"PREFECT__RUNTIME__TASK_RUN__{name.upper()}"
    if env_key in os.environ:
        return os.environ[env_key]
    raise AttributeError(f"{__name__} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(__all__)


def get_id() -> Optional[str]:
    task_run_ctx = TaskRunContext.get()
    if task_run_ctx is not None:
        return str(task_run_ctx.task_run.id)


def get_tags() -> List[str]:
    task_run_ctx = TaskRunContext.get()
    if task_run_ctx is None:
        return []
    else:
        return task_run_ctx.task_run.tags


def get_name() -> Optional[str]:
    task_run_ctx = TaskRunContext.get()
    if task_run_ctx is None:
        return None
    else:
        return task_run_ctx.task_run.name


def get_task_name() -> Optional[str]:
    task_run_ctx = TaskRunContext.get()
    if task_run_ctx is None:
        return None
    else:
        return task_run_ctx.task.name


def get_parameters() -> Dict[str, Any]:
    task_run_ctx = TaskRunContext.get()
    if task_run_ctx is not None:
        return task_run_ctx.parameters
    else:
        return {}


FIELDS = {
    "id": get_id,
    "tags": get_tags,
    "name": get_name,
    "parameters": get_parameters,
    "task_name": get_task_name,
}
