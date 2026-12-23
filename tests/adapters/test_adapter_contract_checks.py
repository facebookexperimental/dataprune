# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Registration must reject bad signatures; pipeline must
reject bad return shapes per table instead of scanning bad data."""

from __future__ import annotations

import functools
import inspect
import types
from datetime import date

import pytest
import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_API_VERSION, ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.discovery import check_adapter_contract
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, Unknown
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


class _NotCallable:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = 123

    def get_column_usage(self, table, window_days):
        return []


class _MissingWindowDays:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table):
        return []


class _ExtraRequiredParam:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table, extra):
        return []

    def get_column_usage(self, table, window_days):
        return []


class _VarArgs:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table, *args):
        return []

    def get_column_usage(self, table, window_days, *args, **kwargs):
        return []


class _Defaults:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table, extra=None):
        return []

    def get_column_usage(self, table, window_days=30):
        return []


class _StaticAndClassMethods:
    adapter_api_version = ADAPTER_API_VERSION

    @staticmethod
    def get_all_columns(table):
        return []

    @classmethod
    def get_column_usage(cls, table, window_days):
        return []


class _StrCols:
    """Right arities, wrong return shape — registration
    accepts it; the pipeline must reject the shape at scan time."""

    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return "abc"

    def get_column_usage(self, table, window_days):
        return []


def test_registration_rejects_non_callable_method():
    with pytest.raises(AdapterContractError) as excinfo:
        check_adapter_contract("notcallable", _NotCallable)
    assert "notcallable" in str(excinfo.value)
    assert "get_all_columns" in str(excinfo.value)
    assert "get_column_usage" not in str(excinfo.value)


def test_registration_rejects_missing_window_days():
    with pytest.raises(AdapterContractError) as excinfo:
        check_adapter_contract("missing-window", _MissingWindowDays)
    assert "missing-window" in str(excinfo.value)
    assert "get_column_usage" in str(excinfo.value)


def test_registration_rejects_extra_required_param():
    with pytest.raises(AdapterContractError) as excinfo:
        check_adapter_contract("extra-param", _ExtraRequiredParam)
    assert "extra-param" in str(excinfo.value)
    assert "get_all_columns" in str(excinfo.value)


def test_registration_accepts_varargs_defaults_and_static_forms():
    check_adapter_contract("varargs", _VarArgs)
    check_adapter_contract("defaults", _Defaults)
    check_adapter_contract("static", _StaticAndClassMethods)
    check_adapter_contract("strcols", _StrCols)


def _usage_row(table):
    return [
        ColumnReport(
            name="a",
            table=table,
            query_count=Known(50),
            created_on=Known(date(2020, 1, 1)),
            data_type=Known("VARCHAR"),
        )
    ]


class _LruCached:
    adapter_api_version = ADAPTER_API_VERSION

    @functools.lru_cache(maxsize=None)  # noqa: B019, UP033
    def get_all_columns(self, table):
        return [SchemaColumn(name="a")]

    @functools.lru_cache(maxsize=None)  # noqa: B019, UP033
    def get_column_usage(self, table, window_days):
        return _usage_row(table)


class _Cached:
    adapter_api_version = ADAPTER_API_VERSION

    @functools.cache  # noqa: B019
    def get_all_columns(self, table):
        return [SchemaColumn(name="a")]

    @functools.cache  # noqa: B019
    def get_column_usage(self, table, window_days):
        return _usage_row(table)


class _PartialMethod:
    adapter_api_version = ADAPTER_API_VERSION

    get_all_columns = functools.partialmethod(lambda self, table: [SchemaColumn(name="a")])
    get_column_usage = functools.partialmethod(lambda self, table, window_days: _usage_row(table))


class _SingleDispatch:
    adapter_api_version = ADAPTER_API_VERSION

    @functools.singledispatchmethod
    def get_all_columns(self, table):
        return [SchemaColumn(name="a")]

    @get_all_columns.register
    def _(self, table: str):
        return [SchemaColumn(name="a")]

    @functools.singledispatchmethod
    def get_column_usage(self, table, window_days):
        return _usage_row(table)

    @get_column_usage.register
    def _(self, table: str, window_days: int):
        return _usage_row(table)


class _LruCachedBadArity:
    adapter_api_version = ADAPTER_API_VERSION

    @functools.lru_cache(maxsize=None)  # noqa: B019, UP033
    def get_all_columns(self, table):
        return []

    @functools.lru_cache(maxsize=None)  # noqa: B019, UP033
    def get_column_usage(self, table):
        return []


@pytest.mark.parametrize(
    "cls",
    [_LruCached, _Cached, _PartialMethod, _SingleDispatch],
)
def test_registration_accepts_decorated_methods(cls):
    check_adapter_contract(cls.__name__.lower(), cls)
    result = _pipeline(cls()).run("t")
    assert result.table == "t"
    assert result.total_columns == 1


class _SideEffectDescriptor:
    """Wraps a function; binding a real receiver has a side effect."""

    def __init__(self, func):
        self.func = func
        self.invoked = False

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self.func
        self.invoked = True
        return self.func.__get__(obj, objtype)


class _InstanceOnlyDescriptor:
    """Refuses any receiver that is not an instance of the owner class."""

    def __init__(self, func):
        self.func = func
        self.invoked = False

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self.func
        self.invoked = True
        if objtype is None or not isinstance(obj, objtype):
            raise TypeError("receiver must be an instance of the adapter class")
        return self.func.__get__(obj, objtype)


class _CachingDescriptor:
    """Caches the bound method into the instance dict (no dict on a bare object)."""

    def __init__(self, func):
        self.func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self.func
        bound = self.func.__get__(obj, objtype)
        obj.__dict__[self.func.__name__] = bound
        return bound


class _BadArityDescriptor:
    """Class view is the descriptor itself; its call shape misses window_days."""

    def __init__(self, func):
        self.func = func
        self.invoked = False

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        self.invoked = True
        return self.func.__get__(obj, objtype)

    def __call__(self, table):
        return self.func(table)


class _SideEffectAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _SideEffectDescriptor(lambda self, table: [SchemaColumn(name="a")])
    get_column_usage = _SideEffectDescriptor(lambda self, table, window_days: _usage_row(table))


class _InstanceOnlyAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _InstanceOnlyDescriptor(lambda self, table: [SchemaColumn(name="a")])
    get_column_usage = _InstanceOnlyDescriptor(lambda self, table, window_days: _usage_row(table))


def _caching_columns(self, table):
    return [SchemaColumn(name="a")]


def _caching_usage(self, table, window_days):
    return _usage_row(table)


class _CachingAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _CachingDescriptor(_caching_columns)
    get_column_usage = _CachingDescriptor(_caching_usage)


class _GoodArityDescriptor:
    """Class view is the descriptor itself; its call shape is correct."""

    def __init__(self, func):
        self.func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return self.func.__get__(obj, objtype)

    def __call__(self, table, window_days=None):
        return self.func(table, window_days)


class _BadArityDescriptorAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _BadArityDescriptor(lambda self, table: [SchemaColumn(name="a")])
    get_column_usage = _BadArityDescriptor(lambda self, table: [])


class _GoodArityDescriptorAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _GoodArityDescriptor(lambda self, table: [SchemaColumn(name="a")])
    get_column_usage = _GoodArityDescriptor(lambda self, table, window_days: _usage_row(table))


def test_registration_never_resolves_unknown_descriptors():
    columns = _SideEffectAdapter.__dict__["get_all_columns"]
    usage = _SideEffectAdapter.__dict__["get_column_usage"]
    check_adapter_contract("side-effect", _SideEffectAdapter)
    assert columns.invoked is False
    assert usage.invoked is False
    assert _pipeline(_SideEffectAdapter()).run("t").total_columns == 1
    assert columns.invoked is True
    assert usage.invoked is True


def test_registration_accepts_descriptor_refusing_non_instance_receiver():
    columns = _InstanceOnlyAdapter.__dict__["get_all_columns"]
    usage = _InstanceOnlyAdapter.__dict__["get_column_usage"]
    check_adapter_contract("instance-only", _InstanceOnlyAdapter)
    assert columns.invoked is False
    assert usage.invoked is False
    assert _pipeline(_InstanceOnlyAdapter()).run("t").total_columns == 1


def test_registration_accepts_descriptor_caching_into_instance_dict():
    check_adapter_contract("caching", _CachingAdapter)
    assert _pipeline(_CachingAdapter()).run("t").total_columns == 1


def test_registration_accepts_unknown_descriptor_with_right_arity():
    check_adapter_contract("good-arity-descriptor", _GoodArityDescriptorAdapter)
    assert _pipeline(_GoodArityDescriptorAdapter()).run("t").total_columns == 1


def test_registration_rejects_unknown_descriptor_with_wrong_arity():
    usage = _BadArityDescriptorAdapter.__dict__["get_column_usage"]
    with pytest.raises(AdapterContractError, match="get_column_usage"):
        check_adapter_contract("bad-arity-descriptor", _BadArityDescriptorAdapter)
    assert usage.invoked is False


class _MethodLikeColumns:
    """Class-based decorator: __get__ binds the descriptor, __call__ runs it."""

    def __init__(self, func):
        self.func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return types.MethodType(self, obj)

    def __call__(self, inst, table):
        return self.func(inst, table)


class _MethodLikeUsage:
    def __init__(self, func):
        self.func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return types.MethodType(self, obj)

    def __call__(self, inst, table, window_days):
        return self.func(inst, table, window_days)


class _MethodLikeAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _MethodLikeColumns(lambda inst, table: [SchemaColumn(name="a")])
    get_column_usage = _MethodLikeUsage(lambda inst, table, window_days: _usage_row(table))


class _CustomCallGetter:
    """A custom descriptor used as __call__; resolving it must never run."""

    def __init__(self):
        self.invoked = False

    def __get__(self, obj, objtype=None):
        self.invoked = True
        raise AssertionError("__call__ descriptor must never resolve during registration")


class _CustomCallDescriptor:
    __call__ = _CustomCallGetter()

    def __init__(self, func):
        self.func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return self.func.__get__(obj, objtype)


class _CustomCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _CustomCallDescriptor(_caching_columns)
    get_column_usage = _CustomCallDescriptor(_caching_usage)


def _static_call_columns(self, table):
    return [SchemaColumn(name="a")]


def _static_call_usage(self, table, window_days):
    return _usage_row(table)


class _StaticCallColumns:
    __call__ = staticmethod(_static_call_columns)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _static_call_columns.__get__(obj, objtype)


class _StaticCallUsage:
    __call__ = staticmethod(_static_call_usage)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _static_call_usage.__get__(obj, objtype)


class _StaticCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _StaticCallColumns()
    get_column_usage = _StaticCallUsage()


class _ClassCallColumns:
    @classmethod
    def __call__(cls, table):
        return [SchemaColumn(name="a")]

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _static_call_columns.__get__(obj, objtype)


class _ClassCallUsage:
    @classmethod
    def __call__(cls, table, window_days):
        return _usage_row(table)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _static_call_usage.__get__(obj, objtype)


class _ClassCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _ClassCallColumns()
    get_column_usage = _ClassCallUsage()


def test_registration_accepts_method_like_descriptor_instance():
    check_adapter_contract("method-like", _MethodLikeAdapter)
    assert _pipeline(_MethodLikeAdapter()).run("t").total_columns == 1


def test_registration_never_resolves_custom_call_descriptor():
    check_adapter_contract("custom-call", _CustomCallAdapter)
    # Plain attribute access would resolve the __call__ descriptor
    # itself, so read it statically like the implementation does.
    getter = inspect.getattr_static(_CustomCallDescriptor, "__call__")
    assert getter.invoked is False
    assert _pipeline(_CustomCallAdapter()).run("t").total_columns == 1


@pytest.mark.parametrize("cls", [_StaticCallAdapter, _ClassCallAdapter])
def test_registration_accepts_static_and_class_call(cls):
    check_adapter_contract(cls.__name__.lower(), cls)
    assert _pipeline(cls()).run("t").total_columns == 1


class _PlainStaticCallColumns:
    __call__ = staticmethod(lambda table: [SchemaColumn(name="a")])


class _PlainStaticCallUsage:
    __call__ = staticmethod(lambda table, window_days: _usage_row(table))


class _PlainStaticCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _PlainStaticCallColumns()
    get_column_usage = _PlainStaticCallUsage()


class _PlainClassCallColumns:
    @classmethod
    def __call__(cls, table):
        return [SchemaColumn(name="a")]


class _PlainClassCallUsage:
    @classmethod
    def __call__(cls, table, window_days):
        return _usage_row(table)


class _PlainClassCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _PlainClassCallColumns()
    get_column_usage = _PlainClassCallUsage()


class _PlainCustomCallGetter:
    """A custom descriptor used as __call__; resolving it must never run."""

    def __init__(self):
        self.invoked = False

    def __get__(self, obj, objtype=None):
        self.invoked = True
        raise AssertionError("__call__ descriptor must never resolve during registration")


class _PlainCustomCallColumns:
    __call__ = _PlainCustomCallGetter()


class _PlainCustomCallUsage:
    __call__ = _PlainCustomCallGetter()


class _PlainCustomCallAdapter:
    adapter_api_version = ADAPTER_API_VERSION
    get_all_columns = _PlainCustomCallColumns()
    get_column_usage = _PlainCustomCallUsage()


@pytest.mark.parametrize("cls", [_PlainStaticCallAdapter, _PlainClassCallAdapter])
def test_registration_accepts_plain_callable_static_and_class_call(cls):
    check_adapter_contract(cls.__name__.lower(), cls)
    assert _pipeline(cls()).run("t").total_columns == 1


def test_registration_never_resolves_plain_custom_call_descriptor():
    check_adapter_contract("plain-custom-call", _PlainCustomCallAdapter)
    # Plain attribute access would resolve the __call__ descriptor
    # itself, so read it statically like the implementation does.
    assert inspect.getattr_static(_PlainCustomCallColumns, "__call__").invoked is False
    assert inspect.getattr_static(_PlainCustomCallUsage, "__call__").invoked is False


def test_registration_rejects_decorated_method_with_wrong_arity():
    with pytest.raises(AdapterContractError, match="get_column_usage"):
        check_adapter_contract("lru-bad", _LruCachedBadArity)


class _BadCliAdapter:
    """Returns a string for one table, a good list for the other."""

    adapter_api_version = ADAPTER_API_VERSION

    @classmethod
    def from_cli(cls, table_name=""):
        return cls()

    def get_all_columns(self, table):
        return "abc" if table == "bad" else [SchemaColumn(name="a")]

    def get_column_usage(self, table, window_days):
        return _usage_row(table)

    def get_downstream_consumers(self, table, column):
        return Known([])

    def resolve_owner(self, table, column):
        return Known("team")

    def is_keep_alive(self, table, column):
        return Known(False)

    def get_keep_alive_tags(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_cleanup_list_version(self, table, column):
        return Unknown("no cleanup list version reported")


def test_cli_scan_fails_only_the_bad_table(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "badcli", _BadCliAdapter)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "badcli"},
                "tables": [{"name": "good"}, {"name": "bad"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            }
        )
    )
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg), "--no-notify"])
    assert result.exit_code == 1, result.output
    assert "Pipeline failed for table 'bad'" in result.output
    assert "get_all_columns" in result.output
    assert "list[SchemaColumn]" in result.output
    assert "Traceback" not in result.output
    assert "1 of 2 table(s) failed" in result.output
    assert "1 table(s) completed" in result.output


class _CanonicalIntAdapter(_BadCliAdapter):
    """Canonical table hook returning a number: the table fails, not the run."""

    def canonical_table(self, table):
        return 123


class _StringAliasesAdapter(_BadCliAdapter):
    """Alias hook returning a string: the spelling set must not split it."""

    def table_aliases(self, table):
        return "orders"


def _scan_config(tmp_path, adapter_name):
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": adapter_name},
                "tables": [{"name": "t"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            }
        )
    )
    return cfg


def test_cli_scan_fails_table_on_non_string_canonical(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "canonint", _CanonicalIntAdapter)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--config", str(_scan_config(tmp_path, "canonint")), "--no-notify"]
    )
    assert result.exit_code == 1, result.output
    assert "canonical_table" in result.output
    assert "expected a non-empty str or None" in result.output
    assert "Traceback" not in result.output


def test_cli_scan_fails_table_on_string_aliases(tmp_path, monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "straliases", _StringAliasesAdapter)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--config", str(_scan_config(tmp_path, "straliases")), "--no-notify"]
    )
    assert result.exit_code == 1, result.output
    assert "table_aliases" in result.output
    assert "list[str]" in result.output
    assert "Traceback" not in result.output


def test_registration_accepts_builtin_adapters():
    from dataprune.adapters.dbt_adapter import DbtAdapter
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    check_adapter_contract("duckdb", DuckDBAdapter)
    check_adapter_contract("dbt", DbtAdapter)


class _BadCanonicalArity:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def canonical_table(self):
        return "x"


class _ClassmethodAliases:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def table_aliases(cls, table):
        return []


class _GoodIdentityHooks:
    adapter_api_version = ADAPTER_API_VERSION

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    def canonical_table(self, table):
        return table

    def table_aliases(self, table):
        return []


def test_registration_rejects_canonical_table_with_wrong_arity():
    with pytest.raises(AdapterContractError, match="canonical_table"):
        check_adapter_contract("badcanon", _BadCanonicalArity)


def test_registration_rejects_classmethod_identity_hook():
    with pytest.raises(AdapterContractError, match="table_aliases"):
        check_adapter_contract("cmaliases", _ClassmethodAliases)


def test_registration_accepts_identity_hooks():
    check_adapter_contract("goodidentity", _GoodIdentityHooks)


class _ShapedProvider:
    """Returns whatever shape the test configures, per table."""

    def __init__(self, columns, usage):
        self._columns = columns
        self._usage = usage

    def get_all_columns(self, table):
        return self._columns(table) if callable(self._columns) else self._columns

    def get_column_usage(self, table, window_days):
        return self._usage(table) if callable(self._usage) else self._usage


def _good_usage(table):
    return [
        ColumnReport(
            name="a",
            table=table,
            query_count=Known(0),
            created_on=Known(date(2020, 1, 1)),
            data_type=Known("VARCHAR"),
        )
    ]


def _pipeline(provider):
    return DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        config=DataPruneConfig(table="t"),
    )


def test_pipeline_rejects_string_columns():
    pipe = _pipeline(_ShapedProvider("abc", _good_usage))
    with pytest.raises(AdapterContractError) as excinfo:
        pipe.discover("t")
    assert "get_all_columns" in str(excinfo.value)
    assert "list[SchemaColumn]" in str(excinfo.value)


def test_pipeline_rejects_non_string_column_element():
    pipe = _pipeline(_ShapedProvider([1, 2], _good_usage))
    with pytest.raises(AdapterContractError, match="get_all_columns"):
        pipe.discover("t")


def test_pipeline_rejects_tuple_columns():
    pipe = _pipeline(_ShapedProvider(("a", "b"), _good_usage))
    with pytest.raises(AdapterContractError, match="get_all_columns"):
        pipe.discover("t")


def test_pipeline_rejects_generator_columns():
    pipe = _pipeline(_ShapedProvider((x for x in ["a"]), _good_usage))
    with pytest.raises(AdapterContractError, match="get_all_columns"):
        pipe.discover("t")


def test_pipeline_rejects_dict_usage_rows():
    pipe = _pipeline(_ShapedProvider([SchemaColumn(name="a")], [{"name": "a"}]))
    with pytest.raises(AdapterContractError) as excinfo:
        pipe.discover("t")
    assert "get_column_usage" in str(excinfo.value)
    assert "returned dict for row; expected a source value" in str(excinfo.value)


def test_pipeline_rejects_string_usage():
    pipe = _pipeline(_ShapedProvider([SchemaColumn(name="a")], "abc"))
    with pytest.raises(AdapterContractError, match="get_column_usage"):
        pipe.discover("t")


def test_pipeline_fails_only_the_bad_table():
    def columns(table):
        return "abc" if table == "bad" else [SchemaColumn(name="a")]

    pipe = _pipeline(_ShapedProvider(columns, _good_usage))
    results = {}
    errors = {}
    for table in ("good", "bad", "also_good"):
        try:
            results[table] = pipe.run(table)
        except AdapterContractError as exc:
            errors[table] = str(exc)
    assert set(results) == {"good", "also_good"}
    assert set(errors) == {"bad"}
    assert "get_all_columns" in errors["bad"]
    assert results["good"].table == "good"
    assert results["also_good"].table == "also_good"
