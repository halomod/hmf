import warnings

import numpy as np
import pytest

import hmf._internals._cache as cache
from hmf._internals._cache import cached_quantity, hidden_loc, obj_eq, parameter, subframework
from hmf._internals._framework import Framework


class _CacheBase:
    def __init__(self):
        self._validate = False
        self.validate_calls = 0
        self.a = 1
        self.flag = False
        self.opts_params = {"a": 1}
        self._validate = True

    def validate(self):
        self.validate_calls += 1

    @parameter("param")
    def a(self, val):
        return val

    @parameter("switch")
    def flag(self, val):
        return val

    @parameter("param")
    def opts_params(self, val):
        return val

    @cached_quantity
    def q(self):
        return self.a + (1 if self.flag else 0)

    @cached_quantity
    def qchild(self):
        return self.q + 1


class _Child:
    def __init__(self):
        self._validate = False
        self.a = 2

    @parameter("param")
    def a(self, val):
        return val

    @cached_quantity
    def child_q(self):
        return self.a + 1


class _Parent:
    def __init__(self):
        self._validate = False
        self.p = 3
        self._counter = 0

    @parameter("param")
    def p(self, val):
        return val

    @subframework
    def sub(self):
        return _Child()

    @cached_quantity
    def q(self):
        self._counter += 1
        return self.p + self.sub.child_q


class _FailingParent(_Parent):
    @cached_quantity
    def q_fail(self):
        _ = self.sub.child_q
        raise ValueError("boom")


class _DictLike:
    def __init__(self, data):
        self._data = data

    def __eq__(self, other):
        raise ValueError("no bool")

    def __array__(self, *args, **kwargs):
        raise ValueError("no array")

    def keys(self):
        return self._data.keys()

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)


class _DocStr:
    def __init__(self, value):
        self.value = value

    def strip(self):
        return self.value

    def __bool__(self):
        return True


def _doc_param(self, val):
    return val


_doc_param.__doc__ = _DocStr("\nDoc with leading newline.")


class _DocParam:
    def __init__(self):
        self._validate = False
        self.doc = 1

    doc = parameter("param")(_doc_param)


def test_hidden_loc_underscores():
    obj = _CacheBase()

    assert hidden_loc(obj, "_x") == "__CacheBase__x"


def test_obj_eq_numpy():
    assert obj_eq(np.array([1, 2]), np.array([1, 2]))


def test_obj_eq_dictlike_keys(monkeypatch):
    def fake_array_equal(a, b):
        if isinstance(a, _DictLike) or isinstance(b, _DictLike):
            # Kept as ValueError (not TypeError): this exercises the `except ValueError`
            # branch in hmf._internals._cache.obj_eq, which only catches ValueError.
            raise ValueError("boom")  # noqa: TRY004
        return np.array_equal(a, b)

    monkeypatch.setattr(cache, "array_equal", fake_array_equal)

    left = _DictLike({"a": np.array([1, 2])})
    right = _DictLike({"b": np.array([1, 2])})
    assert cache.obj_eq(left, right) is False

    left = _DictLike({"a": np.array([1, 2])})
    right = _DictLike({"a": np.array([1, 2])})
    assert cache.obj_eq(left, right) is True


def test_parameter_docstring_trim():
    assert _DocParam.doc.__doc__.startswith("**Parameter**: Doc with leading")


def test_parameter_requires_dict_for_params():
    obj = _CacheBase()

    with pytest.raises(ValueError, match="opts_params must be a dictionary"):
        obj.opts_params = 3


def test_parameter_dict_update():
    obj = _CacheBase()

    with pytest.warns(UserWarning, match="setting opts_params"):
        obj.opts_params = {"b": 2}

    assert obj.opts_params == {"a": 1, "b": 2}


def test_parameter_validate_warning():
    obj = _CacheBase()

    with pytest.warns(UserWarning, match="You are setting a directly"):
        obj.a = 2

    assert obj.validate_calls == 1


def test_parameter_switch_reindexes():
    obj = _CacheBase()
    assert obj.q == 1

    recalc = getattr(obj, hidden_loc(obj, "recalc"))
    assert "q" in recalc

    with pytest.warns(UserWarning, match="setting flag"):
        obj.flag = True

    recalc = getattr(obj, hidden_loc(obj, "recalc"))
    assert "q" not in recalc
    assert obj.q == 2


def test_parameter_switch_flipped_twice_before_recompute():
    """Flipping a switch back before its dependents are recomputed is silent.

    Regression: the switch used to delete its dependents' cache entries but leave them
    in its own list of dependents, so the second flip tried to delete them again and
    warned "q not found in recalc cache". Framework.update() does exactly this when it
    rolls back a switch after failed validation.
    """
    obj = _CacheBase()
    assert obj.qchild == 2
    obj._validate = False

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj.flag = True
        obj.flag = False

    assert obj.q == 1
    assert obj.qchild == 2
    obj.flag = True
    assert obj.q == 2
    assert obj.qchild == 3


def test_parameter_recalc_updates():
    obj = _CacheBase()
    _ = obj.q

    recalc = getattr(obj, hidden_loc(obj, "recalc"))
    assert recalc["q"] is False

    obj._validate = False
    obj.a = 5

    assert recalc["q"] is True


def test_cached_quantity_del_warnings():
    obj = _CacheBase()
    _ = obj.q

    recalc = getattr(obj, hidden_loc(obj, "recalc"))
    recalc_prpa = getattr(obj, hidden_loc(obj, "recalc_prop_par"))
    del recalc["q"]
    del recalc_prpa["q"]

    with pytest.warns(UserWarning) as record:
        del obj.q

    assert len(record) == 2


def test_cached_quantity_del_without_value():
    obj = _CacheBase()

    with pytest.warns(UserWarning) as record:
        del obj.q

    assert len(record) == 2


def test_cached_quantity_keyerror_missing_prpa():
    obj = _CacheBase()
    recalc = getattr(obj, hidden_loc(obj, "recalc"))
    _ = obj.q
    activeq = getattr(obj, hidden_loc(obj, "active_q"))
    activeq.add("qchild")
    recalc["q"] = True

    with pytest.raises(KeyError, match="couldn't find qchild"):
        _ = obj.q


def test_subframework_copy_and_recalc():
    obj = _Parent()

    _ = obj.sub
    _ = obj.sub

    value = obj.q
    assert value == 6
    assert obj._counter == 1

    child = obj.sub
    child_recalc = getattr(child, hidden_loc(child, "recalc"))
    child_activeq = getattr(child, hidden_loc(child, "active_q"))
    assert ":q" not in child_activeq
    child_recalc[":q"] = True

    _ = obj.q
    assert obj._counter == 2

    child_papr = getattr(child, hidden_loc(child, "recalc_par_prop"))
    assert ":q" in child_papr["a"]


def test_subframework_delete_without_instance():
    obj = _Parent()

    del obj.sub


def test_failed_cached_quantity_cleans_subframework_bookkeeping():
    obj = _FailingParent()
    child = obj.sub
    _ = child.child_q

    initial_child_recalc = dict(getattr(child, hidden_loc(child, "recalc")))
    initial_child_prpa = dict(getattr(child, hidden_loc(child, "recalc_prop_par")))
    initial_child_papr = {
        key: value.copy()
        for key, value in getattr(child, hidden_loc(child, "recalc_par_prop")).items()
    }

    with pytest.raises(ValueError, match="boom"):
        obj.q_fail

    assert getattr(obj, hidden_loc(obj, "active_q")) == set()
    assert "q_fail" not in getattr(obj, hidden_loc(obj, "recalc"))
    assert "q_fail" not in getattr(obj, hidden_loc(obj, "recalc_prop_par"))

    assert getattr(child, hidden_loc(child, "recalc")) == initial_child_recalc
    assert getattr(child, hidden_loc(child, "recalc_prop_par")) == initial_child_prpa
    assert getattr(child, hidden_loc(child, "recalc_par_prop")) == initial_child_papr
    assert getattr(child, hidden_loc(child, "active_q")) == set()


class _Branchy(Framework):
    """A quantity that reads ``b`` only when ``a`` is True."""

    def __init__(self, a: bool = False, b: int = 1, c: int = 10):
        self._validate = False
        self.calls = 0
        self.a = a
        self.b = b
        self.c = c
        self._validate = True

    def validate(self):
        pass

    @parameter("param")
    def a(self, val):
        return val

    @parameter("param")
    def b(self, val):
        return val

    @parameter("param")
    def c(self, val):
        return val

    @cached_quantity
    def q(self):
        self.calls += 1
        return self.b if self.a else 0

    @cached_quantity
    def parent(self):
        return self.q + self.c


class _BranchySupered(_Branchy):
    @cached_quantity
    def q(self):
        return 100 + super().q


def test_new_branch_dependencies_indexed_on_recompute():
    """Parameters first read on a recompute must still invalidate the quantity."""
    obj = _Branchy(a=False, b=1)
    assert obj.q == 0
    assert obj.get_dependencies("q") == {"a"}

    obj.update(a=True)
    assert obj.q == 1
    assert obj.get_dependencies("q") == {"a", "b"}

    obj.update(b=2)
    assert obj.q == 2
    assert obj.calls == 3


def test_stale_dependencies_dropped_on_recompute():
    """Dependencies of a branch no longer taken are dropped from the index."""
    obj = _Branchy(a=True, b=1)
    assert obj.q == 1
    obj.update(a=False)
    assert obj.q == 0
    assert obj.get_dependencies("q") == {"a"}

    calls = obj.calls
    obj.update(b=5)
    assert obj.q == 0
    assert obj.calls == calls


def test_new_branch_dependencies_reach_parents():
    """A parent recomputed alongside its child picks up the child's new dependencies."""
    obj = _Branchy(a=False, b=1, c=10)
    assert obj.parent == 10

    obj.update(a=True)
    assert obj.parent == 11
    assert {"a", "b", "c"} <= obj.get_dependencies("parent")

    obj.update(b=2)
    assert obj.parent == 12


def test_new_branch_dependencies_indexed_when_supered():
    """An overridden quantity calling ``super()`` is re-indexed on recompute too."""
    obj = _BranchySupered(a=False, b=1)
    assert obj.q == 100

    obj.update(a=True)
    assert obj.q == 101
    obj.update(b=2)
    assert obj.q == 102
    assert getattr(obj, hidden_loc(obj, "active_q")) == set()


def test_failed_recompute_leaves_clean_index():
    """An exception during a recompute leaves no partial index, and the next access works."""

    class _Boom(_Branchy):
        @cached_quantity
        def q(self):
            if self.a and self.b < 0:
                raise ValueError("boom")
            return self.b if self.a else 0

    obj = _Boom(a=False, b=1)
    assert obj.q == 0
    obj.update(a=True, b=-1)
    with pytest.raises(ValueError, match="boom"):
        _ = obj.q

    assert getattr(obj, hidden_loc(obj, "active_q")) == set()
    assert "q" not in getattr(obj, hidden_loc(obj, "recalc"))
    assert "q" not in getattr(obj, hidden_loc(obj, "recalc_prop_par"))

    obj.update(b=3)
    assert obj.q == 3
    obj.update(b=4)
    assert obj.q == 4


class _BranchyChild:
    def __init__(self):
        self._validate = False
        self.x = 1

    @parameter("param")
    def x(self, val):
        return val


class _BranchyParent:
    def __init__(self):
        self._validate = False
        self.a = False

    @parameter("param")
    def a(self, val):
        return val

    @subframework
    def sub(self):
        return _BranchyChild()

    @cached_quantity
    def q(self):
        return self.sub.x if self.a else 0


def test_new_branch_subframework_dependencies_indexed_on_recompute():
    """Sub-framework parameters first read on a recompute must invalidate the quantity."""
    obj = _BranchyParent()
    assert obj.q == 0

    obj.a = True
    assert obj.q == 1

    obj.sub.x = 2
    assert obj.q == 2
    assert getattr(obj.sub, hidden_loc(obj.sub, "active_q")) == set()


class _ChainedParent(_Parent):
    @cached_quantity
    def outer(self):
        return 10 * self.q


@pytest.mark.parametrize("first", ["q", "outer"])
def test_subframework_dependency_inherited_through_cached_quantity(first: str):
    """A quantity reaching a sub-framework only through a cached quantity must go stale."""
    obj = _ChainedParent()
    getattr(obj, first)  # with "q", ``outer`` reaches ``sub`` only via the cached ``q``
    assert obj.outer == 60

    obj.sub.a = 5
    assert obj.outer == 90
    assert obj.q == 9

    obj.sub.a = 1
    assert obj.outer == 50
    assert getattr(obj.sub, hidden_loc(obj.sub, "active_q")) == set()

    obj.p = 4
    assert obj.outer == 60


class _Leaf(Framework):
    def __init__(self, a: int = 1, flag: bool = False):
        self._validate = False
        self.a = a
        self.flag = flag
        self._validate = True

    def validate(self):
        pass

    @parameter("param")
    def a(self, val):
        return val

    @parameter("switch")
    def flag(self, val):
        return val

    @cached_quantity
    def lq(self):
        return self.a * (100 if self.flag else 1)


class _Mid(Framework):
    def __init__(self, m: int = 0):
        self._validate = False
        self.m = m
        self._validate = True

    def validate(self):
        pass

    @parameter("param")
    def m(self, val):
        return val

    @subframework
    def leaf(self):
        return _Leaf()

    @cached_quantity
    def mq(self):
        return self.m + self.leaf.lq


class _Top(Framework):
    def __init__(self, t: int = 0):
        self._validate = False
        self.t = t
        self._validate = True

    def validate(self):
        pass

    @parameter("param")
    def t(self, val):
        return val

    @subframework
    def mid(self):
        return _Mid()

    @cached_quantity
    def q(self):
        return self.t + self.mid.mq

    @cached_quantity
    def outer(self):
        return 10 * self.q


def _top_values(obj: _Top) -> tuple:
    return obj.outer, obj.q, obj.mid.mq, obj.mid.leaf.lq


_TOP_UPDATES = {
    "t": ({"t": 7}, lambda obj: setattr(obj, "t", 7)),
    "m": ({"mid_params": {"m": 3}}, lambda obj: setattr(obj.mid, "m", 3)),
    "a": ({"mid_params": {"leaf_params": {"a": 2}}}, lambda obj: setattr(obj.mid.leaf, "a", 2)),
    "flag": (
        {"mid_params": {"leaf_params": {"flag": True}}},
        lambda obj: setattr(obj.mid.leaf, "flag", True),
    ),
}


@pytest.mark.parametrize("first", ["outer", "q", "mid.mq", "mid.leaf.lq"])
@pytest.mark.parametrize("param", list(_TOP_UPDATES))
@pytest.mark.parametrize("via", ["update", "direct"])
def test_nested_subframework_update_matrix(first: str, param: str, via: str):
    """Every access order and update route returns fresh values, at any nesting depth."""
    kwargs, set_directly = _TOP_UPDATES[param]

    expected = _Top()
    expected.update(**kwargs)
    expected = _top_values(expected)

    obj = _Top()
    obj_attr = obj
    for attr in first.split("."):
        obj_attr = getattr(obj_attr, attr)
    _top_values(obj)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # setting a parameter directly
        if via == "update":
            obj.update(**kwargs)
        else:
            set_directly(obj)

    assert _top_values(obj) == expected
    for fmwork in (obj, obj.mid, obj.mid.leaf):
        assert getattr(fmwork, hidden_loc(fmwork, "active_q")) == set()

    # Updating back must invalidate again (the index is rebuilt after a recompute).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        obj.update(t=0, mid_params={"m": 0, "leaf_params": {"a": 1, "flag": False}})
    assert _top_values(obj) == _top_values(_Top())
