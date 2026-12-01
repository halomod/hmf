"""
Defines caching and parameter decorators for property management.

This module defines two decorators, based on the code from
http://forrst.com/posts/Yet_another_caching_property_decorator_for_Pytho-PBy.
They are both designed to cache class properties, but have the added
functionality of being automatically updated when a parent property is
updated.
"""

import warnings
from collections.abc import Iterator
from contextlib import suppress
from functools import update_wrapper

from numpy import array_equal


def hidden_loc(obj, name):
    """
    Generate the location of a hidden attribute.

    Importantly deals with attributes beginning with an underscore.
    """
    return ("_" + obj.__class__.__name__ + "__" + name).replace("___", "__")


def _nested_subframeworks(obj: object, prefix: str = ":") -> Iterator[tuple[object, str]]:
    """Yield every sub-framework below ``obj`` with the key prefix of its level.

    A sub-framework indexes a quantity ``q`` of the framework holding it under ``":q"``;
    one nested inside that sub-framework indexes it under ``"::q"``, and so on.
    """
    for name in list(getattr(obj, hidden_loc(obj, "subframeworks"), set())):
        try:
            fmwork = getattr(obj, hidden_loc(obj, name))
        except AttributeError:  # deleted, and not created again since
            continue
        yield fmwork, prefix
        yield from _nested_subframeworks(fmwork, prefix + ":")


def _clear_quantity_index(self: object, name: str) -> None:
    """Remove a cached quantity's value and dependency bookkeeping.

    Used both to roll back partial bookkeeping left by a failed evaluation, and to clear
    a stale quantity's index before it is recomputed and re-indexed.
    """
    prop = hidden_loc(self, name)
    recalc = getattr(self, hidden_loc(self, "recalc"))
    recalc_prpa = getattr(self, hidden_loc(self, "recalc_prop_par"))
    activeq = getattr(self, hidden_loc(self, "active_q"))
    recalc_papr = getattr(self, hidden_loc(self, "recalc_par_prop"))

    activeq.discard(name)
    recalc.pop(name, None)
    recalc_prpa.pop(name, None)

    for quantities in recalc_papr.values():
        quantities.discard(name)

    with suppress(AttributeError):
        delattr(self, prop)

    for subframework, prefix in _nested_subframeworks(self):
        sub_recalc = getattr(subframework, hidden_loc(subframework, "recalc"))
        sub_recalc_prpa = getattr(subframework, hidden_loc(subframework, "recalc_prop_par"))
        sub_activeq = getattr(subframework, hidden_loc(subframework, "active_q"))
        sub_recalc_papr = getattr(subframework, hidden_loc(subframework, "recalc_par_prop"))

        sub_name = prefix + name
        sub_activeq.discard(sub_name)
        sub_recalc.pop(sub_name, None)
        sub_recalc_prpa.pop(sub_name, None)

        for quantities in sub_recalc_papr.values():
            quantities.discard(sub_name)


def _finalize_quantity_index(self: object, name: str, supered: bool) -> None:
    """Persist dependency bookkeeping for a successfully evaluated cached quantity."""
    recalc = getattr(self, hidden_loc(self, "recalc"))
    recalc_prpa = getattr(self, hidden_loc(self, "recalc_prop_par"))
    activeq = getattr(self, hidden_loc(self, "active_q"))
    recalc_papr = getattr(self, hidden_loc(self, "recalc_par_prop"))

    for par in recalc_prpa[name]:
        recalc_papr[par].add(name)

    if not supered:
        recalc_prpa[name] = set(recalc_prpa[name])
        activeq.remove(name)

    recalc[name] = False

    for subframework, prefix in _nested_subframeworks(self):
        sub_recalc_prpa = getattr(subframework, hidden_loc(subframework, "recalc_prop_par"))
        sub_recalc_papr = getattr(subframework, hidden_loc(subframework, "recalc_par_prop"))
        sub_activeq = getattr(subframework, hidden_loc(subframework, "active_q"))

        sub_name = prefix + name
        if sub_name in sub_recalc_prpa:
            for par in sub_recalc_prpa[sub_name]:
                sub_recalc_papr[par].add(sub_name)

        if sub_name in sub_activeq:
            sub_activeq.remove(sub_name)


def _inherit_subframework_index(self: object, name: str, activeq: set) -> None:
    """Register active quantities as depending on the sub-framework parameters of ``name``.

    This covers sub-frameworks at every nesting level below ``self``.
    """
    for subframework, prefix in _nested_subframeworks(self):
        sub_recalc_prpa = getattr(subframework, hidden_loc(subframework, "recalc_prop_par"))
        if prefix + name not in sub_recalc_prpa:
            continue

        sub_recalc = getattr(subframework, hidden_loc(subframework, "recalc"))
        sub_activeq = getattr(subframework, hidden_loc(subframework, "active_q"))
        for pr in activeq:
            sub_activeq.add(prefix + pr)
            sub_recalc_prpa.setdefault(prefix + pr, set()).update(sub_recalc_prpa[prefix + name])
            sub_recalc[prefix + pr] = False


def cached_quantity(f):
    """
    A robust property caching decorator.

    This decorator is intended for use with the complementary `parameter` decorator.
    It caches the decorated quantity, contingent on the parameters it depends on.
    When those parameters are modified, a further call to the quantity will result
    in a recalculation.

    Examples
    --------
    >>>   class CachedClass:
    >>>      @parameter
    >>>      def a_param(self,val):
    >>>         return val
    >>>
    >>>      @cached_quantity
    >>>      def a_quantity(self):
    >>>         return 2*self.a_param
    >>>
    >>>      @cached_quantity
    >>>      def a_child_quantity(self):
    >>>         return self.a_quantity**3

    This code will calculate ``a_child_quantity`` on the first call, but return the cached
    value on all subsequent calls. If `a_param` is modified, the
    calculation of either `a_quantity` and `a_child_quantity` will be re-performed when requested.
    """
    name = f.__name__

    def _get_property(self):
        # Location of the property to be accessed
        prop = hidden_loc(self, name)

        # Locations of indexes [they are set up in the parameter decorator]
        _recalc = hidden_loc(self, "recalc")
        _recalc_prpa = hidden_loc(self, "recalc_prop_par")
        _activeq = hidden_loc(self, "active_q")

        # actual objects
        recalc = getattr(self, _recalc)
        recalc_prpa = getattr(self, _recalc_prpa)
        activeq = getattr(self, _activeq)

        # First, if this property has already been indexed,
        # we must ensure all dependent parameters are copied into active indexes,
        # otherwise they will be lost to their parents.
        if name in recalc:
            for pr in activeq:
                try:
                    recalc_prpa[pr].update(recalc_prpa[name])
                except KeyError as e:
                    raise KeyError(
                        f"When getting {name}, couldn't find {pr} in recalc_prpa. "
                        f"Had {list(recalc_prpa.keys())}."
                    ) from e

            # check all quantities for dependence on subframeworks (at any nesting level)
            # and update their entries
            for s, prefix in _nested_subframeworks(self):
                sub_recalc = getattr(s, hidden_loc(s, "recalc"))
                if sub_recalc.get(prefix + name, False):
                    recalc[name] = True
                    sub_recalc[prefix + name] = False

        # If this property already in recalc and doesn't need updating, just return.
        if not recalc.get(name, True):
            # Active quantities reading this one also depend on its sub-frameworks,
            # even though they never access those sub-frameworks themselves.
            _inherit_subframework_index(self, name, activeq)
            return getattr(self, prop)

        # Otherwise, if it's indexed but stale, drop its old index so that its
        # dependencies are re-discovered from scratch below, exactly as on first
        # evaluation: a recompute may take a different code branch and read different
        # parameters. If it's already active, the method has been supered, and the
        # outermost call has already cleared the index.
        if name in recalc and name not in activeq:
            _clear_quantity_index(self, name)

        # Otherwise, we need to create its index for caching.
        # if name is already there, can only be because the method has been supered.
        supered = name in activeq
        if not supered:
            recalc_prpa[name] = set()  # Empty set to which parameter names will be added
            activeq.add(name)

        try:
            # Go ahead and calculate the value -- each parameter accessed will add itself
            # to the index. If this fails, rollback the partial bookkeeping so the object
            # remains in the same state as before the failed access.
            value = f(self)
            setattr(self, prop, value)
            _finalize_quantity_index(self, name, supered)
            return value
        except Exception:
            if not supered:
                _clear_quantity_index(self, name)
            raise

    update_wrapper(_get_property, f)
    # Lets Framework introspect its quantities without instantiating it.
    _get_property._is_cached_quantity = True

    def _del_property(self):
        # Locations of indexes
        recalc = hidden_loc(self, "recalc")
        recalc_prpa = hidden_loc(self, "recalc_prop_par")

        # Delete the property AND its recalc dicts
        try:
            prop = hidden_loc(self, name)
            delattr(self, prop)
        except AttributeError:
            pass

        try:
            del getattr(self, recalc)[name]
        except KeyError:
            warnings.warn(f"{name} not found in recalc cache.", stacklevel=2)

        try:
            del getattr(self, recalc_prpa)[name]
        except KeyError:
            warnings.warn(f"{name} not found in recalc_prop_par cache", stacklevel=2)

    return property(_get_property, None, _del_property)


def obj_eq(ob1, ob2):
    """Test equality of objects that is numpy-aware."""
    try:
        return bool(ob1 == ob2)
    except ValueError:
        # Could be a numpy array.
        try:
            return array_equal(ob1, ob2)
        except ValueError:
            if ob1.keys() != ob2.keys():
                return False
            return all(array_equal(ob1[key], ob2[key]) for key in ob1)


def parameter(kind):
    """
    A decorator which indicates a parameter of a calculation.

    This decorator is intended for use with the complementary `cached_quantity` decorator.
    It provides the mechanisms by which the quantities are re-calculated intelligently.
    Parameters should be set by the `__init__` call in any class, so that they are set before any
    dependent quantity is accessed.

    Parameters
    ----------
    kind : str
        Either "param", "option", "model", "switch" or "res". Changes the behaviour of the
        parameter. "param", "option", "model" and "res" all behave the same currently,
        while when a "switch" is modified, all dependent quantities have their dependencies
        re-indexed.

    Examples
    --------
    >>>   class CachedClass(object):
    >>>      @parameter
    >>>      def a_param(self,val):
    >>>         return val
    >>>
    >>>      @cached_quantity
    >>>      def a_quantity(self):
    >>>         return 2*self.a_param
    >>>
    >>>      @cached_quantity
    >>>      def a_child_quantity(self):
    >>>         return self.a_quantity**3

    This code will calculate ``a_child_quantity`` on the first call, but return the cached
    value on all subsequent calls. If `a_param` is modified, the
    calculation of either `a_quantity` and `a_child_quantity` will be re-performed when requested.
    """

    def param(f):
        name = f.__name__

        def _set_property(self, val):
            prop = hidden_loc(self, name)

            # The following does any complex setting that is written into the code
            val = f(self, val)

            # Here put any custom code that should be run, dependent on the type of parameter
            if name.endswith("_params") and not isinstance(val, dict) and val is not None:
                raise ValueError(f"{name} must be a dictionary")

            # Locations of indexes
            recalc = hidden_loc(self, "recalc")
            activeq = hidden_loc(self, "active_q")
            recalc_papr = hidden_loc(self, "recalc_par_prop")
            recalc_prpa = hidden_loc(self, "recalc_prop_par")

            try:
                # If the property has already been set, we can grab its old value
                old_val = _get_property(self)
                doset = False
            except AttributeError:
                # Otherwise, it has no old value.
                old_val = None
                doset = True

                # It's not been set before, so add it to our list of parameters
                try:
                    # Only works if something has been set before
                    getattr(self, recalc_papr)[name] = set()

                except AttributeError:
                    # Given that *at least one* parameter must be set before properties
                    # are calculated, we can define the original empty indexes here.
                    setattr(self, recalc, {})
                    setattr(self, activeq, set())
                    setattr(self, recalc_prpa, {})
                    setattr(self, recalc_papr, {name: set()})

            # Non-empty dicts are merged into an existing stored dict, so compare the
            # *merged* result against the old value: a partial dict that changes
            # nothing must not invalidate dependents. An empty dict clears.
            if isinstance(val, dict) and isinstance(old_val, dict) and val:
                new_val = {**old_val, **val}
            elif isinstance(val, dict):
                new_val = dict(val)
            else:
                new_val = val

            # If either the new value is different from the old, or we never set it before
            if not obj_eq(new_val, old_val) or doset:
                setattr(self, prop, new_val)

                # Make sure children are updated
                if kind != "switch" or doset:
                    # Normal parameters just update dependencies
                    for pr in getattr(self, recalc_papr)[name]:
                        getattr(self, recalc)[pr] = True
                else:
                    # Switches mean that dependencies could depend on new parameters,
                    # so need to re-index. Clear the whole index (including this
                    # parameter's own list of dependents), so that flipping the switch
                    # again before they are recomputed doesn't try to delete them twice.
                    # Entries of a parent framework's quantities (":"-prefixed) are
                    # only marked stale: the parent clears and re-indexes them when it
                    # recomputes the quantity.
                    for pr in list(getattr(self, recalc_papr)[name]):
                        if pr.startswith(":"):
                            getattr(self, recalc)[pr] = True
                        else:
                            _clear_quantity_index(self, pr)

                if not doset and self._validate:
                    warnings.warn(
                        f"You are setting {name} directly. This is not recommended, "
                        f"as validation is required on every change. Please use the update "
                        f"method instead.Setting directly will become an error in v4.",
                        stacklevel=2,
                    )

                    self.validate()

        update_wrapper(_set_property, f)

        def _get_property(self):
            prop = hidden_loc(self, name)
            activeq = getattr(self, hidden_loc(self, "active_q"))
            prpa = getattr(self, hidden_loc(self, "recalc_prop_par"))

            # Add parameter to any active quantity
            for pr in activeq:
                prpa[pr].add(name)

            return getattr(self, prop)

        # Here we set the documentation
        doc = (f.__doc__ or "").strip()
        doc = doc.removeprefix("\n")

        # Lets Framework introspect its parameters without instantiating it.
        _get_property._is_parameter = True

        return property(_get_property, _set_property, None, "**Parameter**: " + doc)

    return param


def subframework(f):
    """Define a decorator that creates quantities that are essentially a sub-framework."""
    name = f.__name__

    def _get_property(self):
        # Location of the property to be accessed
        prop = hidden_loc(self, name)

        # Locations of indexes [they are set up in the parameter decorator]
        activeq = getattr(self, hidden_loc(self, "active_q"))

        def copy_index(fmwork):
            # Every time it's gotten, we update the overall papr and prpa dicts with the
            # relevant sub-items
            fmwork_activeq = getattr(fmwork, hidden_loc(fmwork, "active_q"))
            fmwork_prpa = getattr(fmwork, hidden_loc(fmwork, "recalc_prop_par"))
            fmwork_recalc = getattr(fmwork, hidden_loc(fmwork, "recalc"))

            # Copy all open properties of top-level, into framework prpa.
            # This only runs the first time a property is accessed, since after that,
            # prpa is not populated.
            for k in activeq:
                fmwork_activeq.add(":" + k)
                if ":" + k not in fmwork_prpa:
                    fmwork_prpa[":" + k] = set()
                fmwork_recalc[":" + k] = False

        try:
            fmwork = getattr(self, prop)
            copy_index(fmwork)
            return fmwork

        except AttributeError:
            value = f(self)
            setattr(self, prop, value)
            cls = getattr(self, prop)

            copy_index(cls)

            try:
                getattr(self, hidden_loc(self, "subframeworks")).add(name)
            except AttributeError:
                setattr(self, hidden_loc(self, "subframeworks"), {name})

            return value

    update_wrapper(_get_property, f)
    # Lets Framework.get_acknowledgments find sub-frameworks.
    _get_property._is_subframework = True

    def _del_property(self):
        try:
            prop = hidden_loc(self, name)
            delattr(self, prop)
        except AttributeError:
            pass

    return property(_get_property, None, _del_property)
