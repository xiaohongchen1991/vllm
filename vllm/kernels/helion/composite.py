# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composite Helion kernels: multiple `@helion.kernel` children tuned as one.

A composite kernel is defined by a *body* -- a plain function whose first
parameter is `run` followed by the composite's full argument list -- that
calls child helion kernels through `run(child, *args)`. `run` is the
framework's single interception point:

* **Binding** (`CompositeKernel.bind`): the body executes once with root
  tunables at their defaults; each `run` records the call site, binds the
  child (`child.bind(args)`), and executes it at the child's default config
  so intermediates propagate to later sites. The result is a
  `BoundCompositeKernel` holding the discovered sites.
* **Configured execution** (`CompositeKernel.configure`): the body executes
  with each site running its section of a joint config; sites bind lazily per
  actual arguments, so a config may drive the body down branches whose sites
  were never bound (e.g. a root tunable flipping a layout).

Root tunables (`run.tunable(name, fragment)`) are composite-level knobs
searched like any other dimension. Boolean root tunables may be structural
(they may select which child sites execute); the worst case is that the search
explores a section whose site is skipped under another root value, which is
harmless.

The joint config is `{"root": {...}, "children": {"<kernel>.<occurrence>":
{...}}}` -- one section per call site, named after the child kernel and its
occurrence index in body execution order (the same kernel may be called
multiple times with independently tuned configs).

`BoundCompositeKernel` implements helion's `_AutotunableKernel` protocol
(`config_spec`/`settings`/`env`/`configs`/`compile_config`), so
helion's own autotuners (e.g. `LFBOTreeSearch`) can drive the composite as
if it were a single kernel: every candidate is a complete joint config
measured by running the whole body end to end.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import signal
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any

import helion
import torch
from helion.autotuner import LFBOTreeSearch
from helion.autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from helion.autotuner.config_fragment import (
    BooleanFragment,
    ConfigSpecFragment,
    EnumFragment,
    PowerOfTwoFragment,
)
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile

try:
    # Helion routes backend-specific autotuner behaviour through these (no-op
    # defaults for the triton children); a helion predating them never reads
    # the attributes below, so the import is optional.
    from helion.autotuner.search_surface import BackendSearchSurface

    _HAS_SEARCH_SURFACE = True
except ImportError:  # pragma: no cover - older helion
    BackendSearchSurface = None  # type: ignore[assignment, misc]
    _HAS_SEARCH_SURFACE = False

from vllm.kernels.helion.inputs import CaseInputs, normalize_arg_sets
from vllm.logger import init_logger

logger = init_logger(__name__)

# Args of these positions are mutated by the body and get per-candidate clones
# in accuracy checks (mirrors helion's mutates_args semantics).
JointConfig = Mapping[str, Any]

# Codegen-shape tunables: knobs that multiply the number of distinct compiled
# kernels without changing the algorithm. Every stage but the final one pins
# them; the final stage frees them and tunes them against the block sizes,
# warps, stages and split-K chosen by the stages before it. ``None`` pins a key
# to each site's ConfigSpec default; a literal is used as-is, broadcast to that
# site's arity when the default is a list.
_STAGE_PINS: dict[str, Any] = {
    # Plain pointer indexing / no eviction hints: descriptor codegen compiles
    # far more slowly and was never the winning choice across shapes.
    "indexing": "pointer",
    "load_eviction_policies": "",
    "range_unroll_factors": None,
    "range_num_stages": None,
    "range_multi_buffers": None,
    "range_flattens": None,
    "range_warp_specializes": None,
    "atomic_indexing": None,
    "host_tensor_descriptors": None,
}


def _resolved_stage_pins(
    section: Mapping[str, Any], *, follow_section: bool = False
) -> dict[str, Any]:
    """`_STAGE_PINS` resolved against one site's config section.

    Only keys the site actually has are returned: `None` entries take the
    section's value, literals are broadcast to the arity of a list value.
    `follow_section` keeps the section's own choice for the literal entries
    too, i.e. it pins a seeded run's indexing and eviction hints to the config
    it started from rather than to the pointer defaults the search prefers.
    """
    pinned: dict[str, Any] = {}
    for key, value in _STAGE_PINS.items():
        if key not in section:
            continue
        default_value = section[key]
        resolved = default_value if value is None or follow_section else value
        if isinstance(default_value, list) and not isinstance(resolved, list):
            resolved = [resolved] * len(default_value)
        pinned[key] = resolved
    return pinned


PIN = "pin"
FREE = "free"

# Settings the composite's stage driver owns; a stage's autotune kwargs may
# not override them.
_COMPOSITE_MANAGED_AUTOTUNE_KEYS = frozenset(
    {
        "autotune_config_overrides",
        "autotune_ignore_errors",
        "autotune_precompile",
        "autotune_seed_configs",
        # A stage flag rather than a search setting: read by the stage driver.
        "free_codegen_pins",
    }
)


def _parse_stage(
    stage: Sequence[Any],
) -> tuple[str, tuple[str, ...], dict[str, Any]]:
    """`(action, *selectors[, autotune_kwargs])` -> parsed stage."""
    stage = tuple(stage)
    if not stage or not isinstance(stage[0], str):
        raise ValueError(
            f"A stage is (action, *selectors[, autotune_kwargs]), got {stage!r}; "
            f"actions are {PIN!r} and {FREE!r}."
        )
    action = stage[0]
    if action not in (PIN, FREE):
        raise ValueError(f"Unknown stage action {action!r}; use {PIN!r} or {FREE!r}.")
    body = stage[1:]
    autotune_kwargs: dict[str, Any] = {}
    if body and isinstance(body[-1], Mapping):
        autotune_kwargs = dict(body[-1])
        body = body[:-1]
    selectors = tuple(body)
    if not selectors:
        raise ValueError(f"Stage {stage!r} names no tunables.")
    return action, selectors, autotune_kwargs


class CompositeStagePlan:
    """Ordered stages that pin or free parts of a composite's search space.

    A selector is `"root"` (the root tunables), one root tunable on its own as
    `"root.<name>"`, or a site name (`<child kernel>.<call index>`, in body call
    order). Each stage states one action and the tunables it applies to; every
    tunable it does not name takes the opposite action, so a stage is a complete
    partition of the space:

    * `(FREE, ...)` searches the named tunables and pins the rest.
    * `(PIN, ...)` pins the named tunables and searches the rest.

    Naming `"root"` covers the whole root group; naming `root.<name>` covers
    just those tunables, so a stage can search one layout knob together with one
    site while the rest of the root stays at its known values::

        CompositeStagePlan(
            (FREE, "root.swap_ab_1", "root.split_k_1", "moe_block_mm.0"),
        )

    Pinned tunables are frozen at their latest known values -- ConfigSpec
    defaults before the group has been tuned, the stage winner afterwards --
    and free sites keep their codegen-shape keys (`_STAGE_PINS`) pinned, so a
    stage's compiled-kernel count stays proportional to the dimensions it
    explores.

    The stages run in order, each a full autotune pass, and the run ends with
    an implied final stage that frees only `_STAGE_PINS` for every site with
    everything else pinned at the last winner. Pass `final_stage=False` to
    drop that implied stage; the declared stages then free the codegen shape of
    the sites they name (see `free_codegen_pins`).

    A stage may carry an optional trailing mapping of autotune overrides::

        (
            FREE,
            "root",
            "moe_block_mm.0",
            {"autotune_effort": "quick", "initial_population": 40},
        )

    Keys are any `helion.Settings` field (`autotune_effort`,
    `autotune_initial_population_strategy`, ...) or any `LFBOTreeSearch`
    constructor parameter (`initial_population`, `copies`,
    `min_improvement_delta`, ...), plus the composite's own
    `free_codegen_pins`: with it a stage also frees `_STAGE_PINS` (indexing,
    eviction hints, `range_*`, ...) for the sites it names, so one stage can
    retune a site whole. `final_stage_kwargs` does the same for the implied
    final stage.

    Example -- tune the layout against the default structure, then the
    structure and root against that layout::

        CompositeStagePlan(
            (FREE, "moe_route.0", "moe_silu_and_mul_per_block_quant.0"),
            (FREE, "root", "moe_block_mm.0", "moe_block_mm.1", "moe_route.0"),
        )

    An empty plan is the two-stage schedule: every tunable free with the
    codegen shape pinned, then the codegen shape free and everything else
    pinned.
    """

    def __init__(
        self,
        *stages: Sequence[Any],
        final_stage: bool = True,
        final_stage_kwargs: Mapping[str, Any] | None = None,
        seed_codegen_shape: bool = True,
        seed_root: bool = True,
        seed_search: bool = True,
        seed_all: bool = False,
        survey_root: bool = False,
    ):
        if not stages and not final_stage:
            raise ValueError("A plan needs at least one stage when final_stage=False")
        parsed = tuple(_parse_stage(stage) for stage in stages)
        self.stages: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
            (action, selectors) for action, selectors, _ in parsed
        )
        self.stage_autotune_kwargs: tuple[dict[str, Any], ...] = tuple(
            kwargs for _, _, kwargs in parsed
        )
        self.final_autotune_kwargs: dict[str, Any] = dict(final_stage_kwargs or {})
        self.final_stage = final_stage
        # When seeding from an existing config, whether the non-final stages hold
        # a free site's codegen shape (``_STAGE_PINS``: indexing, eviction hints,
        # range_* etc.) at the *seed's* values (True, the default -- the
        # block-size search is measured against the codegen the seed found good)
        # or at the kernel's *default* codegen (False -- the search starts from
        # the pointer/default shape and the implied final stage tunes the codegen
        # from there). Only consulted with ``final_stage=True`` and a seed; a
        # non-seeded run always pins the defaults.
        self.seed_codegen_shape = seed_codegen_shape
        # When seeding from an existing config, whether a stage that *pins* the
        # root group holds it at the seed's root tunables (True, the default) or
        # at the kernel's *default* root tunables (False). False lets a close
        # (non-exact) seed accelerate the per-site search while keeping a
        # ``(PIN, "root", ...)`` stage structural -- e.g. the default
        # ``fuse_moe_sum`` so that stage's free auxiliary kernels (moe_sum, ...)
        # are actually exercised instead of pinned to a seed that skips them. A
        # later stage that frees root still searches it from the default
        # baseline. The per-site sections keep seeding either way; only consulted
        # with a seed and a stage that pins root.
        self.seed_root = seed_root
        # When seeding from an existing config, whether that config is also
        # offered to the searches as a seed candidate (True, the default: it is
        # measured first and joins the initial population, like a user seed).
        # False keeps only its pinning role -- the groups a stage does not free
        # stay at the seed's values -- and builds every stage's population from
        # the effort profile alone, so re-tuning those groups starts from
        # scratch instead of being steered towards the existing config.
        self.seed_search = seed_search
        # When seeding from an existing config, whether the search starts from
        # that one config alone (False, the default) or from every config the
        # kernel's own config file holds for the platform, deduplicated (True).
        # The config the case routes to today stays the primary: it still
        # supplies the frozen values, the others only join the population.
        self.seed_all = seed_all
        # Whether binding also visits the other branch each root tunable can
        # take (a boolean flipped, an integer at 1 vs above it) and gives every
        # site the binding with the longest structure space, so the search can
        # reach the indexing / eviction entries only those branches have. Costs
        # one body pass per root tunable at bind time; see `_longest_sites`.
        self.survey_root = survey_root

    def autotune_kwargs(self, index: int) -> Mapping[str, Any]:
        """The per-stage autotune overrides carried by stage `index`."""
        return self.stage_autotune_kwargs[index]

    def stage_codegen_pins(self, index: int) -> tuple[bool, dict[str, Any]]:
        """Whether stage `index` also frees `_STAGE_PINS`, and its search kwargs.

        A stage frees the codegen shape of the sites it names with
        `{"free_codegen_pins": True}`; without that key the plan-wide default
        applies (`not final_stage`: with the implied final stage present, the
        declared stages hold the codegen shape back so the implied stage can
        tune it).
        """
        kwargs = dict(self.stage_autotune_kwargs[index])
        flag = kwargs.pop("free_codegen_pins", not self.final_stage)
        if not isinstance(flag, bool):
            raise ValueError(
                f"A stage's free_codegen_pins must be a bool, got {flag!r}"
            )
        return flag, kwargs

    def free_groups(self, index: int, groups: Sequence[str]) -> dict[str, bool]:
        """The stage's partition: which of `groups` it searches.

        Group-level only: the root entry is true when the stage names the whole
        `"root"` selector, so a stage that frees individual `root.<name>`
        tunables reads as pinning root here. `free_root_keys` is the authority
        on root.
        """
        action, selectors = self.stages[index]
        listed = set(selectors)
        free = action == FREE
        return {group: (group in listed) == free for group in groups}

    def free_root_keys(self, index: int, root_names: Sequence[str]) -> frozenset[str]:
        """The root tunables the stage searches.

        `"root"` covers the whole group; `root.<name>` covers the named
        tunables, and the unnamed ones take the stage's opposite action, like
        whole groups do. Names the bind does not have are dropped here and
        reported by `validate`.
        """
        action, selectors = self.stages[index]
        listed = set(selectors)
        names = set(root_names)
        if "root" in listed:
            named = names
        else:
            named = {
                selector.removeprefix("root.")
                for selector in selectors
                if selector.startswith("root.")
            } & names
        return frozenset(names - named if action == PIN else named)

    def validate(
        self, site_names: Sequence[str], root_names: Sequence[str] = ()
    ) -> None:
        """Warn about selectors this bind does not have.

        A named site may legitimately be absent -- the body only calls some
        sites under certain root values or input dtypes -- so this reports
        them instead of failing the run.
        """
        known = {"root", *site_names, *(f"root.{name}" for name in root_names)}
        for index, (_, selectors) in enumerate(self.stages, start=1):
            unknown = [name for name in selectors if name not in known]
            if unknown:
                logger.warning(
                    "Composite stage %d of %d names %s, which this bind does "
                    "not have (%s); ignoring.",
                    index,
                    len(self.stages),
                    unknown,
                    sorted(known),
                )

    def describe(self, index: int) -> str:
        """One-line summary of a stage, for the autotune log."""
        action, selectors = self.stages[index]
        return f"{action} {', '.join(selectors)}"

    def __repr__(self) -> str:
        parts = []
        for (action, selectors), kwargs in zip(
            self.stages, self.stage_autotune_kwargs, strict=True
        ):
            text = f"{action} {', '.join(selectors)}"
            if kwargs:
                text += f" {kwargs!r}"
            parts.append(text)
        return (
            "CompositeStagePlan("
            + "; ".join(parts)
            + ("" if self.final_stage else ", final_stage=False")
            + ("" if self.seed_codegen_shape else ", seed_codegen_shape=False")
            + ("" if self.seed_root else ", seed_root=False")
            + ("" if self.seed_search else ", seed_search=False")
            + ("" if not self.seed_all else ", seed_all=True")
            + ("" if not self.survey_root else ", survey_root=True")
            + ")"
        )


class CompositeCompileTimeout(TimeoutError):
    """A candidate's compile (or first execution) outlived its deadline."""


@contextlib.contextmanager
def _compile_deadline(seconds: float | None) -> Iterator[None]:
    """Abort a candidate whose compile runs past `seconds`.

    helion enforces `autotune_compile_timeout` only in its killable
    subprocess worker, which a composite cannot use (its runners close over
    lazily bound child kernels). The same deadline is enforced in process with
    `SIGALRM`: the search runs with `autotune_ignore_errors`, so the raised
    `CompositeCompileTimeout` marks the candidate failed and the search moves
    on. Signals reach the main thread only, and a compiler wedged in a
    non-interruptible call cannot be stopped -- this bounds the common case
    (Python-side codegen, waiting on `ptxas`), it is not a hard kill.
    """
    if not seconds or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _fire(signum: int, frame: object) -> None:
        raise CompositeCompileTimeout(f"compile exceeded {seconds:g}s")

    previous = signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def is_composite_body(body: Callable) -> bool:
    """Whether `body` defines a composite kernel (first parameter `run`)."""
    params = list(inspect.signature(body).parameters)
    return bool(params) and params[0] == "run"


def body_signature(body: Callable) -> inspect.Signature:
    """The composite's outward signature: the body minus its `run` parameter."""
    sig = inspect.signature(body)
    params = [p for name, p in sig.parameters.items() if name != "run"]
    # Preserve the return annotation: torch's infer_schema requires one.
    return inspect.Signature(params, return_annotation=sig.return_annotation)


def _kernel_name(kernel: Any) -> str:
    return getattr(kernel, "name", None) or getattr(kernel, "__name__", "kernel")


def _joint_dict(config: JointConfig | helion.Config | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, helion.Config):
        return dict(config.config)
    return dict(config)


def _section_config(section: Any) -> helion.Config:
    if isinstance(section, helion.Config):
        return section
    return helion.Config.from_dict(section)


def _cfg_key(section: Any) -> str:
    """Deterministic cache key for a config section."""
    if isinstance(section, helion.Config):
        section = section.config
    return repr(sorted(section.items())) if isinstance(section, dict) else repr(section)


def _adapt_section(spec: Any, section: Any) -> helion.Config:
    """Fit a section proposed under another site's spec to `spec`.

    A section may reach a site that bound lazily under different arguments
    (e.g. a root tunable flipping the body to a layout with one more memory
    operation), so its structure-length lists (indexing, eviction policies,
    loop orders, ...) may not match this spec's. Pad with / truncate to the
    spec's own defaults, then normalize against the spec so genuinely invalid
    values still fail (the search skips such candidates).
    """
    values = section.config if isinstance(section, helion.Config) else dict(section)
    default = spec.default_config().config
    adapted: dict[str, Any] = {}
    for key, value in values.items():
        default_value = default.get(key)
        if (
            isinstance(value, list)
            and isinstance(default_value, list)
            and len(value) != len(default_value)
        ):
            if len(value) < len(default_value):
                value = [*value, *default_value[len(value) :]]
            else:
                value = value[: len(default_value)]
        adapted[key] = value
    return spec.normalized_config(helion.Config.from_dict(adapted))


def _fit_joint_config(
    bound: BoundCompositeKernel, config: Any
) -> tuple[helion.Config, tuple[str, ...]]:
    """`config` fitted to this binding: known keys, live sites, defaults filled.

    A pre-tuned config may carry root values or section keys the current body
    no longer defines (an older schema) and sections for sites this program does
    not call. Those are dropped rather than pinned into the search, where an
    unknown override would reach the child's config generation. A section the
    site's spec cannot adapt at all is dropped on its own and reported, so the
    remaining sites can still seed the run.

    Returns:
        The fitted joint config, and the names of the sections left out.

    """
    spec = bound.config_spec
    joint = _joint_dict(config)
    known_root = set(spec.default_config().config["root"])
    sections = joint.get("children", {})
    children: dict[str, Any] = {}
    dropped: list[str] = []
    for site in spec.sites:
        section = sections.get(site.name)
        if not isinstance(section, dict):
            continue
        space = CompositeKernel._site_space(site)
        furnished = {key: value for key, value in section.items() if key in space}
        try:
            children[site.name] = dict(_adapt_section(site.spec, furnished).config)
        except Exception as e:  # noqa: BLE001 - one bad section is not fatal
            dropped.append(site.name)
            logger.warning(
                "Dropping the pre-tuned config of site '%s': %s: %s",
                site.name,
                type(e).__name__,
                str(e).splitlines()[0][:200] if str(e) else "",
            )
    fitted = spec.normalized_config(
        {
            "root": {
                key: value
                for key, value in joint.get("root", {}).items()
                if key in known_root
            },
            "children": children,
        }
    )
    return fitted, tuple(dropped)


def _site_length(site: _Site) -> int:
    """How many structure-length entries the site's search space carries."""
    section = site.spec.default_config().config
    return sum(len(value) for value in section.values() if isinstance(value, list))


def _block_size_specs(spec: Any) -> list[Any]:
    """The child spec's block-size specs, in registration order."""
    return list(spec.block_sizes)


def _widen_block_sizes(
    spec: Any, branches: Sequence[Any]
) -> list[tuple[str, int, int]]:
    """Widen `spec`'s block-size ranges to the union over the root branches.

    A child kernel registers its tile bounds while the body traces it, so they
    are the bounds of whichever root branch that trace took (a packed default
    floors the M tile at `next_pow2(num_tokens)`, hiding the aligned branch's
    smaller tiles; a fused epilogue caps the N tile at `adjusted_N`). The search
    spec comes from the default branch, so values only another branch admits
    would never be proposed. Widening the search range is safe: every branch
    still normalizes a compiled candidate to its own bounds, and a value a branch
    does not admit is clamped there rather than rejected.

    Args:
        spec: The child site's spec to widen, mutated in place.
        branches: The other surveyed branches' specs for the same site.

    Returns:
        `(field, before, after)` for each range that grew.

    """
    changed: list[tuple[str, int, int]] = []
    chosen = _block_size_specs(spec)
    for other in branches:
        for index, theirs in enumerate(_block_size_specs(other)):
            if index >= len(chosen):
                continue
            mine = chosen[index]
            low = min(mine.min_size, theirs.min_size)
            high = max(mine.max_size, theirs.max_size)
            if low != mine.min_size:
                changed.append((f"block_sizes[{index}].min", mine.min_size, low))
                mine.min_size = low
                mine.autotuner_min = min(mine.autotuner_min, low)
            if high != mine.max_size:
                changed.append((f"block_sizes[{index}].max", mine.max_size, high))
                mine.max_size = high
    return changed


def _alternative_root_values(fragment: ConfigSpecFragment) -> list[Any]:
    """The other branch a root tunable can select, if it has one.

    Only the distinctions the traced body can act on matter: a boolean flips,
    and an integer switches between 1 and a value above it (`align_block_size`
    at 1 selects the dense layout, `split_k_*` at 1 the plain store). A value
    between two alternatives above 1 does not change the code a child compiles.
    """
    default = fragment.default()
    if isinstance(fragment, BooleanFragment):
        return [not default]
    if isinstance(fragment, PowerOfTwoFragment):
        low, high = int(fragment.low), int(fragment.high)
        if default == 1:
            return [2] if high >= 2 else []
        return [1] if low <= 1 else []
    if isinstance(fragment, EnumFragment):
        # A choice set may include a sentinel-style 0 (e.g. "one block per
        # expert"); bind one representative per other structural class (0, 1,
        # or anything above 1, which traces the same body).
        def klass(value: object) -> object:
            return value if value in (0, 1) else 2

        seen = {klass(default)}
        alternatives: list[Any] = []
        for choice in fragment.choices:
            group = klass(choice)
            if group in seen:
                continue
            seen.add(group)
            alternatives.append(choice)
        return alternatives
    return []


def _alternative_root_combos(
    fragments: Mapping[str, ConfigSpecFragment],
) -> list[dict[str, Any]]:
    """One combination per alternative root value, each flipping a single knob."""
    return [
        {name: value}
        for name, fragment in fragments.items()
        for value in _alternative_root_values(fragment)
    ]


def _joint_fingerprint(joint: Mapping[str, Any]) -> str:
    """A joint config's identity, so the same seed in two entries is used once."""
    root = repr(sorted(joint.get("root", {}).items()))
    children = repr(
        sorted(
            (name, repr(sorted(section.items())))
            for name, section in joint.get("children", {}).items()
        )
    )
    return f"{root}\n{children}"


def _stage_seeds(
    seed_configs: Sequence[helion.Config] | None,
    winner: helion.Config | None,
) -> helion.Config | list[helion.Config] | None:
    """A stage's seed configs: the previous winner, then the caller's seeds.

    The winner goes first so a population capped at fewer configs than the seed
    set (helion's `from_random` fills to `initial_population` in this order)
    keeps the best-known config and drops the tail of the file's instead.
    """
    seeds: list[helion.Config] = []
    for config in (*([winner] if winner is not None else []), *(seed_configs or ())):
        if config not in seeds:
            seeds.append(config)
    if not seeds:
        return None
    if len(seeds) == 1:
        return seeds[0]
    return seeds


class _Site:
    """One child-kernel call site discovered during binding."""

    def __init__(self, name: str, kernel: Any, bound: Any):
        self.name = name
        self.kernel = kernel
        self.bound = bound

    @property
    def spec(self) -> Any:
        return self.bound.config_spec


class _BindRun:
    """Bind-mode `run`: records sites and propagates at default configs.

    Also the root-tunable registration point: `tunable` registers the
    fragment on the composite (idempotently, for cross-execution type
    checking) and captures it on this bind -- root fragments may be
    shape-dependent (e.g. a block-size range derived from num_tokens), so the
    bound spec must see the fragments of *this* bind's shapes, not whichever
    shape first registered the name. The value for this bind is always the
    fragment default -- binding only ever sees the default root branch.
    """

    def __init__(
        self, composite: CompositeKernel, root_values: Mapping[str, Any] | None
    ):
        self._composite = composite
        self._root_values = dict(root_values or {})
        self._occurrences: dict[int, int] = {}
        self.sites: list[_Site] = []
        self.root_fragments: dict[str, ConfigSpecFragment] = {}

    def tunable(self, name: str, fragment: ConfigSpecFragment) -> Any:
        self._composite._register_root_tunable(name, fragment)
        self.root_fragments[name] = fragment
        return self._root_values.get(name, fragment.default())

    def __call__(self, child: Any, *child_args: Any) -> Any:
        if any(
            isinstance(a, torch.Tensor)
            and type(a).__module__.startswith("torch._subclasses.fake_tensor")
            for a in child_args
        ):
            raise NotImplementedError(
                "Composite kernel binding requires real tensors; run the body "
                "eagerly (config-key discovery only needs get_inputs())."
            )
        occurrence = self._occurrences.get(id(child), 0)
        self._occurrences[id(child)] = occurrence + 1
        name = f"{_kernel_name(child)}.{occurrence}"
        bound = child.bind(child_args)
        self.sites.append(_Site(name=name, kernel=child, bound=bound))
        # Propagate intermediates: execute the child at its default config.
        compiled = bound.compile_config(bound.config_spec.default_config())
        return compiled(*child_args)


class _ConfiguredRun:
    """Configured-mode `run`: runs each site on its section of a joint config.

    Sites bind lazily per actual arguments (helion caches binds by
    specialization), so the body may follow branches whose sites differ from --
    or were absent in -- the bind pass. Compiled sections are cached on the
    shared `compiled_cache` so repeated body executions reuse them.
    """

    def __init__(
        self,
        composite: CompositeKernel,
        joint: dict[str, Any],
        compiled_cache: dict[tuple[str, int, str], Callable],
    ):
        self._composite = composite
        self._root_values = joint.get("root", {})
        self._sections = joint.get("children", {})
        self._compiled_cache = compiled_cache
        self._occurrences: dict[int, int] = {}

    def tunable(self, name: str, fragment: ConfigSpecFragment) -> Any:
        self._composite._register_root_tunable(name, fragment)
        return self._root_values.get(name, fragment.default())

    def __call__(self, child: Any, *child_args: Any) -> Any:
        occurrence = self._occurrences.get(id(child), 0)
        self._occurrences[id(child)] = occurrence + 1
        name = f"{_kernel_name(child)}.{occurrence}"
        bound = child.bind(child_args)
        raw = self._sections.get(name)
        key = (name, id(bound), _cfg_key(raw))
        compiled = self._compiled_cache.get(key)
        if compiled is None:
            if raw is None:
                section = bound.config_spec.default_config()
            else:
                # The section was generated for the bind-pass site, which may
                # have a different structure than this (lazily bound) site.
                section = _adapt_section(bound.config_spec, raw)
            compiled = bound.compile_config(section)
            self._compiled_cache[key] = compiled
        return compiled(*child_args)


class _CompositeBackendProxy:
    """Backend facade for `CompositeConfigSpec`: delegates everything to a
    child backend except config viability, which validates per site section."""

    def __init__(self, child_backend: Any, sites: Sequence[_Site]):
        self._child_backend = child_backend
        self._sites = sites
        self.name = child_backend.name

    def __getattr__(self, name: str) -> Any:
        return getattr(self._child_backend, name)

    def autotune_config_is_viable(self, config_spec: Any, config: Any) -> bool:
        joint = _joint_dict(config)
        sections = joint.get("children", {})
        for site in self._sites:
            section = sections.get(site.name)
            if section is None:
                continue
            spec = site.spec
            if not spec.backend.autotune_config_is_viable(
                spec, _section_config(section)
            ):
                return False
        return True

    def should_deduplicate_generated_sources(self, config_spec: Any) -> bool:
        return False


class CompositeConfigSpec:
    """Flat search space of a composite: root tunables plus every site's
    child space, namespaced `root.<name>` / `children.<site>.<name>`."""

    def __init__(
        self, root_fragments: Mapping[str, ConfigSpecFragment], sites: Sequence[_Site]
    ):
        self._root = dict(root_fragments)
        self._sites = list(sites)
        child_backend = sites[0].spec.backend
        self.backend = _CompositeBackendProxy(child_backend, sites)
        self.backend_name = child_backend.name
        self.user_defined_tunables: dict[str, ConfigSpecFragment] = {
            **{f"root.{k}": v for k, v in self._root.items()},
            **{
                f"children.{s.name}.{k}": v
                for s in self._sites
                for k, v in s.spec.user_defined_tunables.items()
            },
        }
        if _HAS_SEARCH_SURFACE:
            # The backend's contribution to the search (config keys, compiler
            # seeds, refinement keys, flat-normalization phases). The children
            # are triton kernels and contribute nothing, so this is the shared
            # no-op default; helion's searches read it unconditionally.
            self.search_surface = BackendSearchSurface()
        self.compiler_seed_configs: tuple[Any, ...] = ()
        self.compiler_seed_timeout_retry_repetitions = None
        self.cute_flash_search_enabled = False
        self.compiler_coverage_groups: tuple[Any, ...] = ()
        # No per-tensor block-numel constraints at the composite level (the
        # children enforce their own).
        self.tensor_numel_constraints: tuple[Any, ...] = ()
        # No knob picks a distinct body at the composite level, which disables
        # the final selection's family quota (read when a budget is set).
        self.final_selection_family_keys: tuple[str, ...] = ()

    @property
    def root_names(self) -> tuple[str, ...]:
        """The root tunables' names, i.e. the joint config's `root` section."""
        return tuple(self._root)

    @property
    def sites(self) -> tuple[_Site, ...]:
        """The call sites this spec covers, in binding order."""
        return tuple(self._sites)

    @property
    def site_names(self) -> tuple[str, ...]:
        """The names those sites are addressed by in a joint config."""
        return tuple(site.name for site in self._sites)

    def default_config(self) -> helion.Config:
        root = {name: frag.default() for name, frag in self._root.items()}
        children = {s.name: dict(s.spec.default_config().config) for s in self._sites}
        return helion.Config.from_dict({"root": root, "children": children})

    def normalized_config(self, config: Any) -> helion.Config:
        joint = _joint_dict(config)
        root = {name: frag.default() for name, frag in self._root.items()}
        root.update(joint.get("root", {}))
        sections = joint.get("children", {})
        children = {}
        for site in self._sites:
            section = sections.get(site.name)
            if section is None:
                children[site.name] = dict(site.spec.default_config().config)
            else:
                children[site.name] = dict(
                    site.spec.normalized_config(_section_config(section)).config
                )
        return helion.Config.from_dict({"root": root, "children": children})

    def create_config_generation(
        self,
        *,
        overrides: Mapping[str, Any] | None = None,
        advanced_controls_files: list[str] | None = None,
        process_group_name: str | None = None,
        compiler_coverage_enabled: bool = True,
    ) -> CompositeConfigGeneration:
        return CompositeConfigGeneration(self, overrides=overrides)

    def autotune_reference_config(self) -> helion.Config:
        return self.default_config()

    def _flat_fields(self) -> dict[str, Any]:
        """No compiler-coverage fields: coverage grouping is a single-kernel
        concept, so the composite exposes an empty field mapping (the
        generation's coverage sampler is thereby a no-op)."""
        return {}

    def normalize(self, config: Any) -> None:
        normalized = self.normalized_config(config)
        if isinstance(config, helion.Config):
            config.config.clear()
            config.config.update(normalized.config)

    def shrink_block_sizes_once(self, config: Any) -> helion.Config | None:
        """Halve the largest block size of one site section (compile backoff)."""
        joint = _joint_dict(config)
        sections = joint.get("children", {})
        for site in self._sites:
            section = sections.get(site.name)
            if section is None:
                continue
            shrunk = site.spec.shrink_block_sizes_once(_section_config(section))
            if shrunk is not None:
                sections[site.name] = dict(shrunk.config)
                return helion.Config.from_dict(joint)
        return None

    def cache_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> str:
        return f"composite[{','.join(s.name for s in self._sites)}]"

    def projected_cache_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> str:
        return self.cache_fingerprint_hash(
            advanced_controls_files=advanced_controls_files
        )


class CompositeConfigGeneration(ConfigGeneration):
    """ConfigGeneration over the composite's flat space.

    The flat layout is the root fragments followed by each site's own
    `ConfigGeneration.flat_spec`. Flatten/unflatten split and join at those
    fixed boundaries, delegating per site to the child generation, so fragment
    behavior (pattern neighbors, encoding, viability) is inherited from the
    children rather than reimplemented.

    Overrides are addressed by flat-layout name: `root.<name>` pins a root
    tunable and `children.<site>.<key>` pins a child tunable. Child overrides
    layer on top of that child kernel's own `autotune_config_overrides`
    settings, so an unaddressed site keeps its kernel-level pins (e.g.
    `indexing`); the composite uses the explicit form to run each autotune
    stage with the sites and keys that stage freezes.
    """

    def _site_overrides(self, site: _Site) -> dict[str, Any] | None:
        """The site's config overrides, adapted to this site's ConfigSpec.

        Combines the child kernel's own `autotune_config_overrides` with any
        addressed to this site (`children.<site>.<key>`). A kernel-level
        override applies to every call site of that kernel, but
        structure-length values (`indexing`, eviction policies) are sized per
        traced program, so sibling sites can need different lengths. Adapt list
        values to this site's own spec (truncate, or pad with the spec's
        defaults) so they encode against that spec's fragments.
        """
        prefix = f"children.{site.name}."
        overrides = dict(site.bound.settings.autotune_config_overrides or {})
        overrides.update(
            (key[len(prefix) :], value)
            for key, value in self._override_values.items()
            if key.startswith(prefix)
        )
        if not overrides:
            return None
        default = site.spec.default_config().config
        adapted: dict[str, Any] = {}
        for key, value in overrides.items():
            default_value = default.get(key)
            if (
                isinstance(value, list)
                and isinstance(default_value, list)
                and len(value) != len(default_value)
            ):
                if len(value) < len(default_value):
                    value = [*value, *default_value[len(value) :]]
                else:
                    value = value[: len(default_value)]
            adapted[key] = value
        return adapted

    def __init__(
        self,
        config_spec: CompositeConfigSpec,
        *,
        overrides: Mapping[str, Any] | None = None,
    ):
        # Deliberately skip ConfigGeneration.__init__: it is coupled to a
        # single kernel's ConfigSpec. The attributes below are the surface the
        # search touches (see helion/autotuner/base_search.py and
        # surrogate_pattern_search.py).
        self.config_spec = config_spec
        # One hook object per generation, as ConfigGeneration.__init__ makes it.
        # The no-op default: the population/search hooks it adds are backend
        # behaviour, and the composite contributes none of its own (the child
        # generations carry their own).
        if _HAS_SEARCH_SURFACE:
            self.extension = config_spec.search_surface.config_generation_extension(
                self
            )
        self._root: dict[str, ConfigSpecFragment] = dict(config_spec._root)
        self._sites: list[_Site] = list(config_spec._sites)
        self._override_values: dict[str, Any] = dict(overrides or {})
        self._root_override_values: dict[str, Any] = {
            key[len("root.") :]: value
            for key, value in self._override_values.items()
            if key.startswith("root.")
        }
        self._child_gens = [
            site.spec.create_config_generation(
                overrides=self._site_overrides(site),
            )
            for site in self._sites
        ]
        self._root_names = list(self._root)

        self.flat_spec: list[ConfigSpecFragment] = list(self._root.values())
        self._child_offsets: list[int] = []
        for gen in self._child_gens:
            self._child_offsets.append(len(self.flat_spec))
            self.flat_spec.extend(gen.flat_spec)

        self.block_size_indices: list[int] = []
        self.overridden_flat_indices: set[int] = set()
        self._key_to_flat_indices: dict[str, tuple[list[int], bool]] = {}
        for i, name in enumerate(self._root_names):
            self._key_to_flat_indices[f"root.{name}"] = ([i], False)
        for off, site, gen in zip(
            self._child_offsets, self._sites, self._child_gens, strict=True
        ):
            self.block_size_indices.extend(
                off + i for i in getattr(gen, "block_size_indices", [])
            )
            self.overridden_flat_indices.update(
                off + i for i in getattr(gen, "overridden_flat_indices", [])
            )
            for key, (indices, is_sequence) in gen._key_to_flat_indices.items():
                self._key_to_flat_indices[f"children.{site.name}.{key}"] = (
                    [off + i for i in indices],
                    is_sequence,
                )
        warp = (
            getattr(self._child_gens[0], "num_warps_index", -1)
            if self._child_gens
            else -1
        )
        self.num_warps_index = (
            self._child_offsets[0] + warp
            if self._child_gens and warp is not None and warp >= 0
            else -1
        )

        self.invalid_config_count = 0
        self.process_group_name = None
        self._advanced_controls_files = None
        self._initial_sampling = False
        self.compiler_coverage_enabled = False
        self._field_view = None
        # Inert state mirroring ConfigGeneration.__init__: the cute/flash
        # machinery never activates on a composite (triton backend, no
        # compiler-coverage groups), but inherited methods read these
        # unconditionally (_flat_fields, _repair_cute_num_threads,
        # shrink_config).
        self._flash_pipeline_family_override = None
        self.min_block_size = 1
        self.num_threads_indices: list[int] = []
        self._cute_num_thread_block_pairs: list[tuple[int, int]] = []
        self._cute_block_index_by_id: dict[int, int] = {}
        self._cute_num_thread_index_by_id: dict[int, int] = {}
        self._cute_loop_order_index_by_id: dict[int, int] = {}
        self._cute_flatten_loop_groups: list[tuple[int, list[int]]] = []

    def flatten(self, config: Any) -> list[Any]:
        joint = _joint_dict(config)
        root_values = dict(joint.get("root", {}))
        root_values.update(self._root_override_values)
        sections = joint.get("children", {})
        flat = [
            root_values.get(name, frag.default())
            for name, frag in zip(self._root_names, self._root.values(), strict=True)
        ]
        for off, site, gen in zip(
            self._child_offsets, self._sites, self._child_gens, strict=True
        ):
            section = sections.get(site.name)
            child_config = (
                _section_config(section)
                if section is not None
                else site.spec.default_config()
            )
            child_flat = gen.flatten(child_config)
            flat.extend(child_flat)
        return flat

    def unflatten(self, flat_values: list[Any]) -> helion.Config:
        if len(flat_values) != len(self.flat_spec):
            raise ValueError(
                f"Expected {len(self.flat_spec)} flat values, got {len(flat_values)}."
            )
        n_root = len(self._root_names)
        root = {name: flat_values[i] for i, name in enumerate(self._root_names)}
        root.update(self._root_override_values)
        children: dict[str, Any] = {}
        pos = n_root
        for site, gen in zip(self._sites, self._child_gens, strict=True):
            end = pos + len(gen.flat_spec)
            children[site.name] = dict(gen.unflatten(list(flat_values[pos:end])).config)
            pos = end
        return helion.Config.from_dict({"root": root, "children": children})

    def canonicalize_flat(
        self, flat_values: list[Any]
    ) -> tuple[list[Any], helion.Config]:
        config = self.unflatten(copy.deepcopy(flat_values))
        return self.flatten(config), config

    def default_flat(self) -> list[Any]:
        return self.flatten(self.config_spec.default_config())

    def seed_flat_config_pairs(
        self, log_func: Callable[[str], None] | None = None
    ) -> list[tuple[list[Any], helion.Config]]:
        return []


class BoundCompositeKernel:
    """A `CompositeKernel` bound to concrete args; helion-autotunable.

    Implements the `_AutotunableKernel` protocol so helion's autotuners
    drive the composite as one kernel: `compile_config(joint)` returns a
    callable running the whole body with that joint config.
    """

    def __init__(
        self,
        kernel: CompositeKernel,
        args: Sequence[Any],
        sites: list[_Site],
        root_fragments: Mapping[str, ConfigSpecFragment] | None = None,
    ):
        self.kernel = kernel
        self.args = tuple(args)
        self.sites = sites
        self.settings = kernel.settings
        self._root_fragments = (
            dict(root_fragments) if root_fragments is not None else None
        )
        # Armed only by the autotune stages (see _autotune_stage); production
        # runners must never be interruptible.
        self.compile_deadline: float | None = None
        self._config: dict[str, Any] | None = None
        self._config_spec: CompositeConfigSpec | None = None

    # --- _AutotunableKernel protocol -----------------------------------------

    @property
    def env(self) -> Any:
        return self.sites[0].bound.env

    @property
    def config_spec(self) -> CompositeConfigSpec:
        if self._config_spec is None:
            root_fragments = (
                self._root_fragments
                if self._root_fragments is not None
                else self.kernel.root_fragments
            )
            self._config_spec = CompositeConfigSpec(root_fragments, self.sites)
        return self._config_spec

    @property
    def configs(self) -> list[helion.Config]:
        return []

    def compile_config(
        self, config: Any = None, *, allow_print: bool = True
    ) -> Callable[..., Any]:
        joint = _joint_dict(config) if config is not None else None
        runner = self.kernel.configure(joint)
        if not self.compile_deadline:
            return runner
        # The children compile lazily on the body's first run, so that call is
        # the one to bound; later calls are the search's timing loop.
        first = [True]

        def guarded(*args: Any) -> Any:
            if first[0]:
                first[0] = False
                with _compile_deadline(self.compile_deadline):
                    return runner(*args)
            return runner(*args)

        return guarded

    def bench_compile_config(
        self, config: Any = None, *, allow_print: bool = True
    ) -> Callable[..., Any]:
        return self.compile_config(config, allow_print=allow_print)

    def format_kernel_decorator(self, config: Any, settings: Any) -> str:
        """Placeholder for the search's completion log (single kernels emit the
        matching `@helion.kernel(config=...)` decorator here; a composite's
        result is the stored joint config, not a kernel decorator)."""
        return f"# composite joint config: {config!r}"

    def supports_subprocess_benchmark(self) -> bool:
        """Benchmark in process: the composite's runners close over lazily
        bound child kernels, which do not fit the subprocess worker's job
        shape."""
        return False

    def is_cacheable(self) -> bool:
        """Not cacheable via helion's `Cache[Search]`: the composite's
        config persistence is vLLM's ConfigManager (per CaseKey), and the
        composite cache fingerprint is not shape-sensitive."""
        return False

    def get_cached_path(self, config: Any = None) -> str | None:
        """No single generated source file for a composite (the log line that
        prints the selected kernel's code is skipped)."""
        return None

    def maybe_log_repro(self, log: Any, args: Any, best: Any) -> None:
        """Repro logging for a composite is the stored joint config, handled by
        the caller's config save path."""
        return None

    # --- execution ------------------------------------------------------------

    def set_config(self, config: Any) -> None:
        self._config = _joint_dict(config)

    def __call__(self, *args: Any) -> Any:
        if self._config is None:
            self._config = _joint_dict(self.config_spec.default_config())
        return self.kernel.configure(self._config)(*args)


class CompositeKernel:
    """A composite helion kernel defined by a body calling child kernels.

    Args:
        body: `def body(run, *args)` -- the composite operation. `run` is
            the framework's child-call context (also exposing `tunable`);
            the remaining parameters are the composite's outward signature.
        settings: Composite-level helion settings (baseline fn and accuracy
            check for the whole body, search effort).
        stage_plan: Site groups for the three-stage schedule, or `None`
            (default) for the two-stage one. A registered composite passes the
            plan its `register_kernel(stage_plan=...)` declares.

    """

    def __init__(
        self,
        body: Callable,
        settings: helion.Settings | None = None,
        stage_plan: CompositeStagePlan | None = None,
    ):
        if not is_composite_body(body):
            raise ValueError(
                "Composite kernel body must take `run` as its first parameter."
            )
        self.body = body
        self.settings = settings if settings is not None else helion.Settings()
        self.stage_plan = stage_plan
        self.root_fragments: dict[str, ConfigSpecFragment] = {}
        # Search-log surface (helion's _prepare reads both via
        # getattr(self.kernel, "kernel", None)).
        self.name = getattr(body, "__name__", "composite")

    def kernel_source(self) -> str:
        """The composite body's source, for autotune logs (see helion's
        Kernel.kernel_source)."""
        try:
            return inspect.getsource(self.body)
        except OSError:
            return ""

    def _register_root_tunable(self, name: str, fragment: ConfigSpecFragment) -> None:
        existing = self.root_fragments.get(name)
        if existing is None:
            self.root_fragments[name] = fragment
        elif type(existing) is not type(fragment):
            raise ValueError(
                f"Root tunable '{name}' registered with conflicting fragment "
                f"types: {type(existing).__name__} vs {type(fragment).__name__}."
            )

    def bind(
        self, args: tuple[Any, ...], *, survey: bool | None = None
    ) -> BoundCompositeKernel:
        """Bind to concrete args: one body pass at default root values,
        recording sites and propagating intermediates at default configs.

        With `survey` (default: the stage plan's `survey_root`) the other branch
        of each root tunable is bound too and every site keeps the binding with
        the longest structure space -- see `_longest_sites`.
        """
        bound, root_fragments = self._bind_once(args)
        if survey is None:
            survey = self.stage_plan is not None and self.stage_plan.survey_root
        if not survey:
            return bound
        return self._longest_sites(args, bound, root_fragments)

    def _bind_once(
        self,
        args: tuple[Any, ...],
        root_values: Mapping[str, Any] | None = None,
    ) -> tuple[BoundCompositeKernel, dict[str, ConfigSpecFragment]]:
        """One body pass at `root_values` (default: each tunable's default)."""
        run = _BindRun(self, root_values)
        self.body(run, *args)
        bound = BoundCompositeKernel(self, args, run.sites, run.root_fragments)
        return bound, run.root_fragments

    def _longest_sites(
        self,
        args: tuple[Any, ...],
        bound: BoundCompositeKernel,
        root_fragments: Mapping[str, ConfigSpecFragment],
    ) -> BoundCompositeKernel:
        """Give every site the binding with the longest structure space.

        A child kernel's structure-length lists (`indexing`, eviction policies,
        `range_*`) are fixed when the body traces it, and the body traces each
        root tunable at its default. A root value that selects another branch
        can add memory operations, and a search built on the default trace could
        never propose entries for them. So each alternative root value is bound
        once (one at a time -- the branch couplings this kernel has are already
        implied by the atomic flips, e.g. a split-K flip also turns the fused
        epilogue off) and the longest binding per site wins. `_ConfiguredRun`
        truncates a section to the site's actual structure at run time, so the
        extra entries are inert wherever a branch has fewer operations.
        """
        best = {site.name: site for site in bound.sites}
        best_length = {name: _site_length(site) for name, site in best.items()}
        default_length = dict(best_length)
        order = [site.name for site in bound.sites]
        widened: dict[str, list[int]] = {}
        branch_specs: dict[str, list[Any]] = {}
        for combo in _alternative_root_combos(root_fragments):
            try:
                alternative, _ = self._bind_once(args, combo)
            except Exception as e:  # noqa: BLE001 - an invalid branch is fine
                logger.debug(
                    "Composite '%s': root values %s do not bind (%s: %s)",
                    self.name,
                    combo,
                    type(e).__name__,
                    str(e).splitlines()[0][:200] if str(e) else "",
                )
                continue
            for site in alternative.sites:
                branch_specs.setdefault(site.name, []).append(site.spec)
                length = _site_length(site)
                if length <= best_length.get(site.name, -1):
                    continue
                best[site.name] = site
                best_length[site.name] = length
                widened[site.name] = [default_length.get(site.name, 0), length]
                if site.name not in order:
                    order.append(site.name)
        ranges: dict[str, list[tuple[str, int, int]]] = {}
        for name, site in best.items():
            changes = _widen_block_sizes(site.spec, branch_specs.get(name, ()))
            if changes:
                ranges[name] = changes
        if not widened and not ranges:
            return bound
        if ranges:
            logger.info(
                "Composite '%s': widened the tile search range(s) over the root "
                "branches: %s",
                self.name,
                {name: changes for name, changes in sorted(ranges.items())},
            )
        if widened:
            logger.info(
                "Composite '%s': widened %d site space(s) to the longest root "
                "branch: %s",
                self.name,
                len(widened),
                {name: span for name, span in sorted(widened.items())},
            )
        return BoundCompositeKernel(
            self, args, [best[name] for name in order], root_fragments
        )

    def configure(self, joint_config: dict[str, Any] | None) -> Callable[..., Any]:
        """Return a runner executing the body with a fixed joint config."""
        joint = joint_config if joint_config is not None else {}
        compiled_cache: dict[tuple[str, int, str], Callable] = {}

        def runner(*args: Any) -> Any:
            run = _ConfiguredRun(self, joint, compiled_cache)
            return self.body(run, *args)

        runner.__signature__ = body_signature(self.body)  # type: ignore[attr-defined]
        return runner

    def _multi_input_args(
        self,
        arg_sets: Sequence[tuple[Any, ...]],
        bounds: Sequence[BoundCompositeKernel],
    ) -> Any:
        """The search's args: one tuple, or helion's multi-input carrier.

        The carrier makes helion compose one benchmark provider per input and
        reduce their timings (geometric mean), so a candidate is scored on all
        of them. Inputs are expected to share shapes, i.e. one compiled kernel
        per candidate serves every case.
        """
        if len(arg_sets) == 1:
            return arg_sets[0]
        return _MultiShapeAutotuneArgs(
            cases=tuple(zip(bounds, arg_sets, strict=True)),
            aggregation="geomean",
            relative_to=None,
            cache_tag=None,
            workload_key=("composite", "geomean", len(arg_sets)),
        )

    def _autotune_stage(
        self,
        bounds: Sequence[BoundCompositeKernel],
        arg_sets: Sequence[tuple[Any, ...]],
        effort: str,
        overrides: Mapping[str, Any] | None,
        seed: helion.Config | Sequence[helion.Config] | None = None,
        autotune_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[helion.Config, float]:
        """One LFBOTreeSearch over the composite with a fixed override set."""
        stage_kwargs = dict(autotune_kwargs or {})
        managed = _COMPOSITE_MANAGED_AUTOTUNE_KEYS & stage_kwargs.keys()
        if managed:
            raise ValueError(
                "Composite-managed autotune kwargs cannot be overridden: "
                f"{sorted(managed)}"
            )
        setting_names = {field.name for field in dataclasses.fields(self.settings)}
        stage_settings = {
            key: value for key, value in stage_kwargs.items() if key in setting_names
        }
        search_overrides = {
            key: value
            for key, value in stage_kwargs.items()
            if key not in setting_names
        }
        unknown = set(search_overrides) - set(
            inspect.signature(LFBOTreeSearch.__init__).parameters
        )
        if unknown:
            raise ValueError(
                f"Unknown autotune kwarg(s) {sorted(unknown)}: expected a "
                "helion.Settings field or an LFBOTreeSearch parameter."
            )
        effort = stage_settings.pop("autotune_effort", effort)
        settings = dataclasses.replace(
            self.settings,
            autotune_effort=effort,
            autotune_ignore_errors=True,
            # Subprocess precompilation wraps a single kernel's compiled
            # callable (format_kernel_decorator); the composite compiles its
            # children in process via compile_config, so keep it local.
            autotune_precompile=False,
            autotune_config_overrides=dict(overrides) if overrides else None,
            autotune_seed_configs=seed,
            **stage_settings,
        )
        # Every case carries these settings: helion's multi-input provider
        # benchmarks each case through its own bound kernel (and would
        # otherwise re-enable subprocess precompilation, which the composite's
        # runner cannot serve).
        stage_bounds = []
        for case_bound in bounds:
            staged = copy.copy(case_bound)
            staged.settings = settings
            # In-process stand-in for the benchmark worker's compile timeout.
            staged.compile_deadline = settings.autotune_compile_timeout
            stage_bounds.append(staged)
        stage_bound = stage_bounds[0]
        args = self._multi_input_args(arg_sets, stage_bounds)
        kwargs = LFBOTreeSearch.get_kwargs_from_profile(
            get_effort_profile(effort), settings
        )
        kwargs.update(search_overrides)
        search = LFBOTreeSearch(stage_bound, args, **kwargs)
        best = search.autotune()
        return best, search.best.perf

    def _seed_joints(
        self,
        bound: BoundCompositeKernel,
        seed_config: Any | None,
        seed_configs: Sequence[Any] | None,
    ) -> list[helion.Config]:
        """Every usable seed config, in priority order and deduplicated.

        The first one is the primary: the config the caller routes this case to,
        whose values the groups a stage does not free are frozen at. The rest
        only join each stage's initial population. A seed that does not fit this
        program is reported (the primary) or skipped quietly (the others).
        """
        if seed_configs is not None:
            candidates = list(seed_configs)
            if seed_config is not None:
                candidates.insert(0, seed_config)
        elif seed_config is not None:
            candidates = [seed_config]
        else:
            return []
        seeds: list[helion.Config] = []
        seen: set[str] = set()
        for index, candidate in enumerate(candidates):
            try:
                fitted, _dropped = _fit_joint_config(bound, candidate)
            except Exception as e:  # noqa: BLE001 - an unusable seed is not fatal
                log = logger.warning if index == 0 else logger.debug
                log(
                    "Composite '%s': an existing config does not fit this "
                    "program (%s: %s); leaving it out of the seed population",
                    self.name,
                    type(e).__name__,
                    str(e).splitlines()[0][:200] if str(e) else "",
                )
                continue
            key = _joint_fingerprint(_joint_dict(fitted))
            if key in seen:
                continue
            seen.add(key)
            seeds.append(fitted)
        return seeds

    def _start_values(
        self, bound: BoundCompositeKernel, seeds: Sequence[helion.Config]
    ) -> tuple[dict[str, Any], helion.Config | None]:
        """The groups' initial values and the primary seed."""
        default = bound.config_spec.default_config()
        if not seeds:
            return _joint_dict(default), None
        logger.info(
            "Composite '%s': starting from the existing config, untuned sites "
            "stay pinned to it (%d seed config(s) in the population)",
            self.name,
            len(seeds),
        )
        return _joint_dict(seeds[0]), seeds[0]

    @staticmethod
    def _project_seeds(
        seeds: Sequence[helion.Config], overrides: Mapping[str, Any]
    ) -> list[helion.Config]:
        """Every seed with the stage's pinned tunables set to their pinned values.

        A stage that freezes a group must not start from a seed tuned under a
        different value for it, and a seed carrying another branch's sections
        would not normalize. Projecting first keeps each seed's *free* tunables
        as the candidate while the pinned ones come from the plan.
        """
        projected: list[helion.Config] = []
        for seed in seeds:
            joint = _joint_dict(seed)
            root = dict(joint.get("root", {}))
            children = {
                name: dict(section)
                for name, section in joint.get("children", {}).items()
            }
            for key, value in overrides.items():
                if key.startswith("root."):
                    root[key.removeprefix("root.")] = value
                else:
                    name, option = key[len("children.") :].rsplit(".", 1)
                    children.setdefault(name, {})[option] = value
            projected.append(
                helion.Config.from_dict({"root": root, "children": children})
            )
        return projected

    def prepare_seed(self, args: tuple[Any, ...], config: Any) -> dict[str, Any] | None:
        """A joint config to start autotuning from, or None if nothing survives.

        The pre-tuned config is fitted to this program, each site's section is
        compiled on its own, and the survivors are run once as a whole body. A
        section that cannot be adapted or compiled -- or that makes the body
        fail -- is dropped instead of discarding the whole config, so the sites
        the stage plan does not tune can still be pinned to their pre-tuned
        values. Sites a stage searches are dropped first, since the run re-tunes
        them anyway; the last resort is the root values alone.
        """
        bound = self.bind(args)
        try:
            fitted, dropped = _fit_joint_config(bound, config)
        except Exception as e:  # noqa: BLE001 - not a usable joint config at all
            logger.warning(
                "Composite '%s': ignoring the pre-tuned config (%s: %s)",
                self.name,
                type(e).__name__,
                str(e).splitlines()[0][:200] if str(e) else "",
            )
            return None
        remaining = self._compiled_sections(bound, fitted)
        root = fitted.config["root"]
        # Try each surviving section in the body on its own, so one section that
        # fails at run time cannot take the others down with it.
        survivors = {
            name: section
            for name, section in remaining.items()
            if self._joint_runs({"root": root, "children": {name: section}}, args)
        }
        dropped += tuple(name for name in remaining if name not in survivors)
        while True:
            joint = {"root": root, "children": dict(survivors)}
            if self._joint_runs(joint, args):
                break
            if not survivors:
                return None
            # The sections only fail together (a layout interaction): give up the
            # searched ones first, since the stages re-tune them anyway.
            victim = next(iter(survivors))
            logger.warning(
                "Composite '%s': the pre-tuned config of site '%s' does not run "
                "combined with the others; leaving it out",
                self.name,
                victim,
            )
            survivors.pop(victim)
            dropped += (victim,)
        if dropped:
            logger.warning(
                "Composite '%s': pinning %d of %d pre-tuned site config(s); "
                "left out: %s",
                self.name,
                len(survivors),
                len(fitted.config["children"]),
                sorted(set(dropped)),
            )
        return joint

    def _compiled_sections(
        self, bound: BoundCompositeKernel, fitted: helion.Config
    ) -> dict[str, Any]:
        """The sections that compile on their own, tuned sites first."""
        sites = {site.name: site for site in bound.config_spec.sites}
        sections = fitted.config["children"]
        tuned = self._searched_sites(bound)
        order = sorted(
            sections,
            key=lambda name: (name not in tuned, list(sections).index(name)),
        )
        kept: dict[str, Any] = {}
        for name in order:
            try:
                sites[name].bound.compile_config(
                    _section_config(sections[name]), allow_print=False
                )
            except Exception as e:  # noqa: BLE001 - one bad section is not fatal
                logger.warning(
                    "Composite '%s': the pre-tuned config of site '%s' does not "
                    "compile (%s: %s); leaving it out",
                    self.name,
                    name,
                    type(e).__name__,
                    str(e).splitlines()[0][:200] if str(e) else "",
                )
                continue
            kept[name] = sections[name]
        return kept

    def _searched_sites(self, bound: BoundCompositeKernel) -> set[str]:
        """Sites some stage of the plan searches, i.e. re-tunes anyway."""
        groups = ("root", *bound.config_spec.site_names)
        plan = self.stage_plan if self.stage_plan is not None else CompositeStagePlan()
        searched: set[str] = set()
        for index in range(len(plan.stages)):
            free = plan.free_groups(index, groups)
            searched.update(name for name, is_free in free.items() if is_free)
        return searched

    def _joint_runs(self, joint: Mapping[str, Any], args: tuple[Any, ...]) -> bool:
        try:
            self.configure(dict(joint))(*args)
        except Exception as e:  # noqa: BLE001 - an unusable seed is not fatal
            logger.warning(
                "Composite '%s': the pre-tuned config does not run (%s: %s)",
                self.name,
                type(e).__name__,
                str(e).splitlines()[0][:200] if str(e) else "",
            )
            return False
        return True

    @staticmethod
    def _pin_section(
        name: str, section: Mapping[str, Any], keys: Any = None
    ) -> dict[str, Any]:
        """Pin a whole site section, or only `keys` of it, to its values."""
        chosen = section if keys is None else [k for k in keys if k in section]
        return {f"children.{name}.{key}": section[key] for key in chosen}

    @staticmethod
    def _site_space(site: _Site) -> dict[str, Any]:
        """Every tunable in the site's search space, at its fragment default.

        `ConfigSpec.default_config` omits keys that are still searched (e.g.
        `num_sm_multiplier`), so pinning only what that section holds leaves
        those keys free -- the sampler then draws them independently of the
        pinned ones (`num_sm_multiplier` with a non-persistent `pid_type`)
        and most candidates are rejected before they are ever measured.
        """
        gen = site.spec.create_config_generation()
        space: dict[str, Any] = {}
        for key, (indices, _) in gen._key_to_flat_indices.items():
            if indices:
                space[key] = gen.flat_spec[indices[0]].default()
        return space

    def _pinned_section(
        self,
        name: str,
        section: Mapping[str, Any],
        sites: Mapping[str, _Site],
    ) -> dict[str, Any]:
        """Pin the site's whole search space: known values over defaults."""
        site = sites.get(name)
        complete = dict(section)
        if site is not None:
            complete = {**self._site_space(site), **complete}
        return self._pin_section(name, complete)

    def _stage_overrides(
        self,
        bound: BoundCompositeKernel,
        values: Mapping[str, Any],
        free: Mapping[str, bool],
        free_root: Collection[str],
        *,
        free_codegen_pins: bool = False,
        follow_section: bool = False,
        seed_codegen_shape: bool = True,
        seed_root: bool = True,
        default_root: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Freeze every group `free` does not mark free at its known values.

        `free_root` names the root tunables this stage searches; the rest stay
        at their known values, so freeing one knob (`root.swap_ab_1`) leaves the
        structure the pinned sites were tuned against untouched. A free site
        keeps only its codegen-shape keys pinned (`_STAGE_PINS`),
        so the stage's compiled-kernel count stays proportional to the primary
        dimensions it explores; a pinned site is frozen over its entire space.
        With `free_codegen_pins` the stage searches `_STAGE_PINS` too: the
        sites it frees keep their full space. A site the stage does not name is
        frozen whole either way -- only the implied final stage, which names no
        site, frees `_STAGE_PINS` for every site.
        """
        overrides: dict[str, Any] = {}
        # A pinned root follows the seed-derived values, or the kernel's
        # default root tunables when seed_root is off -- so a close seed
        # still speeds the per-site search while a (PIN, "root", ...) stage
        # stays structural (e.g. default fuse_moe_sum, so its free aux
        # kernels are exercised rather than pinned to a seed that skips them).
        root_values = (
            values["root"] if seed_root or default_root is None else default_root
        )
        overrides.update(
            {
                f"root.{key}": value
                for key, value in root_values.items()
                if key not in free_root
            }
        )
        sites = {site.name: site for site in bound.config_spec.sites}
        for name, section in values.get("children", {}).items():
            if free.get(name, True):
                if not free_codegen_pins:
                    # A free site keeps its codegen shape pinned. With
                    # seed_codegen_shape it follows the seed-derived section;
                    # otherwise it is pinned to the kernel's default codegen
                    # (resolving _STAGE_PINS against the default config, so the
                    # literal pins fall to pointer/"" and the None pins to the
                    # spec defaults), decoupling the block-size search from a
                    # seed's codegen.
                    site = sites.get(name)
                    if seed_codegen_shape or site is None:
                        pin_section = section
                        pin_follow = follow_section
                    else:
                        pin_section = site.spec.default_config().config
                        pin_follow = False
                    overrides.update(
                        self._pin_section(
                            name,
                            _resolved_stage_pins(
                                pin_section, follow_section=pin_follow
                            ),
                        )
                    )
                continue
            overrides.update(self._pinned_section(name, section, sites))
        return overrides

    def _final_overrides(
        self, bound: BoundCompositeKernel, values: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The implied last stage: only `_STAGE_PINS` stay free."""
        overrides = {
            f"root.{key}": value for key, value in values.get("root", {}).items()
        }
        sites = {site.name: site for site in bound.config_spec.sites}
        for name, section in values.get("children", {}).items():
            complete = self._pinned_section(name, section, sites)
            overrides.update(
                {
                    key: value
                    for key, value in complete.items()
                    if key.rsplit(".", 1)[1] not in _STAGE_PINS
                }
            )
        return overrides

    def autotune(
        self,
        args: CaseInputs,
        *,
        autotune_effort: str = "quick",
        seed_config: Any | None = None,
        seed_configs: Sequence[Any] | None = None,
    ) -> helion.Config:
        """Search the joint (root + per-site) space, one stage at a time.

        `seed_config` is a joint config to start from, typically the kernel's
        own pre-tuned config for this case. It seeds every stage's initial
        population (measured, and pinned into the final verification, exactly
        like helion's `from_best_available` strategy treats a user seed), and
        it is the value every group a stage does not free is frozen at -- so a
        plan that leaves sites untuned keeps their pre-tuned sections instead of
        the fragment defaults. The caller is expected to have checked that it
        runs on these inputs; one that does not fit this program is reported and
        ignored, leaving the run identical to an unseeded one. A plan with
        `seed_search=False` keeps only the second role: the config supplies the
        frozen values, but no stage measures it or adds it to its population.

        `seed_configs` seeds the population with several configs at once (e.g.
        every entry of the kernel's config file for the platform, see
        `CompositeStagePlan.seed_all`). The first one is the primary -- its
        values are the ones the untuned groups are frozen at -- and each of them
        is fitted to this program, deduplicated, projected onto every stage's
        pinned values, and offered to that stage's search. A stage that frees a
        group therefore starts from those configs' *free* tunables instead of
        from the effort profile alone.

        Every candidate is a complete joint config measured by running the
        whole body, so inter-kernel effects are inside the measurement. A case
        may carry several arg sets (multi-input); each candidate is then
        measured on all of them and scored by the geometric mean.

        The stages come from the kernel's `CompositeStagePlan`: each one
        names an action and the tunables it applies to, with every other
        tunable taking the opposite action (see that class), and the run ends
        with an implied stage that frees the codegen-shape keys for every site
        and freezes everything else at the winner. A plan with
        `final_stage=False` drops that stage; the declared stages then free the
        codegen shape of the sites they name (a stage's `free_codegen_pins`).
        A kernel without a plan runs the two-stage schedule, i.e. an empty plan:
        everything free, then the codegen shape free and everything else
        frozen.

        Each stage is seeded with the previous winner and re-measures it, and
        its space contains that winner, so the returned config is never worse
        than the previous stage's under this stage's measurement regime.

        Every stage runs `autotune_effort` unless its plan entry (or
        `final_stage_kwargs` for the implied final stage) overrides it. The
        effort also sets helion's initial population and whether it is padded
        with random configs, so one effort for the whole run keeps every stage
        equally wide; per-stage autotune kwargs exist to deviate deliberately.
        """
        arg_sets = normalize_arg_sets(args)
        bounds = [self.bind(arg_set) for arg_set in arg_sets]
        # The first input is the anchor: it owns the config spec the search
        # explores (same-shape inputs share it) and the stage overrides.
        bound = bounds[0]
        plan = self.stage_plan if self.stage_plan is not None else CompositeStagePlan()
        root_names = bound.config_spec.root_names
        plan.validate(bound.config_spec.site_names, root_names)

        # Latest known values per group: the primary seed's (or the spec
        # defaults) until a stage tunes them, the stage winner afterwards.
        seeds = self._seed_joints(bound, seed_config, seed_configs)
        values, seed = self._start_values(bound, seeds)
        # Every seed carries two roles: the pinned value of a group a stage does
        # not free (the primary's, see below) and a candidate the stages measure
        # first. A plan may keep only the first (`seed_search=False`), so
        # re-tuning the free groups starts from an empty population.
        search_seeds = seeds if plan.seed_search else []
        default_root = _joint_dict(bound.config_spec.default_config()).get("root", {})
        groups = ("root", *bound.config_spec.site_names)
        total_stages = len(plan.stages) + (1 if plan.final_stage else 0)
        best: helion.Config | None = None
        for index in range(len(plan.stages)):
            free = plan.free_groups(index, groups)
            free_codegen_pins, stage_kwargs = plan.stage_codegen_pins(index)
            overrides = self._stage_overrides(
                bound,
                values,
                free,
                plan.free_root_keys(index, root_names),
                free_codegen_pins=free_codegen_pins,
                follow_section=seed is not None,
                seed_codegen_shape=plan.seed_codegen_shape,
                seed_root=plan.seed_root,
                default_root=default_root,
            )
            best, perf = self._autotune_stage(
                bounds,
                arg_sets,
                autotune_effort,
                overrides,
                seed=_stage_seeds(self._project_seeds(search_seeds, overrides), best),
                autotune_kwargs=stage_kwargs,
            )
            logger.info(
                "Composite '%s': stage %d/%d (%s) best %.4fms",
                self.name,
                index + 1,
                total_stages,
                plan.describe(index),
                perf,
            )
            values = _joint_dict(bound.config_spec.normalized_config(best))

        if plan.final_stage:
            overrides = self._final_overrides(bound, values)
            best, perf = self._autotune_stage(
                bounds,
                arg_sets,
                autotune_effort,
                overrides,
                seed=_stage_seeds(self._project_seeds(search_seeds, overrides), best),
                autotune_kwargs=plan.final_autotune_kwargs,
            )
            logger.info(
                "Composite '%s': stage %d/%d (final: codegen shape free) best %.4fms",
                self.name,
                total_stages,
                total_stages,
                perf,
            )
        return best
