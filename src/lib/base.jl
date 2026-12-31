# Gradient of AD stacks

grad_mut(::AbstractVector) = []

@adjoint! function _push!(a::Vector, x)
  _push!(a, x), function (y)
    dstk = grad_mut(__context__, a)
    return (nothing, pop!(dstk))
  end
end

@adjoint! function _push!(s::StackRef, x)
  _push!(s, x), function (y)
    # by now `s.v` is the vector the backward pass popped from, even if it was widened
    dstk = grad_mut(__context__, s.v)
    return (nothing, pop!(dstk))
  end
end

@adjoint! function pop!(stk::Stack)
  pop!(stk), function (Δ)
    dstk = grad_mut(__context__, stk.data)
    push!(dstk, Δ)
    return
  end
end

# IdSet (needed for nested AD with implicit params)

grad_mut(::IdSet) = IdSet()

function _pullback(cx::AContext, ::typeof(push!), s::IdSet, @nospecialize(x))
  res = push!(s, x)
  function idset_push!_pullback(_)
    Δ = pop!(grad_mut(cx, s), x, nothing)
    (nothing, Δ, nothing)
  end
  return res, idset_push!_pullback
end

# Dictionaries

# The cotangent of `d` in the context, to which one of type `T` for an entry can be added.
# If it can't hold that type, one with values of type `Any` takes its place.
function grad_mut(cx::Context, d::AbstractDict{K}, ::Type{T}, n = 0) where {K,T}
  S = _entry_type(valtype(d), T)
  grad = get(cache(cx), d, nothing)
  grad === nothing && return cache(cx)[d] = _dict_cotangent(d, S, n)
  grad isa _dict_type(d){K,S} && return grad
  grad isa _dict_type(d){K,Any} && return grad
  return cache(cx)[d] = _widen!(grad)::_dict_type(d){K,Any}
end

_dict_type(::AbstractDict) = Dict
_dict_type(::IdDict) = IdDict

function _dict_cotangent(d::AbstractDict{K}, ::Type{S}, n) where {K,S}
  grad = _dict_type(d){K,S}()
  return n > 0 ? sizehint!(grad, n) : grad
end
@non_differentiable _dict_cotangent(::Any...)

# Other types than these may contain thunks or have sums of another type (e.g. `OneElement`).
function _entry_type(::Type{V}, ::Type{T}) where {V,T}
  S = V <: Number && T <: Number ? promote_type(V, T) : T
  return isconcretetype(V) && isconcretetype(S) && S <: Union{Number,DenseArray{<:Number}} &&
    Base.promote_op(accum, S, S) === S ? S : Any
end
@non_differentiable _entry_type(::Any...)

# Leaves `grad` empty, as the pullbacks that returned it are not to be counted twice, see `accum`.
function _widen!(grad::AbstractDict{K}) where K
  wide = merge!(_dict_type(grad){K,Any}(), grad)
  empty!(grad)
  return wide
end
@adjoint! _widen!(grad) = _widen!(grad), Δ -> (_accum_dict(__context__, grad, Δ),)

# TODO perhaps look up mutable gradients in `pullback`
function accum(a::AbstractDict, b::AbstractDict)
  a === b && return a # Mutating case
  isempty(a) && return b
  isempty(b) && return a
  return merge(a, b)
end

# Adds the cotangent `Δ` of the entry `d[k] = v` to that of `d`.
function _accum_entry(cx, d::AbstractDict, k, v, Δ)
  accum_param(cx, v, Δ) === nothing && return nothing
  return _accum_entry!(grad_mut(cx, d, Δ isa Number ? typeof(Δ) : Any), k, Δ)
end
function _accum_entry!(grad, k, Δ)
  grad[k] = accum(get(grad, k, nothing), Δ)
  return grad
end

# The same for the cotangents `Δs` of the values in the `collect`ed pairs `ps` of `d`.
function _accum_pairs(cx, d::AbstractDict, ps, Δs)
  T = eltype(Δs)
  Nothing <: T && all(isnothing, Δs) && return nothing
  return _accum_pairs!(grad_mut(cx, d, Base.nonnothingtype(T), length(ps)), cx, ps, Δs)
end
function _accum_pairs!(grad, cx, ps, Δs)
  for i in eachindex(ps, Δs)
    (k, v), Δ = ps[i], Δs[i]
    accum_param(cx, v, Δ) === nothing || _accum_entry!(grad, k, Δ)
  end
  return grad
end

# The same for a cotangent `Δ` of a copy of `d`.
_accum_dict(cx, d, ::Nothing) = nothing
function _accum_dict(cx, d::AbstractDict, Δ)
  grad = grad_mut(cx, d, valtype(Δ))
  for (k, v) in Δ
    _accum_entry!(grad, k, v)
  end
  return grad
end

# A dict's gradient is tracked in the context cache keyed by the dict's *identity*
# (see `grad_mut`). The generic `deepcopy` adjoint (`ȳ -> (ȳ,)`) doesn't bridge that
# cache, so the gradient accumulated against the copy never reaches the original and
# is silently dropped (issue #1113). Route it back into the original's cache slot.
@adjoint function deepcopy(d::AbstractDict)
  deepcopy(d), ȳ -> (_accum_dict(__context__, d, ȳ),)
end

@_adjoint_keepthunks function getindex(d::AbstractDict, k)
  val = d[k]
  dict_getindex_pullback(Δ) = (_accum_entry(__context__, d, k, val, Δ), nothing)
  val, dict_getindex_pullback
end

# `get(d, k, default)`: routes the gradient back into the dict when the key is
# present, and into `default` otherwise. Without this rule Zygote would try to
# differentiate `Base.get`'s implementation, which reaches into `Dict` internals.
@_adjoint_keepthunks function get(d::AbstractDict, k, default)
  if haskey(d, k)
    val = d[k]
    return val, Δ -> (_accum_entry(__context__, d, k, val, Δ), nothing, nothing)
  else
    return default, Δ -> (nothing, nothing, Δ)
  end
end

# `get(default, d, k)` (the do-block form): like above, but `default` is a
# callable that is only evaluated -- and only differentiated through -- when the
# key is missing. See https://github.com/FluxML/Zygote.jl/issues/1610
@_adjoint_keepthunks function get(default::Base.Callable, d::AbstractDict, k)
  if haskey(d, k)
    val = d[k]
    return val, Δ -> (nothing, _accum_entry(__context__, d, k, val, Δ), nothing)
  else
    y, back = _pullback(__context__, default)
    return y, Δ -> (back(Δ)[1], nothing, nothing)
  end
end

@adjoint! function setindex!(d::AbstractDict, v, k)
  setindex!(d, v, k), function (_)
    grad = get(cache(__context__), d, nothing)
    (nothing, grad === nothing ? nothing : pop!(grad, k, nothing), nothing)
  end
end

# This rule behaves much like the getindex adjoint,
# just with an (internal) ordinal index instead of a key.
function _pullback(cx::AContext, ::typeof(iterate), d::Union{Dict,IdDict}, i...)
  iter = iterate(d, i...)
  function dict_iterate_pullback(Δ)
    (iter === nothing || Δ === nothing) && return
    k, v = iter[1]
    return (nothing, _accum_entry(cx, d, k, v, Δ[1][2]), nothing)
  end
  return iter, dict_iterate_pullback
end

# No gradient for keys, unless they are implicit parameters.
function _pullback(cx::AContext, ::typeof(iterate), ks::Base.KeySet, i...)
  iter = iterate(ks, i...)
  function keys_iterate_pullback(Δ)
    iter === nothing || Δ === nothing || accum_param(cx, iter[1], Δ[1])
    return nothing
  end
  return iter, keys_iterate_pullback
end

function _pullback(cx::AContext, ::typeof(iterate), vi::Base.ValueIterator{<:Dict}, i::Int)
  iter = iterate(vi, i)
  # Same as vi.dict.keys[i], but without reaching into Dict internals. Not in the pullback,
  # as by then the dict may have been rehashed.
  # Iterating the dict instead of keys() is to hit the rules above in nested AD.
  k = iter === nothing ? nothing : iterate(vi.dict, i)[1][1]
  function values_iterate_pullback(Δ)
    (iter === nothing || Δ === nothing) && return
    return (nothing, _values_cotangent(_accum_entry(cx, vi.dict, k, iter[1], Δ[1])), nothing)
  end
  return iter, values_iterate_pullback
end

# Channels

grad_mut(ch::Channel) = Channel(ch.sz_max)

@adjoint! function put!(ch::Channel, x)
  put!(ch, x), function (ȳ)
    x̄ = grad_mut(__context__, ch)
    dx = isopen(x̄) ? take!(x̄) : nothing
    (nothing, accum(dx, ȳ), nothing)
  end
end

@adjoint! function take!(ch::Channel)
  take!(ch), function (x̄)
    put!(grad_mut(__context__, ch), x̄)
    return
  end
end

# Build each `Task` around its final closure: since Julia 1.14 a task caches a
# specialization of its code at construction, so `t.code` must not be replaced.
# The tape of a differentiated task: the pullback of its code, how many times it was fetched
# in the forward pass, how many of those fetches the current reverse pass has yet to see, the
# cotangents of the fetches seen so far, and the task that runs the pullback. The pullback
# must run only once per reverse pass: it may hold mutating adjoints, such as the one of
# `put!`, which take the gradient out of a channel.
mutable struct TaskTape
  back
  nfetch::Int
  pending::Int
  ȳ
  backward::Union{Task,Nothing}
  lock::ReentrantLock
end
TaskTape(back) = TaskTape(back, 0, 0, nothing, nothing, ReentrantLock())

@adjoint! function Task(f)
  local t
  t = Task() do
    y, back = _pullback(__context__, f)
    cache(__context__)[t] = TaskTape(back)
    return y
  end
  t, function (_)
    tape = cache(__context__)[t]
    lock(() -> runadjoint!(tape, t), tape.lock)
    t̄ = fetch(tape.backward)
    # This is the task's last pullback in this reverse pass. Reset the tape for the next one,
    # which `jacobian`, or calling the result of `pullback` again, runs.
    lock(tape.lock) do
      tape.pending = tape.nfetch
      tape.ȳ = nothing
      tape.backward = nothing
    end
    t̄
  end
end

# Starts the backward pass of `t`, unless it has started already. It runs as its own task,
# so that the backward passes of several tasks run in parallel.
function runadjoint!(tape::TaskTape, t)
  tape.backward === nothing || return
  ȳ = tape.ȳ
  t̄ = Task(() -> tape.back(ȳ))
  t̄.sticky = t.sticky
  tape.backward = t̄
  schedule(t̄)
  return
end

# `wait` and `@sync` give no cotangent. A task that is never fetched starts its backward pass
# here, at the latest point it can. A task that is fetched leaves it to the last pullback of
# its fetches, which has all their cotangents. The pullback of `Task` starts it if neither did.
function waitadjoint(cx, t)
  tape = cache(cx)[t]
  lock(tape.lock) do
    tape.pending == 0 && runadjoint!(tape, t)
  end
end

function fetchadjoint(cx, t, ȳ)
  tape = cache(cx)[t]
  lock(tape.lock) do
    tape.ȳ = accum(tape.ȳ, ȳ)
    tape.pending -= 1
    tape.pending == 0 && runadjoint!(tape, t)
  end
end

# The cotangent of a task that was waited on or fetched. It carries nothing, since the
# gradient of the task's code reaches its inputs through the pullback of `Task` above. But
# it must not be `nothing`: the pullbacks of a broadcast, of `sum(f, xs)` or of a
# comprehension over many tasks would then skip that pullback, and drop the gradient (#1836).
struct TaskCotangent end
accum(::TaskCotangent, ::TaskCotangent) = TaskCotangent()

@adjoint! function wait(t::Task)
  wait(t), _ -> (waitadjoint(__context__, t); (TaskCotangent(),))
end

@adjoint! function fetch(t::Task)
  y = fetch(t)
  tape = cache(__context__)[t]
  lock(() -> (tape.nfetch += 1; tape.pending += 1), tape.lock)
  y, ȳ -> (fetchadjoint(__context__, t, ȳ); (TaskCotangent(),))
end

@adjoint! function Base.sync_end(refs)
  Base.sync_end(refs), _ -> foreach(t -> waitadjoint(__context__, t), refs)
end

# Need to hold onto the references here
@adjoint! function Base.sync_end(ch::Channel, args...)
  ch_copy = grad_mut(__context__, ch)
  dch = grad_mut(ch_copy)
  while !isempty(ch)
    i = take!(ch)
    put!(ch_copy, i)
    put!(dch, i)
  end
  Base.sync_end(ch_copy, args...), _ -> begin
    while !isempty(dch)
      t = take!(dch)
      waitadjoint(__context__, t)
    end
  end
end

# Make @sync work
# Safe as long as other kinds of mutation are disallowed
@adjoint push!(refs::Vector{Any}, t::Task) = push!(refs, t), _ -> nothing

# named tuple
@adjoint function pairs(t::NamedTuple{N}) where N

  pairs_namedtuple_pullback(dx::NamedTuple) = (dx.data,)

  pairs_namedtuple_pullback(dx::Tuple{}) = (NamedTuple(),)

  function pairs_namedtuple_pullback(Δ::Dict)
    t0 = map(zero, t)
    for (idx, v) in Δ
      ii = idx isa Integer ? idx : findfirst(==(idx), keys(t))
      t0 = NamedTuple{N}(Base.setindex((t0...,), v, ii))
    end
    return (t0,)
  end

  return pairs(t), pairs_namedtuple_pullback
end

# For merge between NamedTuple and Dict, we will just convert the Dict to a NamedTuple.
# and then call `pullback`, which should overall be pretty efficient code generated,
# and it avoids trying to AD the problematic generic `merge(::NamedTuple, ::iter)` method which uses `push!`.
function _pullback(cx::AContext, ::typeof(merge), a::NamedTuple, b::Dict{Symbol})
  res, back = _pullback(cx, merge, a, NamedTuple(b))
  return res, back ∘ unthunk_tangent
end

# Keyword arguments pretend to be a Dict, but are secretly wrapping a NamedTuple.
# We can treat them much the same, just with some plumbing to handle the extra `itr` field.
function _pullback(::AContext, ::typeof(getindex),
                   ps::Iterators.Pairs{<:Any,<:Any,<:Any,<:NamedTuple}, k)
  # So we don't close over kwarg values in the pullback
  data = map(_ -> nothing, NamedTuple(ps))
  function kwargs_getindex_pullback(Δ)
    dps = (data = Base.setindex(data, Δ, k), itr = nothing)
    return (nothing, dps, nothing)
  end
  return ps[k], kwargs_getindex_pullback
end

function _pullback(cx::AContext, ::typeof(literal_getindex),
                   ps::Iterators.Pairs{<:Any,<:Any,<:Any,<:NamedTuple}, ::Val{K}) where K
  val, gf_back = _pullback(cx, literal_getfield, NamedTuple(ps), Val(K))
  function kwargs_literal_getindex_pullback(Δ)
    dps = (data = gradindex(gf_back(Δ), 2), itr = nothing)
    return (nothing, dps, nothing)
  end
  return val, kwargs_literal_getindex_pullback
end

# Misc.
@adjoint function Base.getfield(p::Pair, i::Int)
    function pair_getfield_pullback(Δ)
        f, s = i == 1 ? (Δ, nothing) : (nothing, Δ)
        return (first=f, second=s), nothing
    end
    return getfield(p, i), pair_getfield_pullback
end

@adjoint Base.nameof(x::UnionAll) = nameof(x), _ -> (nothing,)

# Base.Fix1 and Base.Fix2: https://github.com/FluxML/Zygote.jl/issues/957
@adjoint function (g::Base.Fix1)(y)
    f = g.f
    x = g.x
    fallback_Fix1(y) = f(x, y)
    return _pullback(__context__, fallback_Fix1, y)
end
@adjoint function (g::Base.Fix2)(y)
    f = g.f
    x = g.x
    fallback_Fix2(y) = f(y, x)
    return _pullback(__context__, fallback_Fix2, y)
end

# Logging (`@warn`/`@info`/...): a logging macro expands to a chunk of purely
# side-effecting code with no meaningful gradient. Differentiating through its
# internals is at best wasted work and at worst broken -- e.g. on Julia 1.12 the
# atomic level load compiles to an `llvmcall` that errors inside a generated
# pullback. ChainRules already marks most of the machinery non-differentiable
# (`current_logger_for_env`, `shouldlog`, `handle_message`, ...); here we cover
# the pieces it misses so the whole logging statement is transparent to AD (the
# message still prints; the gradient just flows past it). The branch-heavy
# expansion also used to segfault Julia 1.12's codegen via a malformed `isdefined`
# node; that is fixed upstream in IRTools 0.4.19 (the compat bound above).
# See https://github.com/FluxML/Zygote.jl/issues/1662.
@non_differentiable Base.getindex(::Base.Threads.Atomic)
if isdefined(Base.CoreLogging, :handle_message_nothrow)
    @non_differentiable Base.CoreLogging.handle_message_nothrow(::Any...)
end

# Dynamic scopes, entered by `@with` and (since Julia 1.14) by `@sync`.
if isdefined(Core, :current_scope)
    @non_differentiable Core.current_scope()
    @non_differentiable Base.ScopedValues.Scope(::Any...)
end
if isdefined(Base, :default_cancel_token)
    @non_differentiable Base.default_cancel_token()
    @non_differentiable Base.CancellationTokenSource(::Any...)
    @non_differentiable Base.CancellationToken(::Any...)
end
