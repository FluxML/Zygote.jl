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

grad_mut(d::AbstractDict) = Dict()
grad_mut(d::IdDict) = IdDict()

# TODO perhaps look up mutable gradients in `pullback`
function accum(a::AbstractDict, b::AbstractDict)
  a === b && return a # Mutating case
  return merge(a, b)
end

# A dict's gradient is tracked in the context cache keyed by the dict's *identity*
# (see `grad_mut`). The generic `deepcopy` adjoint (`ȳ -> (ȳ,)`) doesn't bridge that
# cache, so the gradient accumulated against the copy never reaches the original and
# is silently dropped (issue #1113). Route it back into the original's cache slot.
@adjoint function deepcopy(d::AbstractDict)
  deepcopy(d), function (ȳ)
    ȳ === nothing && return (nothing,)
    grad = grad_mut(__context__, d)
    for (k, v) in ȳ
      grad[k] = accum(get(grad, k, nothing), v)
    end
    return (grad,)
  end
end

@_adjoint_keepthunks function getindex(d::AbstractDict, k)
  val = d[k]
  function dict_getindex_pullback(Δ)
    accum_param(__context__, val, Δ) === nothing && return
    grad = grad_mut(__context__, d)
    grad[k] = accum(get(grad, k, nothing), Δ)
    return (grad, nothing)
  end
  val, dict_getindex_pullback
end

# `get(d, k, default)`: routes the gradient back into the dict when the key is
# present, and into `default` otherwise. Without this rule Zygote would try to
# differentiate `Base.get`'s implementation, which reaches into `Dict` internals.
@_adjoint_keepthunks function get(d::AbstractDict, k, default)
  if haskey(d, k)
    val = d[k]
    return val, function (Δ)
      accum_param(__context__, val, Δ) === nothing && return
      grad = grad_mut(__context__, d)
      grad[k] = accum(get(grad, k, nothing), Δ)
      return (grad, nothing, nothing)
    end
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
    return val, function (Δ)
      accum_param(__context__, val, Δ) === nothing && return
      grad = grad_mut(__context__, d)
      grad[k] = accum(get(grad, k, nothing), Δ)
      return (nothing, grad, nothing)
    end
  else
    y, back = _pullback(__context__, default)
    return y, Δ -> (back(Δ)[1], nothing, nothing)
  end
end

@adjoint! function setindex!(d::AbstractDict, v, k)
  setindex!(d, v, k), function (_)
    Δ = get(grad_mut(__context__, d), k, nothing)
    delete!(grad_mut(__context__, d), k)
    (nothing, Δ, nothing)
  end
end

# Adds the cotangents `dps` of the `collect`ed pairs `ps` of `d` to that of `d`, as `getindex` does.
function _accum_pairs(cx, d::AbstractDict, ps, dps)
  all(isnothing, dps) && return nothing
  return _accum_pairs!(grad_mut(cx, d), cx, ps, dps)
end
function _accum_pairs!(grad, cx, ps, dps)
  for i in eachindex(ps, dps)
    dps[i] === nothing && continue
    (k, v), (_, dv) = ps[i], dps[i]
    accum_param(cx, v, dv) === nothing && continue
    grad[k] = accum(get(grad, k, nothing), dv)
  end
  return grad
end

# This rule behaves much like the getindex adjoint,
# just with an (internal) ordinal index instead of a key.
function _pullback(cx::AContext, ::typeof(iterate), d::Union{Dict,IdDict}, i...)
  iter = iterate(d, i...)
  function dict_iterate_pullback(Δ)
    (iter === nothing || Δ === nothing) && return
    k, v = iter[1]
    _, dv = Δ[1]
    accum_param(cx, v, dv) === nothing && return
    grad = grad_mut(cx, d)
    grad[k] = accum(get(grad, k, nothing), dv)
    return (nothing, grad, nothing)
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
    v, dv = iter[1], Δ[1]
    accum_param(cx, v, dv) === nothing && return
    grad = grad_mut(cx, vi.dict)
    grad[k] = accum(get(grad, k, nothing), dv)
    return (nothing, (; dict = grad), nothing)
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
@adjoint! function Task(f)
  local t
  t = Task() do
    y, back = _pullback(__context__, f)
    cache(__context__)[t] = back
    return y
  end
  t, _ -> fetch(cache(__context__)[t])
end

function runadjoint(cx, t, ȳ = nothing)
  back = cache(cx)[t]
  t̄ = Task(() -> back(ȳ))
  t̄.sticky = t.sticky
  cache(cx)[t] = t̄
  schedule(t̄)
end

@adjoint! function wait(t::Task)
  wait(t), _ -> (runadjoint(__context__, t); nothing)
end

@adjoint! function fetch(t::Task)
  fetch(t), ȳ -> (runadjoint(__context__, t, ȳ); nothing)
end

@adjoint! function Base.sync_end(refs)
  Base.sync_end(refs), _ -> foreach(t -> runadjoint(__context__, t), refs)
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
      runadjoint(__context__, t)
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
