using ForwardDiff
using ForwardDiff: Dual

seed(x::Real, ::Val) = Dual(x, true)

function seed(x, ::Val{N}, offset = 0) where N
  map(x, reshape(1:length(x), size(x))) do x, i
    Dual(x, ntuple(j -> j+offset == i, Val(N)))
  end
end
function seed!(xplus, x, ::Val{N}, offset) where N
  @assert size(x) == size(xplus)
  map!(xplus, x, reshape(1:length(x), size(x))) do x, i
    Dual(x, ntuple(j -> j+offset == i, Val(N)))
  end
end

extract(x::ForwardDiff.Dual) = x.value, [x.partials...]

function extract(xs::AbstractArray{ForwardDiff.Dual{T,V,N}}) where {T,V,N}
  J = similar(xs, V, N, length(xs))
  for i = 1:length(xs), j = 1:N
    J[j, i] = xs[i].partials.values[j]
  end
  return map(x -> x.value, xs), J
end

function forward_jacobian(f, x, ::Val{N}) where N
  y, _J = extract(f(seed(x, Val(N))))
  J = similar(_J, length(x), length(y))
  J[1:N,:] = _J
  offset = 0
  while offset + N < length(x)
    offset += N
    _, _J = extract(f(seed(x, Val(N), offset)))
    range = (1+offset):min(N+offset,length(x))
    J[range,:] = @view _J[range.-offset,:]
  end
  return y, J
end

function forward_jacobian(f, x; chunk_threshold = ForwardDiff.DEFAULT_CHUNK_THRESHOLD)
    chunk_size = min(length(x), chunk_threshold)
    forward_jacobian(f, x, Val(chunk_size))
end

vec_scalar(x) = vec(x)
vec_scalar(x::Real) = [x]
reshape_scalar(x, y) = reshape(y, size(x))
reshape_scalar(x::Real, y) = y[]

# very similar functions needed for diaghessian:

function extract_diag!(out, offset, xs::AbstractArray{ForwardDiff.Dual{T,V,N}}) where {T,V,N}
  for j in 1:min(N, length(xs)-offset)
    out[offset+j] = xs[offset+j].partials.values[j]
  end
end

function forward_diag(f, x::AbstractArray{T}, ::Val{N}) where {N,T}
  xplus = seed(x, Val(N))
  fx = f(xplus)
  out = similar(x, ForwardDiff.valtype(eltype(fx)))
  extract_diag!(out, 0, fx)
  offset = 0
  while offset + N < length(x)
    offset += N
    extract_diag!(out, offset, f(seed!(xplus, x, Val(N), offset)))
  end
  return map(y -> y.value, fx), out
end

function forward_diag(f, x::AbstractArray)
  if length(x) < ForwardDiff.DEFAULT_CHUNK_THRESHOLD
    forward_diag(f, x, Val(length(x)))
  else
    forward_diag(f, x, Val(ForwardDiff.DEFAULT_CHUNK_THRESHOLD))
  end
end

"""
    forwarddiff(f, x; chunk_threshold = ForwardDiff.DEFAULT_CHUNK_THRESHOLD) -> f(x)

Runs `f(x)` as usual, but instructs Zygote to differentiate `f` using forward
mode, rather than the usual reverse mode. The `chunk_threshold` argument controls
the maximum chunk size (c.f. ForwardDiff documentation).

Forward mode takes time linear in `length(x)` but only has constant memory
overhead, and is very efficient for scalars, so in some cases this can be a
useful optimisation.

```julia
julia> function pow(x, n)
         r = one(x)
         for i = 1:n
           r *= x
         end
         return r
       end
pow (generic function with 1 method)

julia> gradient(5) do x
         forwarddiff(x) do x
           pow(x, 2)
         end
       end
(10,)
```

Note that the function `f` will *drop gradients* for any closed-over values.

```julia
julia> gradient(2, 3) do a, b
         forwarddiff(a) do a
           a*b
         end
       end
(3, nothing)
```

This can be rewritten by explicitly passing through `b`, i.e.

```julia
gradient(2, 3) do a, b
  forwarddiff([a, b]) do (a, b)
    a*b
  end
end
```
"""
forwarddiff(f, x; chunk_threshold = ForwardDiff.DEFAULT_CHUNK_THRESHOLD) = f(x)

@adjoint function forwarddiff(f, x; chunk_threshold = ForwardDiff.DEFAULT_CHUNK_THRESHOLD)
  y, J = forward_jacobian(f, x; chunk_threshold = chunk_threshold)
  return y, ȳ -> (nothing, reshape_scalar(x, J * vec_scalar(ȳ)))
end

# Use this to allow second derivatives -- this is forward-over-forward,
# see  https://github.com/FluxML/Zygote.jl/issues/769  for a forward-over-reverse proposal
function _pullback(cx::AContext, ::typeof(ForwardDiff.gradient), f, x)
  F = typeof(f)
  Base.issingletontype(F) || @warn """`ForwardDiff.gradient(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.gradient(f, x), x)
  return res, back ∘ unthunk_tangent
end

function _pullback(cx::AContext, ::typeof(ForwardDiff.jacobian), f::F, x) where F
  Base.issingletontype(F) || @warn """`ForwardDiff.jacobian(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.jacobian(f, x), x)
  return res, back ∘ unthunk_tangent
end

function _pullback(cx::AContext, ::typeof(ForwardDiff.derivative), f::F, x) where F
  Base.issingletontype(F) || @warn """`ForwardDiff.derivative(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.derivative(f, x), x)
  return res, back ∘ unthunk_tangent
end

function _pullback(cx::AContext, ::typeof(ForwardDiff.hessian), f::F, x) where F
  Base.issingletontype(F) || @warn """`ForwardDiff.hessian(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.hessian(f, x), x)
  return res, back ∘ unthunk_tangent
end


## Forward over reverse: one ForwardDiff sweep through a Zygote pullback

struct FwdRevTag{F} end

# Tag on `f` and on the types of what is seeded and contracted, so that nested sweeps get distinct tags
_fwdrev_valtype(x::Real) = typeof(x)
_fwdrev_valtype(x::Complex) = typeof(real(x))
_fwdrev_valtype(x::AbstractArray{<:Real}) = eltype(x)
_fwdrev_valtype(x::AbstractArray{Complex{T}}) where {T<:Real} = T
_fwdrev_valtype(x::Union{AbstractArray,Tuple,NamedTuple}) = mapreduce(_fwdrev_valtype, promote_type, x; init = Bool)
_fwdrev_valtype(x) = Bool

_fwdrev_tag(f, xs...) = typeof(ForwardDiff.Tag(FwdRevTag{typeof(f)}(), _fwdrev_valtype(xs)))

# `hessian` and `forwarddiff` seed untagged duals: outside a sweep whose `f` or inputs hold them, inside any other
_has_untagged_dual(T::DataType) = (T <: Dual && T.parameters[1] === Nothing) || any(_has_untagged_dual, T.parameters)
_has_untagged_dual(T::Union) = _has_untagged_dual(T.a) || _has_untagged_dual(T.b)
_has_untagged_dual(T::UnionAll) = _has_untagged_dual(Base.unwrap_unionall(T))
_has_untagged_dual(_) = false
@generated _untagged_outside(::Type{F}, ::Type{V}) where {F,V} = _has_untagged_dual(F) || _has_untagged_dual(V)
ForwardDiff.:≺(::Type{Nothing}, ::Type{ForwardDiff.Tag{FwdRevTag{F},V}}) where {F,V} = _untagged_outside(F, V)
ForwardDiff.:≺(::Type{ForwardDiff.Tag{FwdRevTag{F},V}}, ::Type{Nothing}) where {F,V} = !_untagged_outside(F, V)

# `x + ε v`
_dualize(::Type, x, ::Union{Nothing,AbstractZero}) = x
function _dualize(::Type{T}, x::Real, v::Real) where {T}
  V = _dual_valtype(x, v)
  return Dual{T,V,1}(convert(V, x), ForwardDiff.Partials{1,V}((convert(V, v),)))
end
_dualize(::Type{T}, x::AbstractArray{<:Real}, v::AbstractArray) where {T} =
  broadcast((xi, vi) -> _dualize(T, xi, vi), x, v)
_dualize(::Type{T}, x::Union{AbstractArray,Tuple,NamedTuple}, v::Union{AbstractArray,Tuple,NamedTuple}) where {T} =
  map((xi, vi) -> _dualize(T, xi, vi), x, v)
_dualize(::Type, x, v) =
  throw(ArgumentError("cannot seed ForwardDiff.Dual numbers into $(typeof(x)) along $(typeof(v))"))

# keep the primal precision, unless the tangent is itself a Dual of an outer sweep
_dual_valtype(x::Real, ::Real) = typeof(float(x))
_dual_valtype(x::Real, v::Dual) = promote_type(typeof(float(x)), typeof(v))

# The partial along `T` of a number, or its value, also through the duals of a sweep that wraps this one
_fwdrev_partial1(::Type{T}, d::Dual{T}) where {T} = ForwardDiff.partials(d, 1)
_fwdrev_partial1(::Type{T}, d::Dual{S}) where {T,S} =
  ForwardDiff.:≺(T, S) ? _fwdrev_through(x -> _fwdrev_partial1(T, x), d) : ForwardDiff.partials(T, d, 1)
_fwdrev_partial1(::Type{T}, x) where {T} = ForwardDiff.partials(T, x, 1)
_fwdrev_value1(::Type{T}, d::Dual{T}) where {T} = ForwardDiff.value(d)
_fwdrev_value1(::Type{T}, d::Dual{S}) where {T,S} = ForwardDiff.:≺(T, S) ? _fwdrev_through(x -> _fwdrev_value1(T, x), d) : d
_fwdrev_value1(::Type{T}, x) where {T} = x
_fwdrev_through(g, d::Dual{S}) where {S} =
  Dual{S}(g(ForwardDiff.value(d)), ForwardDiff.Partials(map(g, ForwardDiff.partials(d).values)))

# A sweep's context collects the gradient of each mutable object that `f` uses in one Ref, while the tangent
# may hold copies of its contents. Found by walking the primal along the tangent, each object's partials
# go to its Ref in the outer context once, when all sweeps have succeeded (`_fwdrev_commit!`).
struct FwdRevMutables{C<:Context}
  cx::C
  inner::IdDict{Any,Any}     # object => its Ref in the sweep's context
  done::IdDict{Any,Nothing}  # objects done in this sweep
  partials::IdDict{Any,Any}  # object => partials of its gradient, over all sweeps
end
FwdRevMutables(cx::Context) = FwdRevMutables(cx, IdDict{Any,Any}(), IdDict{Any,Nothing}(), IdDict{Any,Any}())
FwdRevMutables(mut::FwdRevMutables, icx::Context) =
  FwdRevMutables(mut.cx, something(icx.cache, IdDict{Any,Any}()), IdDict{Any,Nothing}(), mut.partials)

function _fwdrev_commit!(mut::FwdRevMutables)
  for (x, dx) in mut.partials
    ref = grad_mut(mut.cx, x)
    ref[] = accum(ref[], dx)
  end
end

# Apply `g` to the numbers in a tangent `dx` of `x`
_fwdrev_map(g, mut, x, dx::Real) = g(dx)
_fwdrev_map(g, mut, x, dx::Complex) = complex(g(real(dx)), g(imag(dx)))
_fwdrev_map(g, mut, x, dx::AbstractArray{<:Number}) = broadcast(d -> _fwdrev_map(g, nothing, nothing, d), dx)
_fwdrev_map(g, mut, x, dx::AbstractThunk) = _fwdrev_map(g, mut, x, unthunk_tangent(dx))
_fwdrev_map(g, mut, x, ::Union{Nothing,AbstractZero,Symbol,AbstractString}) = nothing
function _fwdrev_map(g, mut, x, dx::Union{AbstractArray,Tuple,NamedTuple,RefValue})
  mut isa FwdRevMutables && ismutable(x) && get(mut.inner, x, nothing) isa RefValue || return _fwdrev_children(g, mut, x, dx)
  if !haskey(mut.done, x)
    mut.done[x] = nothing
    mut.partials[x] = accum(get(mut.partials, x, nothing), _fwdrev_children(g, mut, x, mut.inner[x][]))
  end
  return grad_mut(mut.cx, x)
end
function _fwdrev_map(g, mut, x, dx::ByRef)
  ref = mut isa FwdRevMutables && ismutable(x) ? get(mut.inner, x, nothing) : nothing
  return _fwdrev_map(g, mut, x, ref isa RefValue ? accum(ref, dx) : dx[])
end
_fwdrev_map(g, mut, x, dx) = throw(ArgumentError("cannot extract ForwardDiff values or partials from $(typeof(dx))"))

_fwdrev_children(g, mut, x, dx::NamedTuple{K}) where {K} =
  NamedTuple{K}(map((k, d) -> _fwdrev_map(g, mut, _fwdrev_child(x, k), d), K, values(dx)))
_fwdrev_children(g, mut, x, dx::Tuple) = ntuple(i -> _fwdrev_map(g, mut, _fwdrev_child(x, i), dx[i]), length(dx))
_fwdrev_children(g, mut, x, dx::AbstractArray) = x isa AbstractArray && axes(x) == axes(dx) ?
  map((xi, d) -> _fwdrev_map(g, mut, xi, d), x, dx) : map(d -> _fwdrev_map(g, mut, nothing, d), dx)
_fwdrev_children(g, mut, x, dx::RefValue) = Ref(_fwdrev_map(g, mut, x isa RefValue ? x[] : nothing, dx[]))
_fwdrev_children(g, mut, x, dx::AbstractThunk) = _fwdrev_children(g, mut, x, unthunk_tangent(dx))
_fwdrev_children(g, mut, x, dx) = _fwdrev_map(g, mut, nothing, dx)

_fwdrev_child(x, k::Symbol) = hasfield(typeof(x), k) && isdefined(x, k) ? getfield(x, k) : nothing
_fwdrev_child(x, i::Int) = x isa Tuple && i <= length(x) ? x[i] : nothing

_fwdrev_partial(::Type{T}, x, dx, mut = nothing) where {T} = _fwdrev_map(d -> _fwdrev_partial1(T, d), mut, x, dx)
_fwdrev_value(::Type{T}, dx) where {T} = _fwdrev_map(d -> _fwdrev_value1(T, d), nothing, nothing, dx)

# Random numbers with the element type of a sweep's duals, such as a dropout mask drawn like its input:
# the same numbers as for the values, so that a sweep sees those of the forward pass
const FwdRevDual = Dual{<:ForwardDiff.Tag{<:FwdRevTag}}
Random.rand(rng::AbstractRNG, ::Random.SamplerType{D}) where {D<:FwdRevDual} = D(rand(rng, ForwardDiff.valtype(D)))
Random.rand!(rng::AbstractRNG, A::AbstractArray{D}, ::Random.SamplerType{D}) where {D<:FwdRevDual} =
  A .= D.(rand!(rng, similar(A, ForwardDiff.valtype(D))))

## Jacobian-vector and vector-Jacobian products, differentiated by forward over reverse

"""
    jvp(f, x, v)

Jacobian-vector product `J * v`, the derivative of `f` at `x` along `v`,
from one evaluation of `f` on `ForwardDiff.Dual` numbers.

Zygote differentiates it by forward over reverse mode, with respect to `x`, `v`, and what `f` closes over,
such as the weights of a model. For a cotangent `w` of `J * v`, the Zygote pullback of `f` at the dual numbers,
seeded with `w`, gives `J' * w` for `v`, and its derivative along `v` for `x` and `f`.
This pullback is built in the forward pass, so `f` is not evaluated again.

`x` and `v` may be real numbers, arrays of them, or tuples and named tuples of these,
and `f` must accept `ForwardDiff.Dual` numbers in place of those in `x`.
Within implicit `Params`, `jvp` cannot be differentiated, nor can it be by reverse over reverse mode,
as in [`hessian_reverse`](@ref Zygote.hessian_reverse).

See also [`vjp`](@ref Zygote.vjp).

```jldoctest; setup=:(using Zygote)
julia> f(w, x) = w .* x .^ 2;

julia> Zygote.jvp(x -> f([1.0, 3.0], x), [1.0, 2.0], [1.0, 1.0])
2-element Vector{Float64}:
  2.0
 12.0

julia> Zygote.gradient(w -> sum(abs2, Zygote.jvp(x -> f(w, x), [1.0, 2.0], [1.0, 1.0])), [1.0, 3.0])
([8.0, 96.0],)
```
"""
function jvp(f, x, v)
  T = _fwdrev_tag(f, x, v)
  return _fwdrev_partial(T, nothing, f(_dualize(T, x, v)))
end

function _pullback(cx::Context{false}, ::typeof(jvp), f, x, v)
  T = _fwdrev_tag(f, x, v)
  icx = Context()
  y, back = _pullback(icx, f, _dualize(T, x, v))
  function jvp_pullback(Δ)
    w = unthunk_tangent(Δ)
    w === nothing && return nothing
    ∂f, ∂x = something(back(w), (nothing, nothing))
    mut = FwdRevMutables(FwdRevMutables(cx), icx)
    ∂ = (nothing, _fwdrev_partial(T, f, ∂f, mut), _fwdrev_partial(T, x, ∂x, mut), _fwdrev_value(T, ∂x))
    _fwdrev_commit!(mut)
    icx.cache = nothing  # a second call starts afresh
    return ∂
  end
  return _fwdrev_partial(T, nothing, y), jvp_pullback
end

# The sweep would miss the gradients of `Params` that `f` uses
_pullback(::Context{true}, ::typeof(jvp), f, x, v) =
  error("`Zygote.jvp` cannot be differentiated within implicit `Params`, use explicit gradients instead")

"""
    vjp(f, x, u)

Vector-Jacobian product `J' * u`, the same as `only(pullback(f, x)[2](u))`,
projected like [`gradient`](@ref Zygote.gradient).

Zygote differentiates it by forward over reverse mode, with respect to `x`, `u`, and what `f` closes over,
such as the weights of a model, instead of differentiating its own pullbacks. For a cotangent `v` of `J' * u`,
the Zygote pullback of `f` at `x + ε v` in `ForwardDiff.Dual` numbers, seeded with `u`, gives
the derivative of `J' * u` along `v` for `x` and `f`, and `J * v` for `u` from the output of `f`.

`x` and `u` may be real numbers, arrays of them, or tuples and named tuples of these,
and `f` must accept `ForwardDiff.Dual` numbers in place of those in `x`.
`f` runs again in the backward pass, replaying draws from `Random.default_rng()` and,
when CUDA is loaded and functional, `CUDA.default_rng()` on the active device.
See [`checkpointed`](@ref) for the scope of RNG replay.
Within implicit `Params` this falls back to reverse over reverse mode.
It cannot be differentiated by reverse over reverse mode, as in [`hessian_reverse`](@ref Zygote.hessian_reverse).

See also [`jvp`](@ref Zygote.jvp).

```jldoctest; setup=:(using Zygote)
julia> f(w, x) = w .* x .^ 2;

julia> Zygote.vjp(x -> f([1.0, 3.0], x), [1.0, 2.0], [1.0, 1.0])
2-element Vector{Float64}:
  2.0
 12.0

julia> Zygote.gradient(w -> sum(abs2, Zygote.vjp(x -> f(w, x), [1.0, 2.0], [1.0, 1.0])), [1.0, 3.0])
([8.0, 96.0],)
```
"""
function vjp(f, x, u)
  _, back = pullback(f, x)
  return only(_project_all((x,), back(u)))
end

function _pullback(cx::Context{false}, ::typeof(vjp), f, x, u)
  rng_state = _checkpoint_rng_state()
  function vjp_pullback(Δ)
    v = unthunk_tangent(Δ)
    v === nothing && return nothing
    return _with_checkpoint_rng(rng_state) do
      T = _fwdrev_tag(f, x, v, u)
      icx = Context()
      y, back = _pullback(icx, f, _dualize(T, x, v))
      ∂f, ∂x = something(back(u), (nothing, nothing))
      mut = FwdRevMutables(FwdRevMutables(cx), icx)
      ∂ = (nothing, _fwdrev_partial(T, f, ∂f, mut), _fwdrev_partial(T, x, ∂x, mut), _fwdrev_partial(T, nothing, y))
      _fwdrev_commit!(mut)
      ∂
    end
  end
  return vjp(f, x, u), vjp_pullback
end

"""
    hvp(f, x, v)

Hessian-vector product for a real-valued `f`, computed by one ForwardDiff sweep
through the Zygote gradient of `f`. Returns `nothing` if the gradient with respect
to `x` is `nothing`.

`x` and `v` may be real numbers, arrays of them, or tuples and named tuples of these.
`v` must match the structure of `x`, and `f` must accept `ForwardDiff.Dual` numbers
in place of those in `x`.

Zygote differentiates it with respect to `x`, `v`, and what `f` closes over, from one sweep
of the gradient of `f` at doubly nested `ForwardDiff.Dual` numbers. `f` runs again in the
backward pass, replaying draws from the default RNGs as [`vjp`](@ref Zygote.vjp) does.
Within implicit `Params`, `hvp` cannot be differentiated.

See also [`hessian`](@ref Zygote.hessian).

```jldoctest; setup=:(using Zygote)
julia> Zygote.hvp(x -> x[1]^2 * x[2], [1.0, 2.0], [1.0, 0.0])
2-element Vector{Float64}:
 4.0
 2.0
```
"""
function hvp(f, x, v)
  T = _fwdrev_tag(f, x, v)
  xd = _dualize(T, x, v)
  return _fwdrev_partial(T, nothing, only(gradient(f, xd)))
end

# For a cotangent `w` of `H * v`, one sweep of the gradient of `f` at `x + ε v + δ w` gives
# `H * w` for `v`, being symmetric, from its partial along `δ`, and the derivative of
# `w' * H * v` for `x` and `f` from its mixed partial along `ε` and `δ` (#1794).
function _pullback(cx::Context{false}, ::typeof(hvp), f, x, v)
  rng_state = _checkpoint_rng_state()
  function hvp_pullback(Δ)
    w = unthunk_tangent(Δ)
    w === nothing && return nothing
    return _with_checkpoint_rng(rng_state) do
      T = _fwdrev_tag(f, x, v)
      xd = _dualize(T, x, v)
      S = _fwdrev_tag(f, xd, w)
      icx = Context()
      y, back = _pullback(icx, f, _dualize(S, xd, w))
      ∂f, ∂x = something(back(sensitivity(y)), (nothing, nothing))
      mut = FwdRevMutables(FwdRevMutables(cx), icx)
      g = d -> _fwdrev_partial1(T, _fwdrev_partial1(S, d))
      ∂ = (nothing, _fwdrev_map(g, mut, f, ∂f), _fwdrev_map(g, mut, x, ∂x),
           _fwdrev_map(d -> _fwdrev_value1(T, _fwdrev_partial1(S, d)), nothing, nothing, ∂x))
      _fwdrev_commit!(mut)
      ∂
    end
  end
  return hvp(f, x, v), hvp_pullback
end

# The sweep would miss the gradients of `Params` that `f` uses
_pullback(::Context{true}, ::typeof(hvp), f, x, v) =
  error("`Zygote.hvp` cannot be differentiated within implicit `Params`, use explicit gradients instead")

## `ForwardDiff.derivative`, `ForwardDiff.gradient`, `ForwardDiff.jacobian` and `ForwardDiff.hessian` of a closure, differentiated by forward over reverse

_pullback(cx::Context{false}, op::typeof(ForwardDiff.derivative), f, x) = _forwarddiff_pullback(cx, op, f, x)
_pullback(cx::Context{false}, op::typeof(ForwardDiff.gradient), f, x) = _forwarddiff_pullback(cx, op, f, x)
_pullback(cx::Context{false}, op::typeof(ForwardDiff.jacobian), f, x) = _forwarddiff_pullback(cx, op, f, x)
_pullback(cx::Context{false}, op::typeof(ForwardDiff.hessian), f, x) = _forwarddiff_pullback(cx, op, f, x)

function _forwarddiff_pullback(cx, op, f::F, x) where F
  Base.issingletontype(F) && return _forwarddiff_fwdfwd(cx, op, f, x)
  rng_before = _checkpoint_rng_state()
  y = op(f, x)
  rng_state = rng_before == _checkpoint_rng_state() ? nothing : rng_before
  function forwarddiff_pullback(Δ)
    Δ = unthunk_tangent(Δ)
    Δ isa Union{Nothing,AbstractZero} && return nothing
    ∂ = try
      # Different chunks can sample different functions, which a single sweep cannot contract.
      if rng_state !== nothing && op !== ForwardDiff.derivative && !isempty(x) && ForwardDiff.chunksize(ForwardDiff.Chunk(x)) < length(x)
        throw(ArgumentError("ForwardDiff used a default RNG across multiple chunks"))
      end
      _forwarddiff_fwdrev(cx, op, f, x, Δ, rng_state)
    catch e
      e isa InterruptException && rethrow()
      @warn """Zygote cannot differentiate `ForwardDiff.$(nameof(op))(f, x)` by forward over reverse mode,
      and falls back to ForwardDiff over ForwardDiff, which cannot track gradients with respect to `f`.
      typeof(f) = $F""" exception=e maxlog=1 _id=hash((op, F))
      return _with_checkpoint_rng(() -> _forwarddiff_fwdfwd(cx, op, f, x)[2](Δ), rng_state)
    end
    ∂ === nothing && return nothing
    return (nothing, ∂...)
  end
  return y, forwarddiff_pullback
end

function _forwarddiff_fwdfwd(cx, op, f, x)
  res, back = _pullback(cx, forwarddiff, x -> op(f, x), x)
  return res, back ∘ unthunk_tangent
end

function _fwdrev_sweeps(sweep, indices, rng_state)
  return mapreduce(accum, indices; init = nothing) do i
    _with_checkpoint_rng(() -> sweep(i), rng_state)
  end
end

# The Zygote pullback of `f` at the duals `xd`, seeded with `seed(y)`, with `g` applied to the numbers of its tangents
function _fwdrev_sweep(seed, g, mut, f, x, xd)
  icx = Context()
  y, back = _pullback(icx, f, xd)
  ∂f, ∂x = something(back(seed(y)), (nothing, nothing))
  m = FwdRevMutables(mut, icx)
  return (_fwdrev_map(g, m, f, ∂f), _fwdrev_map(g, m, x, ∂x))
end

_fwdrev_onehot(x, j) = LinearIndices(x) .== j

function _forwarddiff_fwdrev(cx, ::typeof(ForwardDiff.derivative), f, x, Δ, rng_state)
  T = _fwdrev_tag(f, x, Δ)
  g = d -> _fwdrev_partial1(T, d)
  mut = FwdRevMutables(cx)
  ∂ = _with_checkpoint_rng(rng_state) do
    _fwdrev_sweep(_ -> Δ, g, mut, f, x, _dualize(T, x, one(x)))
  end
  _fwdrev_commit!(mut)
  return ∂
end

function _forwarddiff_fwdrev(cx, ::typeof(ForwardDiff.gradient), f, x, Δ, rng_state)
  T = _fwdrev_tag(f, x, Δ)
  g = d -> _fwdrev_partial1(T, d)
  mut = FwdRevMutables(cx)
  ∂ = _with_checkpoint_rng(rng_state) do
    _fwdrev_sweep(y -> sensitivity(_fwdrev_value1(T, y)), g, mut, f, x, _dualize(T, x, Δ))
  end
  _fwdrev_commit!(mut)
  return ∂
end

function _forwarddiff_fwdrev(cx, ::typeof(ForwardDiff.jacobian), f, x, Δ, rng_state)
  T = _fwdrev_tag(f, x, Δ)
  g = d -> _fwdrev_partial1(T, d)
  mut = FwdRevMutables(cx)
  ∂ = if size(Δ, 1) <= size(Δ, 2)
    # Row i: the pullback at `x + ε Δ[i, :]`, seeded at output i
    _fwdrev_sweeps(axes(Δ, 1), rng_state) do i
      _fwdrev_sweep(g, mut, f, x, _dualize(T, x, reshape(view(Δ, i, :), size(x)))) do y
        OneElement(one(ForwardDiff.valtype(T, eltype(y))), Tuple(CartesianIndices(y)[i]), axes(y))
      end
    end
  else
    # Column j: the pullback at `x + ε e_j`, seeded with Δ[:, j]
    _fwdrev_sweeps(axes(Δ, 2), rng_state) do j
      _fwdrev_sweep(y -> reshape(view(Δ, :, j), size(y)), g, mut, f, x, _dualize(T, x, _fwdrev_onehot(x, j)))
    end
  end
  _fwdrev_commit!(mut)
  return ∂
end

function _forwarddiff_fwdrev(cx, ::typeof(ForwardDiff.hessian), f, x, Δ, rng_state)
  T = _fwdrev_tag(f, x, Δ)
  mut = FwdRevMutables(cx)
  # Column j: the mixed partial of the Zygote gradient along Δ[:, j] and e_j
  ∂ = _fwdrev_sweeps(axes(Δ, 2), rng_state) do j
    xd = _dualize(T, x, reshape(view(Δ, :, j), size(x)))
    S = _fwdrev_tag(f, xd, Δ)
    g = d -> _fwdrev_partial1(T, _fwdrev_partial1(S, d))
    _fwdrev_sweep(sensitivity, g, mut, f, x, _dualize(S, xd, _fwdrev_onehot(x, j)))
  end
  _fwdrev_commit!(mut)
  return ∂
end
