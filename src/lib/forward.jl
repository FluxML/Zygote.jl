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

# Zygote over `ForwardDiff.gradient(f, x)` or `ForwardDiff.derivative(f, x)` is ForwardDiff over
# ForwardDiff when `f` has no fields. Otherwise it is ForwardDiff over Zygote, so that gradients
# reach what `f` closes over, falling back to ForwardDiff over ForwardDiff if Zygote fails on `f`.
_pullback(cx::AContext, ::typeof(ForwardDiff.gradient), f, x) =
  _forwarddiff_pullback(cx, ForwardDiff.gradient, f, x)

_pullback(cx::AContext, ::typeof(ForwardDiff.derivative), f, x) =
  _forwarddiff_pullback(cx, ForwardDiff.derivative, f, x)

function _forwarddiff_pullback(cx::AContext, op, f::F, x) where F
  Base.issingletontype(F) && return _forwarddiff_fwdfwd(cx, op, f, x)
  y = op(f, x)
  function forwarddiff_pullback(Δ)
    Δ = unthunk_tangent(Δ)
    Δ === nothing && return nothing
    ∂ = try
      _forwarddiff_fwdrev(op, f, x, Δ)
    catch e
      e isa InterruptException && rethrow()
      @warn """Zygote failed to differentiate `f` in `ForwardDiff.$(nameof(op))(f, x)`, so it falls back to ForwardDiff over ForwardDiff,
      which cannot track gradients with respect to `f`. typeof(f) = $F""" exception=e maxlog=1 _id=hash(F)
      return _forwarddiff_fwdfwd(cx, op, f, x)[2](Δ)
    end
    return (nothing, ∂...)
  end
  return y, forwarddiff_pullback
end

function _forwarddiff_fwdfwd(cx::AContext, op, f, x)
  res, back = _pullback(cx, forwarddiff, x -> op(f, x), x)
  return res, back ∘ unthunk_tangent
end

_forwarddiff_fwdrev(::typeof(ForwardDiff.gradient), f, x, Δ) = _fwdrev(f, (x,), (Δ,), _sensitivity_seed)
_forwarddiff_fwdrev(::typeof(ForwardDiff.derivative), f, x, Δ) = _fwdrev(f, (x,), (one(x),), (T, y) -> Δ)

function _pullback(cx::AContext, ::typeof(ForwardDiff.jacobian), f::F, x) where F
  Base.issingletontype(F) || @warn """`ForwardDiff.jacobian(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.jacobian(f, x), x)
  return res, back ∘ unthunk_tangent
end

function _pullback(cx::AContext, ::typeof(ForwardDiff.hessian), f::F, x) where F
  Base.issingletontype(F) || @warn """`ForwardDiff.hessian(f, x)` within Zygote cannot track gradients with respect to `f`,
  and `f` appears to be a closure, or a struct with fields (according to `issingletontype(typeof(f))`).
  typeof(f) = $F""" maxlog=1 _id=hash(F)
  res, back = _pullback(cx, forwarddiff, x -> ForwardDiff.hessian(f, x), x)
  return res, back ∘ unthunk_tangent
end

## Forward over reverse: one ForwardDiff sweep through a Zygote gradient

struct FwdRevTag{F} end

# Tag on `f` and on the types of arguments and tangents, so that nested sweeps get distinct tags
_fwdrev_valtype(x::Real) = typeof(x)
_fwdrev_valtype(x::AbstractArray{<:Real}) = eltype(x)
_fwdrev_valtype(x::Union{AbstractArray,Tuple,NamedTuple}) = mapreduce(_fwdrev_valtype, promote_type, x; init = Bool)
_fwdrev_valtype(x) = Bool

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

# a tangent of zero value and partial `d`
_epsilon(::Type, ::Union{Nothing,AbstractZero}) = nothing
_epsilon(::Type{T}, d::Real) where {T} = _dualize(T, zero(d), d)
_epsilon(::Type{T}, d::AbstractArray{<:Real}) where {T} = broadcast(di -> _epsilon(T, di), d)
_epsilon(::Type{T}, d::Union{AbstractArray,Tuple,NamedTuple}) where {T} = map(di -> _epsilon(T, di), d)

_fwdrev_partial(::Type{T}, x::Real) where {T} = ForwardDiff.partials(T, x, 1)
_fwdrev_partial(::Type, ::AbstractArray{<:Union{AbstractFloat,Integer}}) = nothing
_fwdrev_partial(::Type{T}, x::AbstractArray{<:Real}) where {T} = broadcast(xi -> ForwardDiff.partials(T, xi, 1), x)
_fwdrev_partial(::Type{T}, x::Union{AbstractArray,Tuple,NamedTuple}) where {T} = map(xi -> _fwdrev_partial(T, xi), x)
_fwdrev_partial(::Type{T}, x::Base.RefValue) where {T} = Ref(_fwdrev_partial(T, x[]))
_fwdrev_partial(::Type, ::Union{Nothing,AbstractZero}) = nothing
_fwdrev_partial(::Type, x) = throw(ArgumentError("cannot extract ForwardDiff partials from $(typeof(x))"))

_sensitivity_seed(::Type{T}, y) where {T} = sensitivity(ForwardDiff.value(T, y))

# The pullback of `f` at `args .+ ε .* vs`, seeded with `seed(T, y)`, keeping the ε part:
# the derivative along `vs` of the gradient, for `f` itself and for each of `args`.
function _fwdrev(f, args::Tuple, vs::Tuple, seed)
  T = typeof(ForwardDiff.Tag(FwdRevTag{typeof(f)}(), _fwdrev_valtype((args, vs))))
  dargs = map((x, v) -> _dualize(T, x, v), args, vs)
  y, back = _pullback(Context(), f, dargs...)
  ∂ = unthunk_tangent(back(seed(T, y)))
  ∂ === nothing && return map(_ -> nothing, (f, args...))
  return map(d -> _fwdrev_partial(T, d), ∂)
end

# `f` runs again in the pullback: give it the same random numbers as in the forward pass
function _replay_rng(f, rng::AbstractRNG)
  current = copy(Random.default_rng())
  copy!(Random.default_rng(), rng)
  try
    return f()
  finally
    copy!(Random.default_rng(), current)
  end
end

"""
    nested_gradient(f, args...) -> Tuple

Returns the same as [`gradient(f, args...)`](@ref Zygote.gradient), for use inside a function
that Zygote differentiates again, such as a loss with a gradient penalty.

The outer derivative is computed by forward over reverse mode: one ForwardDiff sweep
through the Zygote gradient of `f`, instead of Zygote differentiating its own pullbacks.
This compiles much faster, and avoids rules whose pullbacks cannot be differentiated,
such as those that mutate arrays.
Gradients reach both `args` and what `f` closes over, such as the weights of a model.

`f` must return a real number, and accept `ForwardDiff.Dual` numbers in place of those in `args`,
which may be real numbers, arrays of them, or tuples and named tuples of these.
`f` runs again in the backward pass, starting from the same state of `Random.default_rng()`,
so that random draws such as a dropout mask are repeated. Other random number generators are not reset.
Within implicit `Params` this falls back to reverse over reverse.

See also [`nested_withgradient`](@ref Zygote.nested_withgradient), [`hvp`](@ref Zygote.hvp).

```jldoctest; setup=:(using Zygote)
julia> penalty(w, x) = sum(abs2, only(Zygote.nested_gradient(z -> sum(w .* z.^3) / 3, x)));

julia> Zygote.gradient(penalty, [1.0, 2.0], [1.0, 1.0])
([2.0, 4.0], [4.0, 16.0])
```
"""
nested_gradient(f, args...) = gradient(f, args...)

function _pullback(::Context{false}, ::typeof(nested_gradient), f, args...)
  rng = copy(Random.default_rng())
  grads = gradient(f, args...)
  function nested_gradient_pullback(Δ)
    vs = unthunk_tangent(Δ)
    (vs === nothing || all(isnothing, vs)) && return nothing
    ∂ = _replay_rng(() -> _fwdrev(f, args, vs, _sensitivity_seed), rng)
    return (nothing, ∂...)
  end
  return grads, nested_gradient_pullback
end

"""
    nested_withgradient(f, args...) -> (val, grad)

Returns the same as [`withgradient(f, args...)`](@ref Zygote.withgradient), and is differentiated
like [`nested_gradient`](@ref Zygote.nested_gradient).
"""
nested_withgradient(f, args...) = withgradient(f, args...)

function _pullback(::Context{false}, ::typeof(nested_withgradient), f, args...)
  rng = copy(Random.default_rng())
  res = withgradient(f, args...)
  function nested_withgradient_pullback(Δ)
    Δ = unthunk_tangent(Δ)
    Δ === nothing && return nothing
    Δval, vs = Δ.val, something(Δ.grad, map(_ -> nothing, args))
    (Δval === nothing && all(isnothing, vs)) && return nothing
    seed(T, y) = _withgradient_seed(T, y, Δval)
    ∂ = _replay_rng(() -> _fwdrev(f, args, vs, seed), rng)
    return (nothing, ∂...)
  end
  return res, nested_withgradient_pullback
end

# The seed `1 + ε Δ` adds the pullback of `Δ` to the derivative of the gradient
_withgradient_seed(::Type{T}, y, Δ) where {T} = _dualize(T, _sensitivity_seed(T, y), Δ)
function _withgradient_seed(::Type{T}, y::Tuple, Δ) where {T}
  Δ = something(Δ, map(_ -> nothing, y))
  return (_withgradient_seed(T, first(y), first(Δ)), map(d -> _epsilon(T, d), Base.tail(Δ))...)
end
_withgradient_seed(::Type{T}, y::NamedTuple{K}, Δ) where {T,K} =
  NamedTuple{K}(_withgradient_seed(T, Tuple(y), Δ === nothing ? nothing : Tuple(Δ)))

"""
    hvp(f, x, v)

Hessian-vector product `∑ⱼ ∂²f/∂x[i]∂x[j] * v[j]` for real-valued `f`, by forward over reverse mode:
one ForwardDiff sweep through the Zygote gradient of `f`. Returns `nothing` if `f` does not depend on `x`.
`x` and `v` may be real numbers, arrays of them, or tuples and named tuples of these.

```jldoctest; setup=:(using Zygote)
julia> Zygote.hvp(x -> x[1]^2 * x[2], [1.0, 2.0], [1.0, 0.0])
2-element Vector{Float64}:
 4.0
 2.0
```
"""
hvp(f, x, v) = _fwdrev(f, (x,), (v,), _sensitivity_seed)[2]
