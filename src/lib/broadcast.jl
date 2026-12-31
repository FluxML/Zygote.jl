#                        .-'''-.                               _..._
#                       '   _    \         _______          .-'_..._''.
#  /|                 /   /` '.   \        \  ___ `'.     .' .'      '.\
#  ||                .   |     \  '         ' |--.\  \   / .'
#  ||        .-,.--. |   '      |  '        | |    \  ' . '                                     .|
#  ||  __    |  .-. |\    \     / /  __     | |     |  '| |                 __                .' |_
#  ||/'__ '. | |  | | `.   ` ..' /.:--.'.   | |     |  || |              .:--.'.         _  .'     |
#  |:/`  '. '| |  | |    '-...-'`/ |   \ |  | |     ' .'. '             / |   \ |      .' |'--.  .-'
#  ||     | || |  '-             `" __ | |  | |___.' /'  \ '.          .`" __ | |     .   | / |  |
#  ||\    / '| |                  .'.''| | /_______.'/    '. `._____.-'/ .'.''| |   .'.'| |// |  |
#  |/\'..' / | |                 / /   | |_\_______|/       `-.______ / / /   | |_.'.'.-'  /  |  '.'
#  '  `'-'`  |_|                 \ \._,\ '/                          `  \ \._,\ '/.'   \_.'   |   /
#                                 `--'  `"                               `--'  `"             `'-'

using Base.Broadcast
using Base.Broadcast: Broadcasted, AbstractArrayStyle, broadcasted, materialize

# There's a saying that debugging code is about twice as hard as writing it in
# the first place. So if you're as clever as you can be when writing code, how
# will you ever debug it?

# AD faces a similar dilemma: if you write code that's as clever as the compiler
# can handle, how will you ever differentiate it? Differentiating makes clever
# code that bit more complex and the compiler gives up, usually resulting in
# 100x worse performance.

# Base's broadcasting is very cleverly written, and this makes differentiating
# it... somewhat tricky.

# Utilities
# =========

# ChainRules already marks this non-differentiable,# But inference can still give up because of the Zygote -> CR wrapper layer.
# This has been desugared from the (deprecated) @nograd macro.
@inline function Zygote._pullback(::AContext, ::typeof(Broadcast.combine_styles), args...)
  dargs = ntuple(_ -> nothing, length(args) + 1)
  combine_styles_pullback(_) = dargs
  return Broadcast.combine_styles(args...), combine_styles_pullback
end

accum_sum(xs; dims = :) = reduce(accum, xs, dims = dims)
accum_sum(xs::AbstractArray; dims = :) =
  dims === (:) ? unbuffer(reduce(accum!!, xs)) : reduce(accum, xs; dims)

# Work around reducedim_init issue
# https://github.com/JuliaLang/julia/issues/31427
accum_sum(xs::Nothing; dims = :) = nothing
accum_sum(xs::AbstractArray{Nothing}; dims = :) = nothing
accum_sum(xs::AbstractArray{<:Number}; dims = :) = sum(xs, dims = dims)
accum_sum(xs::AbstractArray{<:AbstractArray{<:Number}}; dims = :) = sum(xs, dims = dims)
accum_sum(xs::Number; dims = :) = xs

# https://github.com/FluxML/Zygote.jl/issues/594
function Base.reducedim_init(::typeof(identity), ::typeof(accum), A::AbstractArray, region)
  Base.reducedim_initarray(A, region, nothing, Union{Nothing,eltype(A)})
end

function unbroadcast(x::AbstractArray, maybethunked_x̄)
  x̄ = unthunk_tangent(maybethunked_x̄)
  N = ndims(x̄)
  if length(x) == length(x̄)
    _project(x, x̄)  # ProjectTo handles reshape, offsets, structured matrices, row vectors
  else
    dims = ntuple(d -> size(x, d) == 1 ? d : ndims(x̄)+1, ndims(x̄))
    _project(x, accum_sum(x̄; dims = dims))
  end
end
unbroadcast(x::Number, x̄) = accum_sum(x̄)
unbroadcast(x::Tuple{<:Any}, x̄) = (accum_sum(x̄),)
unbroadcast(x::Base.RefValue, x̄) = (x=accum_sum(x̄),)
unbroadcast(x::Tuple, x̄) =  NTuple{length(x)}(length(x) == length(x̄) ? x̄ : accum_sum(x̄; dims=2:ndims(x̄))) # case length(x) > 1
unbroadcast(x::Tuple, x̄::Nothing) = nothing
# fixing issue #1184, not duplicate method, since the above allows for an empty tuple
unbroadcast(x::Tuple{<:Any}, x̄::Nothing) = nothing

unbroadcast(x::AbstractArray, x̄::Nothing) = nothing

# A lazy `Broadcasted` operand of an outer broadcast, as ChainRules' rules for `x .+ t` or
# `x .* t` with a tuple `t` return (#1755): reduced to its axes, as for an array of that size.
function unbroadcast(x::Broadcasted, maybethunked_x̄)
  x̄ = unthunk_tangent(maybethunked_x̄)
  sz = map(length, axes(x))
  size(x̄) == sz && return x̄
  dims = ntuple(d -> get(sz, d, 1) == 1 ? d : ndims(x̄) + 1, ndims(x̄))
  return reshape(accum_sum(x̄; dims = dims), sz)
end
unbroadcast(x::Broadcasted, x̄::Nothing) = nothing

# A scalar operand's cotangent is a reduction over the whole broadcast (a device-to-host
# copy on GPU) that is often unused, as for the literal in `x .+ 1f-5`, so defer it.
lazy_cotangent(x::Number, dx) = _deferred_cotangent(dx, false)
lazy_cotangent(x, dx) = dx()

# Given the broadcast's `Δ`, so is an array's, a new array that is unused for data such as
# the target in `ŷ .- y` (#1722). Not if it is a reduction, as the thunk would keep the
# larger `Δ` alive, maybe to the end of the reverse pass: it is then computed at once.
lazy_cotangent(x, Δ, dx) = lazy_cotangent(x, dx)
lazy_cotangent(x::AbstractArray, Δ, dx) = _deferred_cotangent(dx, length(x) != length(Δ))

# Memoized, as a thunk may be unthunked more than once, and of one type, computed or not.
function _deferred_cotangent(dx::D, now::Bool) where {D}
  T = Base.promote_op(dx)
  T === Union{} && return dx()
  # A thunk of `nothing` would get past the `nothing` checks of `@adjoint` pullbacks (#1779).
  T === Nothing && return nothing
  d = Deferred{T}(dx, 1)
  now && d()
  return Thunk(d)
end

# The cotangents of the generic path are computed, but a scalar's still needs a sum.
_lazy_unbroadcast(x, dx) = lazy_cotangent(x, () -> unbroadcast(x, dx))
_lazy_unbroadcast(x, ::Nothing) = nothing

# Nested AD cannot differentiate the construction of a `Thunk`, so evaluate eagerly.
function _pullback(cx::AContext, ::typeof(lazy_cotangent), x, dx)
  y, back = _pullback(cx, dx)
  lazy_cotangent_pullback(Δ) = (nothing, nothing, last_or_nothing(back(Δ)))
  return y, lazy_cotangent_pullback
end
function _pullback(cx::AContext, ::typeof(lazy_cotangent), x, Δ, dx)
  y, back = _pullback(cx, dx)
  lazy_cotangent_pullback(Δy) = (nothing, nothing, nothing, last_or_nothing(back(Δy)))
  return y, lazy_cotangent_pullback
end

# Split Reverse Mode
# ==================

# TODO: use DiffRules here. It's complicated a little by the fact that we need
# to do CSE, then broadcast-ify the expression so that the closure captures the
# right arrays.

"""
    BroadcastBack(back)

The pullback `back` of a broadcast with one array operand, such as `1 .- y`. Given the
deferred cotangent of an operand of a later broadcast, it returns thunks sharing one
evaluation of `back`, like `ScalarZBack`, so that neither is computed if those of its
operands are dropped too, as for data `y` (#1722). The thunks of rules, such as that of
`sum`, are mostly used, so are unthunked.
"""
struct BroadcastBack{F} <: Function
  back::F
end
(b::BroadcastBack)(Δ) = b.back(unthunk_tangent(Δ))
(b::BroadcastBack)(Δ::DeferredThunk) = defer_pullback(b.back ∘ unthunk_tangent, Δ)

# With more, one is usually a parameter, whose cotangent is needed, and deferring would make
# chains of small broadcasts ~50% slower.
broadcast_back(back, xs...) =
  count(x -> x isa AbstractArray, xs) > 1 ? back ∘ unthunk_tangent : BroadcastBack(back)

@_adjoint_keepthunks broadcasted(::typeof(+), xs::Numeric...) = broadcast(+, xs...),
  broadcast_back(ȳ -> (nothing, map(x -> lazy_cotangent(x, () -> unbroadcast(x, ȳ)), xs)...), xs...)

@_adjoint_keepthunks broadcasted(::typeof(-), x::Numeric, y::Numeric) = x .- y,
  broadcast_back(Δ -> (nothing, lazy_cotangent(x, () -> unbroadcast(x, Δ)),
                       lazy_cotangent(y, Δ, () -> _minus(unbroadcast(y, Δ)))), x, y)
@_adjoint_keepthunks broadcasted(::typeof(-), x::Numeric) = .-x,
  BroadcastBack(Δ -> (nothing, _minus(Δ)))
_minus(Δ) = -Δ
_minus(::Nothing) = nothing

@_adjoint_keepthunks broadcasted(::typeof(*), x::Numeric, y::Numeric) = x.*y,
  broadcast_back(Δ -> (nothing, lazy_cotangent(x, Δ, () -> unbroadcast(x, Δ .* conj.(y))),
                       lazy_cotangent(y, Δ, () -> unbroadcast(y, Δ .* conj.(x)))), x, y)
@adjoint broadcasted(::typeof(*), x::Number, y::AbstractArray{<:Number}) =
  _pullback(__context__, *, x, y)  # this uses dot(y,Δ) instead of sum(Δ .* conj.(y))
@adjoint broadcasted(::typeof(*), x::AbstractArray{<:Number}, y::Number) =
  _pullback(__context__, *, x, y)

@_adjoint_keepthunks function broadcasted(::typeof(/), x::Numeric, y::Numeric)
  res = x ./ y
  res, broadcast_back(Δ -> (nothing, lazy_cotangent(x, Δ, () -> unbroadcast(x, Δ ./ conj.(y))),
                            lazy_cotangent(y, Δ, () -> unbroadcast(y, .-Δ .* conj.(res ./ y)))), x, y)
end
@adjoint broadcasted(::typeof(/), x::AbstractArray{<:Number}, y::Number) =
  _pullback(__context__, /, x, y)

@adjoint function broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Numeric, exp::Val{p}) where p
  y = Base.literal_pow.(^, x, exp)
  y, ȳ -> (nothing, nothing, _pow_grad.(ȳ, _literal_pow_df.(x, Val(p))), nothing)
end

# The derivatives of `y = x^p`, with ChainRules' values at `x == 0`. `p * y / x` saves a
# second `^`; `p * x^(p - 1)` takes over where it fails: at `x == 0`, or if `y` overflows
# or underflows. A negative `x` has a real power only for integer `p`, and the derivative
# in `p` is then the real part of `y * log(complex(x))`: `log(abs(x))` can't throw.
function _pow_dx(x::Real, p::Real, y::Real)
  dx = p * y / x
  iszero(p) && return zero(dx)
  isfinite(dx) && !iszero(dx) ? dx : oftype(dx, p * float(x)^(p - 1))
end
function _pow_dp(x::Real, p::Real, y::Real)
  dp = y * log(abs(x))
  iszero(x) ? (p > 0 ? zero(dp) : oftype(dp, NaN)) : dp
end

# A runtime exponent misses the `literal_pow` rule, and would otherwise be differentiated
# per element (the CPU fallback can't use `Dual`s for `^`) or with a `Dual` exponent,
# whose partial is `NaN` for a negative `x` (the GPU path).
@_adjoint_keepthunks function broadcasted(::typeof(^), x::Numeric{<:Real}, p::Numeric{<:Real})
  y = x .^ p
  y, broadcast_back(ȳ -> (nothing, lazy_cotangent(x, ȳ, () -> unbroadcast(x, _pow_grad.(ȳ, _pow_dx.(x, p, y)))),
                          lazy_cotangent(p, ȳ, () -> unbroadcast(p, _pow_grad.(ȳ, _pow_dp.(x, p, y))))), x, p)
end

@adjoint broadcasted(::typeof(identity), x::Numeric) = x, Δ -> (nothing, Δ)

@adjoint function broadcasted(::typeof(tanh), x::Numeric)
  y = tanh.(x)
  y, ȳ -> (nothing, ȳ .* conj.(1 .- y.^2))
end

# Cheaper than the `Dual` path, which stores the derivative next to each value. No trig
# functions here: their `Dual`s compute `sin` and `cos` together, which is faster.
@adjoint function broadcasted(::typeof(exp), x::Numeric)
  y = exp.(x)
  y, ȳ -> (nothing, unbroadcast(x, ȳ .* conj.(y)))
end

@adjoint broadcasted(::typeof(log), x::Numeric) =
  log.(x), ȳ -> (nothing, unbroadcast(x, ȳ ./ conj.(x)))

@adjoint function broadcasted(::typeof(sqrt), x::Numeric)
  y = sqrt.(x)
  y, ȳ -> (nothing, unbroadcast(x, ȳ ./ (2 .* conj.(y))))
end

@adjoint function broadcasted(::typeof(inv), x::Numeric)
  y = inv.(x)
  y, ȳ -> (nothing, unbroadcast(x, .-ȳ .* conj.(y) .^ 2))
end

@adjoint broadcasted(::typeof(conj), x::Numeric) =
  conj(x), z̄ -> (nothing, conj(z̄))

@adjoint broadcasted(::typeof(real), x::Numeric) =
  real(x), z̄ -> (nothing, real(z̄))

@adjoint broadcasted(::typeof(imag), x::Numeric) =
  imag.(x), z̄ -> (nothing, im .* real.(z̄))

@adjoint broadcasted(::typeof(abs2), x::Numeric) =
  abs2.(x), z̄ -> (nothing, 2 .* real.(z̄) .* x)

# Each single-argument rule on `Numeric` is ambiguous with the generic `AbstractFill` one
# (array.jl), so list its function here to send `Fill`s to the latter (#1688).
for f in (:+, :-, :identity, :tanh, :exp, :log, :sqrt, :inv, :conj, :real, :imag, :abs2)
  @eval @adjoint broadcasted(::typeof($f), x::AbstractFill{<:Real}) = _broadcast_fill(__context__, $f, x)
end

@adjoint function broadcasted(::typeof(+), a::AbstractArray{<:Number}, b::Bool)
  y = b === false ? a : a .+ b
  y, Δ -> (nothing, Δ, nothing)
end
@adjoint function broadcasted(::typeof(+), b::Bool, a::AbstractArray{<:Number})
  y = b === false ? a : b .+ a
  y, Δ -> (nothing, nothing, Δ)
end

@adjoint function broadcasted(::typeof(-), a::AbstractArray{<:Number}, b::Bool)
  y = b === false ? a : a .- b
  y, Δ -> (nothing, Δ, nothing)
end
@adjoint function broadcasted(::typeof(-), b::Bool, a::AbstractArray{<:Number})
  b .- a, Δ -> (nothing, nothing, .-Δ)
end

@adjoint function broadcasted(::typeof(*), a::AbstractArray{<:Number}, b::Bool)
  if b === false
    zero(a), Δ -> (nothing, zero(Δ), nothing)
  else
    a, Δ -> (nothing, Δ, nothing)
  end
end
@adjoint function broadcasted(::typeof(*), b::Bool, a::AbstractArray{<:Number})
  if b === false
    zero(a), Δ -> (nothing, nothing, zero(Δ))
  else
    a, Δ -> (nothing, nothing, Δ)
  end
end

@adjoint broadcasted(::Type{T}, x::Numeric) where {T<:Number} =
  T.(x), ȳ -> (nothing, _project(x, ȳ),)
@adjoint broadcasted(::Type{T}, x::AbstractFill{<:Real}) where {T<:Number} =
  _broadcast_fill(__context__, T, x)


# Fix https://github.com/FluxML/Zygote.jl/issues/1399 by ensuring we avoid a lazier CR rule
# https://github.com/JuliaDiff/ChainRules.jl/blob/5855c10bdbe691fc07822752f5b5865b9cea44d3/src/rulesets/Base/broadcast.jl#L199
@_adjoint_keepthunks function broadcasted(::typeof(*), x::Numeric, y::Numeric, zs::Numeric...)
  y, back = _broadcast_generic(__context__, *, x, y, zs...)
  return y, Base.tail∘back
end

# General Fallback
# ================

# The fused reverse mode implementation is the most general but currently has
# poor performance. It works by flattening the broadcast and mapping the call to
# `_pullback` over the input.

# However, the core call
# broadcast(_pullback, (cx,), f, args...)
# is already 10x slower than a simple broadcast (presumably due to inlining
# issues, or something similar) and the other operations needed take it to about
# 100x overhead.

@generated inclen(::NTuple{N,Any}) where N = Val(N+1)

# Avoid hitting special cases for `Adjoint` etc.
_broadcast(f::F, x...) where F = materialize(broadcasted(f, x...))

collapse_nothings(xs::AbstractArray{Nothing}) = nothing
collapse_nothings(xs) = xs

_dual_purefun(::Type{F}) where {F<:Function} = Base.issingletontype(F)
_dual_purefun(::Type) = false
_dual_purefun(::Type{typeof(^)}) = false  # avoid DomainError from negative powers

_dual_safearg(x::Numeric{<:Real}) = true
_dual_safearg(x::Numeric{<:Complex}) = true
_dual_safearg(x::Ref{<:Numeric{<:Real}}) = true
_dual_safearg(x::Ref{<:Numeric{<:Complex}}) = true
_dual_safearg(x::Union{Type,Val,Symbol}) = true  # non-differentiable types
_dual_safearg(x) = false

@_adjoint_keepthunks broadcasted(::AbstractArrayStyle, f::F, args...) where {F} = _broadcast_generic(__context__, f, args...)
@inline function _broadcast_generic(__context__, f::F, args...) where {F}
  T = Broadcast.combine_eltypes(f, args)
  # Avoid generic broadcasting in two easy cases:
  if T == Bool
    return (f.(args...), _ -> nothing)
  elseif T <: Union{Real, Complex} && isconcretetype(T) && _dual_purefun(F) && all(_dual_safearg, args) && !isderiving() &&
      _dual_valtype(Broadcast.combine_eltypes(dual_function(f), args)) == T
    y, back = broadcast_forward(f, args...)
    return y, broadcast_back(back, args...)
  end
  len = inclen(args)
  y∂b = _broadcast((x...) -> _pullback(__context__, f, x...), args...)
  y = broadcast(first, y∂b)
  function ∇broadcasted(ȳ)
    dxs_zip = map(((_, pb), ȳ₁) -> pb(ȳ₁), y∂b, ȳ)
    getters = ntuple(i -> StaticGetter{i}(), len)
    dxs = map(g -> collapse_nothings(map(g, dxs_zip)), getters)
    (nothing, accum_sum(dxs[1]), map(_lazy_unbroadcast, args, Base.tail(dxs))...)
  end
  return y, broadcast_back(∇broadcasted, args...)
end

# A broadcast over only `Ref`s and scalars calls `f` on the contents of each `Ref`, so the
# pullback gets the cotangent of the contents. Wrap it as the cotangent of the `Ref` itself,
# like `unbroadcast(::Base.RefValue, x̄)` does for broadcasts over arrays (#1850).
_cotangent0(::Base.RefValue, dx) = dx === nothing ? nothing : (x = dx,)
_cotangent0(_, dx) = dx

@adjoint function broadcasted(::AbstractArrayStyle{0}, f, args...)
  y, ∂b = _broadcast((x...) -> _pullback(__context__, f, x...), args...)
  function ∇broadcasted0(ȳ)
    dxs = ∂b(ȳ)
    dxs === nothing && return nothing
    (nothing, dxs[1], map(_cotangent0, args, Base.tail(dxs))...)
  end
  y, ∇broadcasted0
end

# Use the `map` adjoint in this special case, which is the same but applies
# pullbacks in reverse order.
# This leaves regular `broadcast` technically incorrect when the broadcasted
# function is stateful.
# Look, I'm not proud of it, but this is extremely rare in practice.
# @adjoint function broadcasted(f, x)
#   ∇map(__context__, f, x)
# end

@adjoint! (b::typeof(broadcast))(f, args...) = _pullback(__context__, broadcasted, f, args...)

# Forward Mode -- necessary for CUDA, also used as a fast path above

import ForwardDiff
using ForwardDiff: Dual, Partials, value, partials

# The tag of the broadcast's `Dual`s. Their derivative is the innermost, so they go outside
# those of nested forward mode (`hessian`'s, tagged `Nothing`, or ForwardDiff's), which
# they would otherwise be mistaken for when `f` captures one (#1725).
struct BroadcastTag end
ForwardDiff.:≺(::Type, ::Type{BroadcastTag}) = true
ForwardDiff.:≺(::Type{BroadcastTag}, ::Type) = false
# Like `Nothing`, it can't be ordered against itself: ForwardDiff's fallback throws.
ForwardDiff.:≺(::Type{BroadcastTag}, ::Type{BroadcastTag}) =
  invoke(ForwardDiff.:≺, Tuple{Any, Any}, BroadcastTag, BroadcastTag)

# We do this because it ensures type stability so it compiles nicely on the gpu
# The val is needed for some type stability
# The Val{C} flag indicates whether any sibling argument is complex, so that
# all duals in a mixed real/complex broadcast get 2N partials.
# See https://github.com/FluxML/Zygote.jl/issues/1601
#     https://github.com/FluxML/Zygote.jl/issues/1461
@inline dual(x, i, ::Val{N}, ::Val{C}) where {N,C} = x
@inline dual(x::Bool, i, ::Val{N}, ::Val{false}) where {N} = x
@inline dual(x::Bool, i, ::Val{N}, ::Val{true}) where {N} = x
@inline dual(x::Real, i, ::Val{N}, ::Val{false}) where {N} = Dual{BroadcastTag}(x, ntuple(==(i), Val(N)))
@inline dual(x::Real, i, ::Val{N}, ::Val{true}) where {N} = Dual{BroadcastTag}(x, ntuple(==(i), Val(2N)))
# For complex since ForwardDiff.jl doesn't play nicely with complex numbers we
# construct a Complex dual number and tag the real and imaginary parts separately
@inline function dual(x::Complex{T}, i, ::Val{N}, ::Val{C}) where {T,N,C}
    re_dual = Dual{BroadcastTag}(real(x), ntuple(==(i), Val(2N)))
    im_dual = Dual{BroadcastTag}(imag(x), ntuple(==(N+i), Val(2N)))
    return Complex(re_dual, im_dual)
end

# ForwardDiff's derivative of `x^p` in `p` is `NaN` for `x < 0`, from `log(x)`, and `0 * NaN`
# for the partials of the other variables. Use ChainRules' derivatives, as on the CPU, and
# add each partial only where it is nonzero (`_pow_grad`), so that one doesn't spoil another.
@inline function Base.:^(x::Dual{BroadcastTag}, p::Dual{BroadcastTag})
  vx, vp = value(x), value(p)
  y = vx^vp
  dx, dp = _pow_dx(vx, vp, y), _pow_dp(oftype(y, vx), vp, y)
  ps = map((a, b) -> _pow_grad(dx, a) + _pow_grad(dp, b), partials(x).values, partials(p).values)
  return Dual{BroadcastTag}(y, Partials(ps))
end
@inline function _pow_dual_exponent(x, p::Dual{BroadcastTag})
  vp = value(p)
  y = x^vp
  dp = _pow_dp(oftype(y, x), vp, y)
  return Dual{BroadcastTag}(y, Partials(map(b -> _pow_grad(dp, b), partials(p).values)))
end
for R in (AbstractFloat, Irrational, Integer, Rational, Real, Dual)  # ForwardDiff's, for ambiguities
  @eval @inline Base.:^(x::$R, p::Dual{BroadcastTag}) = _pow_dual_exponent(x, p)
end
Base.:^(::Irrational{:ℯ}, p::Dual{BroadcastTag}) = exp(p)

_iscomplex(::Complex) = true
_iscomplex(_) = false

function dualize(args::Vararg{Any, N}) where {N}
    has_complex = Val(any(_iscomplex, args))
    ds = map(args, ntuple(identity, Val(N))) do x, i
        return dual(x, i, Val(N), has_complex)
    end
    return ds
end

@inline function dual_function(f::F) where F
    function (args::Vararg{Any,N}) where N
      ds = dualize(args...)
      return _dual_call(f, ds...)
    end
  end

# `Dual`s are right for these, and their cotangents differ from the rules' in form: rounding has none,
# which ends the backward pass there, not zeros.
const DualConstants = Union{typeof.((floor, ceil, round, trunc, sign, zero, one))...}

# `f` at the broadcast's `Dual`s, by its own scalar rule if it has one, which sees plain values:
# a `Dual` can take another branch, as `iszero(Dual(0, 1))` is `false` (#1814).
# Without `@inline`, Julia doesn't account for the partials being constants when it estimates the cost of
# `f`, and often doesn't inline it, so that the loop isn't vectorized (#1844).
@inline function _dual_call(f::F, args::Vararg{Any,N}) where {F,N}
  Base.issingletontype(F) && !(F <: DualConstants) && _can_strip_duals(args) || return @inline f(args...)
  rule = rrule(ZygoteRuleConfig(), f, map(_strip_dual, args)...)
  return rule === nothing || !(first(rule) isa Number) ? (@inline f(args...)) : _rule_dual(rule..., args)
end
# The gradient of a pullback calls it within itself. Julia 1.10 would stop inferring there, which
# fails to compile in a GPU kernel (#1827).
for m in methods(_dual_call)
  m.recursion_relation = (@nospecialize args...) -> true
end

@inline _rule_dual(y::Bool, back, args) = y
@inline _rule_dual(y::Real, back, args) = _with_partials(y, _rule_partials(back(one(y)), args))
@inline _rule_dual(y::Complex, back, args) =
  Complex(_with_partials(real(y), _rule_partials(back(one(y)), args)),
          _with_partials(imag(y), _rule_partials(back(im * one(y)), args)))

@inline _with_partials(y, ::Nothing) = y
@inline _with_partials(y, ps) = Dual{BroadcastTag}(y, Partials(map(p -> _partial_like(y, p), ps)))
# A rule's stray `Float64` constant shouldn't promote the value.
@inline _partial_like(y::T, p::AbstractFloat) where {T<:AbstractFloat} = convert(T, p)
@inline _partial_like(y, p) = p

# The partials of an output, given the cotangents `dxs` of the arguments for a unit one of it, or
# `nothing` if these are all `AbstractZero`s.
@inline _rule_partials(dxs, args) =
  _sum_partials(map((dx, x) -> _chain_partials(_rule_tangent(dx), x), Base.tail(dxs), args)...)
@inline _rule_tangent(dx) = unthunk(dx)
@inline _rule_tangent(::ChainRulesCore.NotImplemented) = NaN
@inline _chain_partials(dx, x) = _struct_partials(dx, x, _npartials(x))
@inline _chain_partials(dx, x::Dual{BroadcastTag}) = _scale_partials(real, dx, partials(x))
@inline _chain_partials(dx, x::Complex{<:Dual{BroadcastTag}}) =
  _sum_partials(_scale_partials(real, dx, partials(real(x))), _scale_partials(imag, dx, partials(imag(x))))
@inline _scale_partials(part, dx, ps) = map(p -> _pow_grad(part(dx), p), ps.values)
@inline _scale_partials(part, ::AbstractZero, ps) = nothing
@inline _struct_partials(dx, x, ::Nothing) = nothing
@inline _struct_partials(dx, x, ::Val{n}) where {n} = ntuple(i -> _dual_partial(dx, x, i), Val(n))
@inline _struct_partials(::AbstractZero, x, ::Val) = nothing

@inline _sum_partials() = nothing
@inline _sum_partials(a) = a
@inline _sum_partials(::Nothing, b, cs...) = _sum_partials(b, cs...)
@inline _sum_partials(a::Tuple, ::Nothing, cs...) = _sum_partials(a, cs...)
@inline _sum_partials(a::Tuple, b::Tuple, cs...) = _sum_partials(map(+, a, b), cs...)

# `abs` is non-differentiable at the origin. ForwardDiff/DiffRules pick the
# subgradient `1` there for real inputs, and produce `NaN` for complex inputs
# (`abs(z) == hypot(re, im)`, whose derivative is `0/0` at the origin). Both
# disagree with the ChainRules convention used everywhere else in Zygote, which
# is `0`. Route the forward-mode broadcast of `abs` (the GPU `sum(abs, x)` path,
# and `abs.(x)` on the CPU fast path) through a NaN-safe definition that matches.
# See https://github.com/FluxML/Zygote.jl/issues/1529
@inline dual_function(::typeof(abs)) = _abs_dualsafe ∘ only ∘ dualize

@inline function _abs_dualsafe(d::Dual{T}) where {T}
    v = value(d)
    return Dual{T}(abs(v), sign(v) * partials(d))
end
@inline function _abs_dualsafe(z::Complex{<:Dual{T}}) where {T}
    dr, di = reim(z)
    vr, vi = value(dr), value(di)
    a = hypot(vr, vi)
    s = iszero(a) ? zero(a) : inv(a)  # subgradient 0 at the origin
    return Dual{T}(a, (vr * s) * partials(dr) + (vi * s) * partials(di))
end


# The type of the values in a `T` of the broadcast's `Dual`s. That of `f`'s own values can differ, for an
# integer with floating-point partials, or if `Dual`s make `f` type unstable.
_dual_valtype(::Type{T}) where {T} = T
_dual_valtype(::Type{Dual{BroadcastTag,V,N}}) where {V,N} = V
_dual_valtype(::Type{Complex{Dual{BroadcastTag,V,N}}}) where {V,N} = Complex{V}

# Recursively strip the broadcast's `Dual`s from a value, descending into `Tuple`s and structs.
@inline _strip_dual(x::Dual{BroadcastTag}) = value(x)
@inline _strip_dual(x::Complex{<:Dual{BroadcastTag}}) = Complex(value(real(x)), value(imag(x)))

# Contract an incoming cotangent element `ȳ1` with the partials of the output element `o1` w.r.t. the
# i-th broadcast argument, descending into `Tuple`s and structs.
@inline _dual_partial(ȳ1::Number, o1::Dual{BroadcastTag}, i) = _times_partial(ȳ1, partials(o1, i))
@inline _dual_partial(ȳ1::Number, o1::Complex{<:Dual{BroadcastTag}}, i) =
  _times_partial(real(ȳ1), partials(real(o1), i)) + _times_partial(imag(ȳ1), partials(imag(o1), i))

# An infinite cotangent of a component doesn't spoil the gradient of the arguments that it doesn't depend on.
@inline _times_partial(ȳ1, p) = isfinite(ȳ1) ? ȳ1 * p : _pow_grad(ȳ1, p)

# Forward mode also differentiates w.r.t. the floating-point fields of `f` (e.g. variables
# captured by a closure), which the GPU path has no other way to reach (#1701), also when
# nested in tuples, structs or other closures, or `Dual`s of nested forward mode (#1725).
# Integer fields are left alone: as `Dual`s they would break `x^n`.
_float_leaf(::Type{<:Union{AbstractFloat, Dual}}) = true
_float_leaf(::Type{Complex{T}}) where {T} = _float_leaf(T)
_float_leaf(::Type) = false

# The floating-point leaves of a `T`, as a tree like its fields: a leaf is its type, a field
# without any is `nothing`. This and the next helpers work on types, for the generators below.
function _float_tree(T)
  _float_leaf(T) && return T
  (isconcretetype(T) && isstructtype(T) && !ismutabletype(T) && !(T <: Union{Real, AbstractRange})) ||
    return nothing
  ts = Any[_float_tree(fieldtype(T, i)) for i in 1:fieldcount(T)]
  return all(isnothing, ts) ? nothing : ts
end

_dual_leaftype(::Type{T}, n) where {T<:Real} = Dual{BroadcastTag, promote_type(T, Bool), n}
_dual_leaftype(::Type{Complex{T}}, n) where {T} = Complex{_dual_leaftype(T, n)}

# Give `params`, those of the variables `vars`, the values that turn the type `D` of a field into `S`.
function _match_params!(params, vars, D, S)
  k = findfirst(v -> v === D, vars)
  if k !== nothing
    params[k] = S
  elseif D isa Core.TypeofVararg  # as in an `NTuple{N,T}`
    isdefined(D, :T) && _match_params!(params, vars, D.T, S)
  elseif D isa DataType && S isa DataType && D.name === S.name && !isempty(D.parameters)
    n = length(D.parameters)
    foreach(i -> _match_params!(params, vars, D.parameters[min(i, n)], S.parameters[i]), eachindex(S.parameters))
  end
end

# The type of a `T` with fields of types `S`, valid when the type parameters of `T` determine those
# of the changed fields (as for closures), else `nothing`.
function _retype(T, S)
  T <: Tuple && return Tuple{S...}
  T <: NamedTuple && return NamedTuple{fieldnames(T), Tuple{S...}}
  W = T.name.wrapper
  vars, body = Any[], W
  while body isa UnionAll
    push!(vars, body.var)
    body = body.body
  end
  params = Any[T.parameters...]
  for (i, Si) in enumerate(S)
    Si == fieldtype(T, i) || _match_params!(params, vars, body.types[i], Si)
  end
  R = try W{params...} catch; return nothing end  # out of a parameter's bounds
  fieldtypes(R) == Tuple(S) || return nothing
  # An `Adjoint{T,<:SVector{3,T}}`, say, whose `T` is not that of its field any more.
  T <: AbstractArray && R !== T && eltype(R) === eltype(T) && return nothing
  return R
end

# With the leaves of `tree` as `Dual`s of `n` partials, the type of a copy of a `T`, and the
# tree of the leaves it can hold, whose nodes are `(type of the copy, children)`.
function _dual_plan(T, tree, n)
  tree === nothing && return T, nothing
  tree isa Type && return _dual_leaftype(T, n), T
  sub = [_dual_plan(fieldtype(T, i), tree[i], n) for i in eachindex(tree)]
  all(s -> s[2] === nothing, sub) && return T, nothing
  R = _retype(T, first.(sub))
  R === nothing && return T, nothing
  return R, (R, Any[last(s) for s in sub])
end

_dual_leaves(t) = t === nothing ? Any[] : t isa Type ? Any[t] : reduce(vcat, map(_dual_leaves, t[2]))
_dual_shape(t) = t isa Tuple ? map(_dual_shape, t[2]) : t

# The tree of the leaves of `F` that a copy can hold as `Dual`s, and their number of partials,
# which only the type parameters' bounds could make depend on each other.
function _dual_plan(F)
  tree = _float_tree(F)
  tree === nothing && return nothing, nothing, 0
  _, kept = _dual_plan(F, tree, 0)
  ls = _dual_leaves(kept)
  n = any(T -> T <: Complex, ls) ? 2 * length(ls) : length(ls)
  _, kept′ = _dual_plan(F, tree, n)
  return tree, (_dual_shape(kept′) == _dual_shape(kept) ? kept′ : nothing), n
end

# The paths, as in `f.a.b` or `f.t[1]`, to the leaves of `tree` not in `kept`.
function _lost_leaves(T, tree, kept, path, out = String[])
  tree === nothing && return out
  if tree isa Type
    kept === nothing && push!(out, path)
  else
    for i in eachindex(tree)
      p = T <: Tuple ? "$path[$i]" : "$path.$(fieldname(T, i))"
      _lost_leaves(fieldtype(T, i), tree[i], kept === nothing ? nothing : kept[2][i], p, out)
    end
  end
  return out
end

_construct(R, fs) = R <: Tuple ? :(($(fs...),)) : R <: NamedTuple ? :($R(($(fs...),))) :
  :(__splatnew__($R, ($(fs...),)))

# A copy of `ex` with `leaf(x)` in place of each leaf `x` in the tree `t` of a `_dual_plan`.
_rebuild(leaf, ex, t) = t === nothing ? ex : t isa Type ? leaf(ex) :
  _construct(t[1], [_rebuild(leaf, :(getfield($ex, $i)), c) for (i, c) in enumerate(t[2])])

# A copy of `f` with its floating-point leaves as `Dual`s where it can hold them (`f` itself if
# nowhere), or `nothing` if it has none.
@generated function _dualize_fields(f::F) where {F}
  tree, kept, n = _dual_plan(F)
  tree === nothing && return nothing
  ls = _dual_leaves(kept)
  N, C = Val(length(ls)), Val(n > length(ls))
  k = 0
  return _rebuild(ex -> :(dual($ex, $(k += 1), $N, $C)), :f, kept)
end

# Likewise, with all of the `n` partials zero (`f` itself if it has no leaves, or `n` is `nothing`).
@generated _zero_duals(f::F, ::Val{n}) where {F, n} =
  _rebuild(ex -> :(_zero_dual($ex, Val(n))), :f, last(_dual_plan(F, _float_tree(F), n)))
_zero_duals(f, ::Nothing) = f
@inline _zero_dual(x::Real, ::Val{n}) where {n} = Dual{BroadcastTag}(x, ntuple(_ -> false, Val(n)))
@inline _zero_dual(x::Complex, n) = Complex(_zero_dual(real(x), n), _zero_dual(imag(x), n))

# The leaves of `f` that `_dualize_fields(f)` turns into `Dual`s, in the order of their partials.
@generated function _dual_leaf_values(f::F) where {F}
  _, kept, _ = _dual_plan(F)
  exs = Any[]
  walk(ex, t) = t === nothing ? nothing : t isa Type ? push!(exs, ex) :
    foreach(((i, c),) -> walk(:(getfield($ex, $i)), c), enumerate(t[2]))
  walk(:f, kept)
  return :(($(exs...),))
end

# The cotangent of an `F`, given those of the leaves of `_dual_leaf_values`: a `NamedTuple` for a struct,
# but an array or a number for one, as an `SVector`.
@generated function _dual_leaves_tangent(::Type{F}, grads) where {F}
  _, kept, _ = _dual_plan(F)
  k = 0
  function build(T, t)  # and its type
    t === nothing && return nothing, Nothing
    t isa Type && (k += 1; return :(grads[$k]), fieldtype(grads, k))
    fs = [build(fieldtype(T, i), c) for (i, c) in enumerate(t[2])]
    S = map(last, fs)
    R = T <: Tuple ? Tuple{S...} :
      T <: Union{AbstractArray, Number} && !(Nothing in S) ? _retype(T, S) : nothing
    R === nothing && (R = NamedTuple{fieldnames(T), Tuple{S...}})
    return _construct(R, map(first, fs)), R
  end
  return first(build(F, kept))
end

# With `all`, all the leaves, as when calling `f` with `Dual`s fails.
@generated function _lost_dual_leaves(::Type{F}, ::Val{all}, ::Val{name}) where {F, all, name}
  tree, kept, _ = _dual_plan(F)
  return Tuple(_lost_leaves(F, tree, all ? nothing : kept, string(name)))
end

@noinline function _warn_lost_dual_leaves(f, F, lost, failed)
  role() = f isa F ? "`f::$F` is broadcast over a GPU array" :
    "`x::$F` is an element of an argument of a function `f::$(typeof(f))` broadcast over a GPU array"
  why = F isa Union ? "the elements are of several types" : failed ?
    "calling `f` with `ForwardDiff.Dual`s in their place fails, e.g. at a type assertion or `Float32(x)`" :
    "`ForwardDiff.Dual`s don't fit in a field of a concrete type, unlike one typed by a type parameter"
  @warn """Zygote returns `nothing` for the gradient with respect to $(join(lost, ", ")), where \
           $(role()), as forward mode can't differentiate them: $why.""" maxlog=1 _id=Symbol(:dual_leaves_, objectid((typeof(f), F)))
end

@inline _field_partial(ȳ1, o1, ::Real, i, n) = _dual_partial(ȳ1, o1, i)
@inline _field_partial(ȳ1, o1, ::Complex, i, n) = Complex(_dual_partial(ȳ1, o1, i), _dual_partial(ȳ1, o1, n + i))

# Structs
# -------

# Likewise, the elements of the arguments and of the output can be structs with numbers in their fields,
# such as a tuple, an `SVector` or a `NamedTuple` (#1116).

# The number of partials of the broadcast's `Dual`s in the fields of a `T`, or `nothing` without any.
function _dual_npartials(T::Type)
  T isa DataType && isbitstype(T) || return nothing
  T <: Dual{BroadcastTag} && return ForwardDiff.npartials(T)
  T <: Real && return nothing
  for S in fieldtypes(T)
    n = _dual_npartials(S)
    n === nothing || return n
  end
  return nothing
end
@generated _npartials(x) = (n = _dual_npartials(x); n === nothing ? nothing : Val(n))
@generated _has_dual(::Type{T}) where {T} = _dual_npartials(T) !== nothing

# A `T` with plain values in place of the `Dual`s, or `nothing` if it can't hold them.
function _strip_type(T)
  _dual_npartials(T) === nothing && return T
  T <: Union{Real, Complex} && return _dual_valtype(T)
  S = map(_strip_type, fieldtypes(T))
  return any(isnothing, S) ? nothing : _retype(T, S)
end
@generated _can_strip_duals(args::Tuple) = all(T -> _strip_type(T) !== nothing, fieldtypes(args))
# The code for a value `ex` of type `T`. It has no recursive calls, which Julia 1.10 doesn't infer.
_strip_expr(T, ex) = _dual_npartials(T) === nothing ? ex : T <: Union{Real, Complex} ? :(_strip_dual($ex)) :
  _construct(_strip_type(T), [_strip_expr(fieldtype(T, i), :(getfield($ex, $i))) for i in 1:fieldcount(T)])
@generated _strip_dual(x) = _strip_type(x) === nothing ? :x : _strip_expr(x, :x)

# Whether a `Dual` in `x` has a nonzero `j`-th partial.
_has_partial_expr(T, ex) = _dual_npartials(T) === nothing ? false : T <: Dual ? :(!iszero(partials($ex, j))) :
  foldr((a, b) -> :($a || $b), (_has_partial_expr(fieldtype(T, i), :(getfield($ex, $i))) for i in 1:fieldcount(T)); init = false)
@generated _has_partial(x, j) = _has_partial_expr(x, :x)

# The cotangent of a struct has those of its fields, by name. That of an array can also be another array.
function _partial_expr(Y, O, ȳ1, o1)
  (_dual_npartials(O) === nothing || Y <: Union{Nothing, AbstractZero}) && return false
  Y <: Union{Real, Complex} && O <: Union{Real, Complex} && return :(_dual_partial($ȳ1, $o1, i))
  Y <: Tangent && return _partial_expr(Y.parameters[2], O, :(ChainRulesCore.backing($ȳ1)), o1)
  if (Y <: NamedTuple || Base.typename(Y) === Base.typename(O)) && fieldnames(Y) ⊆ fieldnames(O)
    ds = (_partial_expr(fieldtype(Y, k), fieldtype(O, k), :(getfield($ȳ1, $(QuoteNode(k)))), :(getfield($o1, $(QuoteNode(k)))))
          for k in fieldnames(Y))
    return foldl((a, b) -> :($a + $b), ds; init = false)
  end
  Y <: AbstractArray && O <: AbstractArray && return :(_dual_partial_elements($ȳ1, $o1, i))
  return :(throw(ArgumentError("mismatched cotangent")))  # before the kernel, by `_contract_broadcast`
end
@generated _dual_partial(ȳ1, o1, i) = _partial_expr(ȳ1, o1, :ȳ1, :o1)
@inline function _dual_partial_elements(ȳ1, o1, i)
  k1, ks = Iterators.peel(eachindex(ȳ1, o1))
  return foldl((acc, k) -> acc + _dual_partial(ȳ1[k], o1[k], i), ks; init = _dual_partial(ȳ1[k1], o1[k1], i))
end

# Whether `T`s have no floating-point numbers, so that the gradient of a broadcast returning them is zero.
_discrete_type(T) = T isa Union ? _discrete_type(T.a) && _discrete_type(T.b) :
  isbitstype(T) && !_float_leaf(T) && all(_discrete_type, fieldtypes(T))
@generated _is_discrete(::Type{T}) where {T} = _discrete_type(T)

# The lazy broadcast over the output's cotangent and `args` of a `g` contracting it with the output's partials.
function _contract_broadcast(g, f, ȳ, args...)
  ȳs = _is_element(ȳ, args...) ? Ref(ȳ) : ȳ
  _check_contraction(g, f, ȳs, args...)
  return Broadcast.broadcasted(g, ȳs, args...)
end
# Whether `ȳ` is the cotangent of a single struct, returned by a broadcast over 0-dim arrays.
_is_element(ȳ, args...) = !(ȳ isa Number) && Broadcast.combine_axes(args...) === ()
_check_contraction(g, f, ȳ, args...) =
  isconcretetype(Broadcast.combine_eltypes(g, (ȳ, args...))) || throw(ArgumentError(
    "cannot pull back a cotangent with elements of type $(eltype(ȳ)) through the broadcast of `$f` over a " *
    "GPU array, whose elements are of type $(Broadcast.combine_eltypes(f, args))"))
@non_differentiable _is_element(::Any...)
@non_differentiable _check_contraction(::Any...)

@noinline _throw_not_dualizable(f, args...) = throw(ArgumentError(
  "cannot differentiate the broadcast of `$f` over a GPU array, whose elements are of type " *
  "$(Broadcast.combine_eltypes(f, args)): calling `f` with `ForwardDiff.Dual`s fails, e.g. as they don't fit " *
  "in a field of a concrete type, nor next to a plain number in fields of one type. If its gradient isn't " *
  "needed, wrap it in `ChainRulesCore.ignore_derivatives`"))

_struct_with_floats(T) = T isa Union ? _struct_with_floats(T.a) || _struct_with_floats(T.b) :
  !(T <: Union{Real, Complex}) && _float_tree(T) !== nothing
@generated _has_float_fields(x) = _struct_with_floats(eltype(x))

# `f` with `Dual`s for the numbers in its arguments, as in `dual_function`, or in the fields of the `i`-th
# of `(f, args...)`. With `all`, the other floating-point numbers are `Dual`s with zero partials, as the
# fields of a struct may need to be of one type.
_struct_dual_function(f::F, ::Nothing) where {F} = function (args::Vararg{Any,N}) where {N}
  ds = dualize(args...)
  n = _npartials(ds)
  return _dual_call(_zero_duals(f, n), map((x, d) -> x isa Number ? d : _zero_duals(x, n), args, ds)...)
end
_struct_dual_function(f::F, ::Val{i}, ::Val{all}) where {F, i, all} = function (args::Vararg{Any,N}) where {N}
  fargs = (f, args...)
  d = _dualize_fields(fargs[i])
  n = all ? _npartials(d) : nothing
  return _dual_call(ntuple(j -> j == i ? d : _zero_duals(fargs[j], n), Val(N + 1))...)
end

# The first of these functions that works for a broadcast over `args`, if any.
_first_dualizable(args, f, g) = isconcretetype(Broadcast.combine_eltypes(f, args)) ? f : g

# The cotangents of the `leaves`, given that of the output `o1`. (`map` isn't inferred for 32 or more.)
@generated _leaf_cotangents(ȳ1, o1, leaves::NTuple{N,Any}) where {N} =
  Expr(:tuple, (:(ProjectTo(leaves[$i])(_field_partial(ȳ1, o1, leaves[$i], $i, N))) for i in 1:N)...)

# The cotangent of the `i`-th of `(f, args...)`, `f` or an argument whose elements are structs, through
# `Dual`s in its fields only, so that their partials and those of the arguments never mix.
function _dual_fields_grad(::Val{i}, ȳ, f, args...) where {i}
  x = (f, args...)[i]
  X = i == 1 ? typeof(f) : eltype(x)
  X isa Union && return _warn_lost_dual_leaves(f, X, ("x",), true)
  df = _first_dualizable(args, _struct_dual_function(f, Val(i), Val(false)), _struct_dual_function(f, Val(i), Val(true)))
  T = Broadcast.combine_eltypes(df, args)
  failed = !isconcretetype(T)
  lost = _lost_dual_leaves(X, Val(failed), Val(i == 1 ? :f : :x))
  isempty(lost) || _warn_lost_dual_leaves(f, X, lost, failed)
  (failed || !_has_dual(T)) && return nothing
  leaves(ȳ1, xs...) = _leaf_cotangents(ȳ1, df(xs...), _dual_leaf_values((f, xs...)[i]))
  ds() = _contract_broadcast(leaves, f, ȳ, args...)
  i == 1 && return _dual_leaves_tangent(X, _sum_leaves(ds(), :))
  return lazy_cotangent(x, ȳ, () -> _unbroadcast_leaves(x, ds()))
end

# Like `unbroadcast`, from a lazy broadcast `ds` of the cotangents of the leaves of `x`'s elements.
_unbroadcast_leaves(x::AbstractArray, ds) = _unbroadcast_leaves(eltype(x), axes(x), ds)
_unbroadcast_leaves(x::Tuple, ds) = Tuple(Array(_unbroadcast_leaves(eltype(x), axes(x), ds)))
_unbroadcast_leaves(x::Number, ds) = _dual_leaves_tangent(typeof(x), _sum_leaves(ds, :))
_unbroadcast_leaves(x::Tuple{Any}, ds) = (_dual_leaves_tangent(eltype(x), _sum_leaves(ds, :)),)
_unbroadcast_leaves(x::Base.RefValue, ds) = (x = _dual_leaves_tangent(eltype(x), _sum_leaves(ds, :)),)
function _unbroadcast_leaves(::Type{E}, axs, ds) where {E}
  dims = Tuple(d for d in 1:ndims(ds) if d > length(axs) || length(axs[d]) == 1)
  prod(length, axs; init = 1) == length(ds) || (ds = _sum_leaves(ds, dims))
  return reshape(Base.broadcast_preserving_zero_d(d -> _dual_leaves_tangent(E, d), ds), axs)
end

# The sum of tuples of numbers.
function _sum_leaves(ds, dims)
  bc = Broadcast.instantiate(ds)
  # faster, as `+` is known to commute
  dims isa Colon && _bc_eltype(bc) <: Tuple{Any} &&
    return (sum(Broadcast.instantiate(Broadcast.broadcasted(first, bc))),)
  return mapreduce(identity, _add_leaves, bc; dims, init = _zero_leaves(_bc_eltype(bc)))
end
_add_leaves(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N} = ntuple(i -> a[i] + b[i], Val(N))
_bc_eltype(bc::Broadcasted) = Broadcast.combine_eltypes(bc.f, bc.args)
@generated _zero_leaves(::Type{T}) where {T} = Expr(:tuple, (:(zero($S)) for S in fieldtypes(T))...)

# As the field of a closure, a type is not `isbits`, so `dual_function(T)` can't run on a GPU (#1528).
struct Constructor{T} <: Function end
(::Constructor{T})(args...) where {T} = T(args...)
@inline broadcast_forward(::Type{T}, args::Vararg{Any,N}) where {T,N} = broadcast_forward(Constructor{T}(), args...)

@inline function broadcast_forward(f, args::Vararg{Any,N}) where N
  y, back = _broadcast_forward_args(f, args...)
  _dualize_fields(f) === nothing && !any(_has_float_fields, args) && return y, back
  function bc_fwd_back_fields(ȳ)
    dargs = back(ȳ)
    dxs = dargs === nothing ? map(_ -> nothing, args) : Base.tail(Base.tail(dargs))
    dxs = map(args, dxs, ntuple(i -> Val(i + 1), Val(N))) do x, dx, i
      _has_float_fields(x) ? _dual_fields_grad(i, ȳ, f, args...) : dx
    end
    df = _dualize_fields(f) === nothing ? nothing : _dual_fields_grad(Val(1), ȳ, f, args...)
    (nothing, df, dxs...)
  end
  return y, bc_fwd_back_fields
end

@inline function _broadcast_forward_args(f, args::Vararg{Any,N}) where N
  T = Broadcast.combine_eltypes(f, args)
  if !(T <: Union{Real, Complex}) || Broadcast.combine_eltypes(dual_function(f), args) === Union{}
    return _is_discrete(T) ? (f.(args...), _ -> nothing) : _broadcast_forward_recompute_any(f, args...)
  end
  complex_input = any(a -> eltype(a) <: Complex, args)
  nested = isderiving()
  if _recompute_duals(args) && (!complex_input || nested)
    T = Broadcast.combine_eltypes(dual_function(f), args)
    if isconcretetype(T)
      !complex_input && T <: Dual{BroadcastTag} && return _broadcast_forward_recompute(f, args...)
      nested && T <: Union{Dual{BroadcastTag}, Complex{<:Dual{BroadcastTag}}} &&
        return _broadcast_forward_recompute_any(f, args...)
    end
  end
  out = dual_function(f).(args...)
  T = eltype(out)
  if T <: Union{Dual{BroadcastTag}, Complex{<:Dual{BroadcastTag}}}
    return complex_input ? _broadcast_forward_complex(T, out, args...) : _broadcast_forward(T, out, args...)
  else
    return (out, _ -> nothing)
  end
end

# The pullbacks below `map` over the arguments, as `args[i]` is only inferred if these are of one type (#1825).

# Real input and real output pullback
@inline function _broadcast_forward(::Type{<:Dual}, out, args::Vararg{Any, N}) where {N}
  valN = Val(N)
  y = broadcast(x -> value(x), out)
  function bc_fwd_back(ȳ)
    dargs = map(args, ntuple(identity, valN)) do x, i
      lazy_cotangent(x, ȳ, () -> unbroadcast(x, broadcast((y1, o1) -> y1 * partials(o1,i), ȳ, out)))
    end
    (nothing, nothing, dargs...) # nothings for broadcasted & f
  end
  return y, bc_fwd_back
end

# This handles the complex output and real input pullback
@inline function _broadcast_forward(::Type{<:Complex}, out, args::Vararg{Any, N}) where {N}
    valN = Val(N)
    y = broadcast(x -> Complex(value(real(x)), value(imag(x))), out)
    function bc_fwd_back(ȳ)
      dargs = map(args, ntuple(identity, valN)) do x, i
        lazy_cotangent(x, ȳ, () -> unbroadcast(x, broadcast((y1, o1) -> (real(y1)*partials(real(o1),i) + imag(y1)*partials(imag(o1), i)), ȳ, out)))
      end
      (nothing, nothing, dargs...) # nothings for broadcasted & f
    end
    return y, bc_fwd_back
  end

# Whether the elements of `x` have no partial, as they aren't numbers, or are `Bool`s.
_dual_inert(x) = _dual_inert_eltype(eltype(x))
_dual_inert_eltype(T) =
  T isa Union ? _dual_inert_eltype(T.a) && _dual_inert_eltype(T.b) : !(T <: Number) || T <: Bool

# Real input and output, computing `f` on plain values and the `Dual`s again in the pullback,
# rather than keeping the (N+1)× larger `Dual` array from the forward pass.
@inline function _broadcast_forward_recompute(f, args::Vararg{Any, N}) where {N}
  y = broadcast(f, args...)
  df = dual_function(f)
  lanes = _array_lanes(args, Val(ndims(y)))
  function bc_fwd_back(ȳ)
    ps = _lane_partials(df, ȳ, args, lanes)
    dargs = map(args, ntuple(identity, Val(N))) do x, i
      _dual_inert(x) && return nothing
      lazy_cotangent(x, ȳ, () -> unbroadcast(x, _arg_partials(ps, lanes, df, ȳ, args, i)))
    end
    (nothing, nothing, dargs...) # nothings for broadcasted & f
  end
  return y, bc_fwd_back
end

# Each partial needs all the `Dual`s, so those of all array arguments come from one broadcast, along an
# extra last dimension (#1695). It runs when one is needed, and their slices are arrays of their own.
@generated function _array_lanes(args::Tuple, ::Val{nd}) where {nd}
  L = Tuple(i for (i, T) in enumerate(fieldtypes(args)) if T <: AbstractArray && !_dual_inert(T))
  return length(L) > 1 && nd > 0 ? Val((L, nd)) : nothing
end

_lane_partials(df, ȳ, args, ::Nothing) = nothing
function _lane_partials(df, ȳ, args, ::Val{Lnd}) where {Lnd}
  L, nd = Lnd
  # Cartesian indices stay discrete when the pullback is itself differentiated (#1827).
  k = CartesianIndices((ntuple(_ -> 1, Val(nd))..., length(L)))
  function lane(k, y1, xs...)
    o = df(xs...)
    return y1 * _select(map(i -> partials(o, i), L), k[nd + 1])
  end
  return _deferred_cotangent(() -> broadcast(lane, k, ȳ, args...), false)
end

# `t[k]` without indexing a tuple at runtime, which on the GPU spills it to local memory.
@inline _select(t::Tuple{Any}, k) = t[1]
@inline _select(t::Tuple, k) = ifelse(k == 1, first(t), _select(Base.tail(t), k - 1))

_arg_partials(::Nothing, ::Nothing, df, ȳ, args, i) = broadcast((y1, xs...) -> y1 * partials(df(xs...), i), ȳ, args...)
function _arg_partials(ps, ::Val{Lnd}, df, ȳ, args, i) where {Lnd}
  L, nd = Lnd
  j = findfirst(==(i), L)
  j === nothing && return _arg_partials(nothing, nothing, df, ȳ, args, i)
  return selectdim(unthunk(ps), nd + 1, j)
end

# For any output, as a struct with numbers in its fields, or a `Tuple` as in `broadcast(tuple, x, y)`
# (#1424). Keep the broadcast's Duals inside the scalar function so that nested AD can differentiate
# the whole partial computation in one broadcast (#1827).
@inline function _broadcast_forward_recompute_any(f, args::Vararg{Any,N}) where {N}
  y = broadcast(f, args...)
  df = _first_dualizable(args, dual_function(f), _struct_dual_function(f, nothing))
  function bc_fwd_back(ȳ)
    T = Broadcast.combine_eltypes(df, args)
    T === Union{} && _throw_not_dualizable(f, args...)
    isconcretetype(T) && !_has_dual(T) && return nothing
    dargs = map(args, ntuple(identity, Val(N))) do x, i
      _dual_inert(x) && return nothing
      complex_input = Val(eltype(x) <: Complex)
      function scalar_partial(ȳ1, xs...)
        o = df(xs...)
        re = _dual_partial(ȳ1, o, i)
        return complex_input isa Val{true} ? Complex(re, _dual_partial(ȳ1, o, N + i)) : re
      end
      lazy_cotangent(x, ȳ, () -> unbroadcast(x, materialize(_contract_broadcast(scalar_partial, f, ȳ, args...))))
    end
    return (nothing, nothing, dargs...)
  end
  return y, bc_fwd_back
end

# This handles complex input and real output. We use the gradient definition from ChainRules here
# since it agrees with what Zygote did for real(x).
@inline function _broadcast_forward_complex(::Type{<:Dual}, out, args::Vararg{Any, N}) where {N}
    valN = Val(N)
    y = broadcast(x -> value(x), out)
    function bc_fwd_back(ȳ)
      dargs = map(args, ntuple(identity, valN)) do x, i
        lazy_cotangent(x, ȳ, () -> unbroadcast(x, broadcast((y1, o1) -> y1 * Complex(partials(o1, i), partials(o1, i+N)), ȳ, out)))
      end
      (nothing, nothing, dargs...) # nothings for broadcasted & f
    end
    return y, bc_fwd_back
end

# # # This is for complex input and complex output
# If we assume that
# f(x + iy) = u(x,y) + iv(x,y)
# then we do the following for the adjoint
# Δu ∂u/∂x + Δv∂v/∂x + i(Δu∂u/∂y + Δv ∂v/∂y )
# this follows https://juliadiff.org/ChainRulesCore.jl/stable/maths/complex.html
function _adjoint_complex(N, Δz, df, i)
    Δu, Δv = reim(Δz)
    du, dv = reim(df)
    return Complex(Δu*partials(du, i) + Δv*partials(dv, i), Δu*partials(du, i+N) + Δv*partials(dv, i+N))
end

@inline function _broadcast_forward_complex(::Type{<:Complex}, out, args::Vararg{Any, N}) where {N}
    valN = Val(N)
    y = broadcast(x -> Complex(value(real(x)), value(imag(x))), out)
    function bc_fwd_back(ȳ)
      dargs = map(args, ntuple(identity, valN)) do x, i
        lazy_cotangent(x, ȳ, () -> unbroadcast(x, broadcast((y1, o1) -> _adjoint_complex(N, y1, o1, i), ȳ, out)))
      end
      (nothing, nothing, dargs...) # nothings for broadcasted & f
    end
    return y, bc_fwd_back
end

using GPUArraysCore  # replaces @require CUDA block, weird indenting to preserve git blame

       # Ordinary broadcasting calls broadcast_forward anyway when certain its' safe,
       # so perhaps this can be deleted? Possible edge case here:
       # https://github.com/FluxML/Zygote.jl/pull/1018#issuecomment-873629415
  @_adjoint_keepthunks function broadcasted(::AbstractGPUArrayStyle, f, args...)
    # Bool-valued broadcasts (e.g. `x .> 3`) are non-differentiable and must be
    # evaluated on the plain values: running predicates like `>` through ForwardDiff
    # `Dual`s gives wrong results, because ForwardDiff (>= v1) compares Duals with a
    # total order that breaks value-ties using the partials. See
    # https://github.com/FluxML/Zygote.jl/issues/1597
    # This mirrors the `T == Bool` short-circuit in `_broadcast_generic` above.
    if Broadcast.combine_eltypes(f, args) == Bool
      return (f.(args...), _ -> nothing)
    end
    y, back = broadcast_forward(f, args...)
    return y, broadcast_back(back, args...)
  end

  # GPU broadcasts are bound by memory traffic, not arithmetic (#1696).
  _recompute_duals(args) = any(a -> a isa AnyGPUArray, args)

  @adjoint (::Type{T})(xs::AbstractArray) where {T <: AbstractGPUArray} =
    T(xs), Δ -> (_source_cotangent(xs, Δ), )

  # Back to where `xs` is: the host, unless `T` only changes the type of a GPU array.
  _source_cotangent(xs, Δ) = convert(Array, Δ)
  _source_cotangent(xs::AnyGPUArray, Δ) = Δ

  @adjoint (::Type{T})(::UndefInitializer, dims...) where {T <: AbstractGPUArray} =
    T(undef, dims...), _ -> nothing

  # `Array`/`collect` move a GPU array to the host; their pullback must move the
  # cotangent back to the device. Otherwise it stays a CPU array and a later
  # operation that broadcasts it against the GPU primal (e.g. `A*x` in the
  # original report) hits scalar indexing or fails to compile. See #1305.
  # `copyto!(similar(xs, ...), Δ)` relocates without naming a specific GPU
  # backend and without scalar indexing.
  _gpu_cotangent(xs, Δ::AbstractGPUArray) = Δ
  _gpu_cotangent(xs, Δ::AbstractArray) = copyto!(similar(xs, eltype(Δ), size(Δ)), Δ)

  @adjoint Array(xs::AbstractGPUArray) = Array(xs), Δ -> (_gpu_cotangent(xs, Δ),)
  @adjoint collect(xs::AbstractGPUArray) = collect(xs), Δ -> (_gpu_cotangent(xs, Δ),)

  # Make sure sum(f, ::CuArray) uses broadcast through forward-mode defined above
  # Not the ChainRules.rrule which will use the Zygote.Context and thus not be GPU compatible
  # `AnyGPUArray` (rather than `AbstractGPUArray`) also covers GPU array wrappers
  # such as `view`/`SubArray`, `Adjoint` and `Transpose`, whose generic
  # `sum(f, x)` rrule otherwise scalar-indexes on the GPU. See #1498.
  function _pullback(cx::AContext, ::typeof(sum), f, xs::AnyGPUArray)
    res, back = _pullback(cx, (f, xs) -> sum(f.(xs)), f, xs)
    return res, back ∘ unthunk_tangent
  end
  function _pullback(cx::AContext, ::Core.kwftype(typeof(sum)), kws, ::typeof(sum), f,
                     xs::AnyGPUArray)
    @assert !haskey(kws, :init) # TODO add init support (julia 1.6)
    res, back = _pullback(cx, (f, xs) -> sum(f.(xs); kws...), f, xs)
    sum_gpuarray_kw_pullback(Δ) = (nothing, nothing, back(unthunk_tangent(Δ))...)
    return res, sum_gpuarray_kw_pullback
  end

  # `∇map` stores each element's pullback, which captures the `Context`, in a device
  # array, which fails to compile on the GPU (#1701). When the sizes agree, GPUArrays'
  # `map` is a broadcast, so differentiate it as one. Other cases keep `∇map`.
  function _pullback(cx::AContext, ::typeof(map), f, x::AnyGPUArray,
                     xs::Union{AnyGPUArray, AbstractRange}...)
    args = (x, xs...)
    allequal(map(size, args)) || return ∇map(cx, f, args...)
    # A 0-dim broadcast returns a scalar, unlike `map`.
    ndims(x) == 0 && return _pullback(cx, _map0, f, args...)
    return _pullback(cx, broadcast, f, args...)
  end
  _map0(f, xs...) = _device_cotangent(reshape(broadcast(f, map(vec, xs)...), ()))

  # The cotangent of a 0-dim GPU array may be on the host, as from ChainRules' `sum`.
  _device_cotangent(x) = x
  @adjoint _device_cotangent(x) = x, Δ -> (Δ isa AbstractArray ? _gpu_cotangent(x, Δ) : Δ,)

  # `accumulate` on the CPU keeps the pullback of each step (#1684), which the GPU can't.
  # But the cotangent of a scan is a scan backwards, of the affine maps `g -> ∂a * g + Δy`
  # (`∂a` the partial of `op` in its accumulator), which compose associatively, so it can
  # use the GPU's parallel `accumulate`, with the partials from forward mode.
  _affine_compose((a1, c1), (a2, c2)) = (a1 * a2, a2 * c1 + c2)
  _partials2(o) = (_dual_partial(true, o, 1), _dual_partial(true, o, 2))

  function _pullback(cx::AContext, ::typeof(accumulate), op::F, xs::AnyGPUArray{<:AbstractFloat}) where {F}
    y, back = _accumulate_pullback(cx, op, xs, nothing, NamedTuple())
    accumulate_gpu_pullback(Δ) = ((Δop, Δxs, _) = back(unthunk_tangent(Δ)); (nothing, Δop, Δxs))
    accumulate_gpu_pullback(::Nothing) = nothing
    return y, accumulate_gpu_pullback
  end

  function _accumulate_pullback(cx, op::F, xs::AnyGPUArray{<:AbstractFloat}, dims::Union{Nothing, Integer},
                                kw::Union{NamedTuple{()}, NamedTuple{(:init,), <:Tuple{Real}}}) where {F}
    if dims === nothing  # in linear order, like Base
      y, back = _accumulate_pullback(cx, op, vec(xs), 1, kw)
      return reshape(y, axes(xs)), Δ -> ((Δop, Δxs, Δkw) = back(vec(Δ)); (Δop, reshape(Δxs, axes(xs)), Δkw))
    end
    y = accumulate(op, xs; dims, kw...)
    (dims > ndims(xs) || isempty(xs)) && return y, Δ -> (nothing, Δ, nothing)
    return y, Δ -> _∇accumulate_gpu(op, xs, y, dims, kw, Δ)
  end

  function _∇accumulate_gpu(op::F, xs, y, d, kw, Δy) where {F}
    n = size(xs, d)
    head(a) = selectdim(a, d, 1:1)
    prev(a) = selectdim(a, d, 1:n-1)
    rest(a) = selectdim(a, d, 2:n)
    df = dual_function(op)
    ∂rest = broadcast((a, b) -> _partials2(df(a, b)), prev(y), rest(xs))
    ∂a = fill!(similar(y), 0)
    prev(∂a) .= first.(∂rest)  # shifted, to pair step k + 1 with the cotangent of y[k]
    h = accumulate(_affine_compose, reverse(tuple.(∂a, Δy); dims=d); dims=d)
    g = reverse(last.(h); dims=d)  # the cotangent of y, through all later steps
    Δxs = similar(g)
    rest(Δxs) .= last.(∂rest) .* rest(g)
    has_fields = _dualize_fields(op) !== nothing
    Δop = has_fields ? _dual_fields_grad(Val(1), rest(g), op, prev(y), rest(xs)) : nothing
    if isempty(kw)  # y[1] = xs[1]
      head(Δxs) .= head(g)
      return Δop, Δxs, nothing
    end
    ∂head = broadcast(b -> _partials2(df(kw.init, b)), head(xs))
    head(Δxs) .= last.(∂head) .* head(g)
    has_fields && (Δop = accum(Δop, _dual_fields_grad(Val(1), head(g), op, kw.init, head(xs))))
    return Δop, Δxs, (init = sum(first.(∂head) .* head(g)),)
  end

  @adjoint function Base.convert(::Type{T}, xs::Array)  where {T<:AbstractGPUArray}
    Base.convert(T, xs), Δ -> (nothing, Base.convert(Array, Δ),)
  end

  pull_block_vert(sz, Δ::AbstractGPUArray, A::Number) = @allowscalar Δ[sz]

  # `forward_jacobian` (used by `hessian`/`diaghessian`) seeds ForwardDiff `Dual`s
  # with `map(x, reshape(1:length(x), ...))` and extracts their partials with a
  # scalar `getindex` loop. Both scalar-index a GPU array (`hessian` on a CuArray
  # errored, #1348, #1312). Reimplement them with device broadcasts/maps.
  _seed_dual(x, i, offset, ::Val{N}) where {N} =
    ForwardDiff.Dual(x, ntuple(j -> j + offset == i, Val(N)))
  seed(x::AbstractGPUArray, ::Val{N}, offset = 0) where {N} =
    _seed_dual.(x, LinearIndices(x), offset, Val(N))

  function extract(xs::AbstractGPUArray{ForwardDiff.Dual{T,V,N}}) where {T,V,N}
    values = map(ForwardDiff.value, xs)
    J = similar(xs, V, N, length(xs))
    for j in 1:N
      J[j, :] = vec(map(d -> ForwardDiff.partials(d, j), xs))
    end
    return values, J
  end
          
          
  # Accumulating cotangents `accum`ulates by broadcasting `+`. When one cotangent
  # is a host-backed structured array (e.g. the `Diagonal{<:Fill}` returned by
  # the `tr` adjoint) and the other is a GPU array, that broadcast runs on the
  # host and scalar-indexes the GPU array (`gradient(x -> sum(abs2,x) - tr(x), cu)`
  # in #1512). Move the host operand onto the device first, then accumulate there.
  # Wrapped GPU arrays (`Transpose`, `Adjoint`, views, ...) already broadcast on
  # the device, so they are not copied (#1676).
  _gpu_like(ref::AnyGPUArray, y::AnyGPUArray) = y
  _gpu_like(ref::AnyGPUArray, y::AbstractArray) =
    _on_gpu(y) ? y : copyto!(similar(ref, eltype(y), size(y)), collect(y))
  # `collect(y)` would build an n×n host matrix for the `tr` adjoint; build it on the device.
  function _gpu_like(ref::AnyGPUArray, y::Diagonal{<:Any,<:AbstractFill})
    z = fill!(similar(ref, eltype(y), size(y)), zero(eltype(y)))
    view(z, diagind(z)) .= getindex_value(y.diag)
    return z
  end
  accum(x::AnyGPUArray, y::AnyGPUArray) = Base.broadcast_preserving_zero_d(accum, x, y)
  accum(x::AnyGPUArray, y::AbstractArray) = Base.broadcast_preserving_zero_d(accum, x, _gpu_like(x, y))
  accum(x::AbstractArray, y::AnyGPUArray) = Base.broadcast_preserving_zero_d(accum, _gpu_like(y, x), y)

  # Behind some nested wrappers, as in `vec(x')`, a GPU array is not an `AnyGPUArray`: `map`,
  # `collect`, and broadcasts without another GPU array would then read it from the host.
  _on_gpu(x) = false
  _on_gpu(x::AbstractArray) = x isa AnyGPUArray || (!(parent(x) isa typeof(x)) && _on_gpu(parent(x)))

  # Such an array without its wrappers, and any other as it is
  _flat_gpu(x) = x isa AnyGPUArray || !_on_gpu(x) ? x : (similar(x, eltype(x), size(x)) .= x)
