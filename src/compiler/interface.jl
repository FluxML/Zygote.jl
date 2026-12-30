using InteractiveUtils
using Base: typesof
using Core: Typeof
import Base: copy!, IdSet
import Base.Broadcast: broadcasted, materialize!

# Internal container used to track accumulated gradients of mutable types (including params).
# Type param I ∈ (true, false) indicates whether implicit params are in use.
# By default, this should be false unless pullback(f, ::Params) is called.
mutable struct Context{I} <: AContext
  cache::Union{IdDict{Any,Any},Nothing}
end

Context() = Context{false}(nothing)

cache(cx::Context) = cx.cache === nothing ? (cx.cache = IdDict()) : cx.cache

struct Pullback{S,T}
  t::T
end

Pullback{S}(x) where S = Pullback{S,typeof(x)}(x)

# A large record, kept on the heap: inline, it would be copied into the record of every caller, by
# code that is slow to compile (#1817). `x` is untyped so that its entries are read without a copy.
struct Boxed{T}
  x::Any
  Boxed(x::T) where T = new{T}(x)
end

unbox(x) = x
unbox(b::Boxed{T}) where T = b.x::T

const MAX_INLINE_RECORD = 256 # bytes

# GPU arrays can store pointer-free records, including slots with inline union fields.
isboxed(T) = !Base.datatype_pointerfree(T) && sizeof(T) > MAX_INLINE_RECORD

# Stop when the budget is exhausted: a type can share subtrees whose fully
# expanded node count is exponential in its depth.
function remaining_type_node_budget(@nospecialize(T::DataType), budget)
  budget -= 1
  for parameter in T.parameters
    budget < 0 && break
    budget = remaining_type_node_budget(parameter, budget)
  end
  return budget
end

function remaining_type_node_budget(@nospecialize(T::Union), budget)
  budget = remaining_type_node_budget(T.a, budget)
  return budget < 0 ? budget : remaining_type_node_budget(T.b, budget)
end

remaining_type_node_budget(@nospecialize(T::UnionAll), budget) =
  remaining_type_node_budget(Base.unwrap_unionall(T), budget)
remaining_type_node_budget(@nospecialize(T), budget) = budget - 1

# Limit type growth from nested control flow (#1697, #1754).
const MAX_BRANCHY_PULLBACK_NODES = 1000

# Code with loops records its stacks in `StackRef`s, whose element types only show at runtime: the
# backward pass rebuilds the pullback with them (`typed_pullback`), and `Pullback{F,Tuple}` marks a
# large record that needs this.
@generated function branchy_pullback(::Type{F}, t::T, ::Val{loopy}) where {F,T,loopy}
  P = remaining_type_node_budget(T, MAX_BRANCHY_PULLBACK_NODES) >= 0 ? Pullback{F,T} :
      loopy ? Pullback{F,Tuple} : Pullback{F,Any}
  return :($P(t))
end

# An entry of the record of branch-only code, typed after all the paths: a tuple with a field of type
# `Union{Nothing,T}` would be abstract, and so boxed.
struct Slot{T}
  x::T
end

unslot(x) = x
unslot(s::Slot) = s.x

# The types of the entries of the record of branch-only code, from `R`, the inferred return type of
# `_pullback_record`. Budget the slots, since a callee recorded on both branches can double the
# type size. A concrete field already has the same type on every path.
function slottypes(R)
  R isa DataType && R <: Tuple && length(R.parameters) == 2 || return nothing
  T = R.parameters[2]
  T isa DataType && T <: Tuple && !any(Base.isvarargtype, T.parameters) || return nothing
  S = Any[isconcretetype(U) ? U : Slot{U} for U in T.parameters]
  budget = MAX_BRANCHY_PULLBACK_NODES
  for U in S
    U <: Slot || continue
    budget = remaining_type_node_budget(U, budget)
    budget < 0 && return Any[isconcretetype(V) ? V : Slot{Any} for V in T.parameters]
  end
  return S
end

@generated function slot(::Type{R}, ::Val{i}, x) where {R,i}
  S = slottypes(R)
  S = S === nothing || i > length(S) ? Slot{Any} : S[i]
  return S <: Slot ? :($S(x)) : :x
end

# Records of code without loops nest the pullback types of their callees. At second order these
# grow to 10⁵ type nodes, whose inference takes most of the compile time (#1784). Past the
# budget, the record goes untyped, for dynamic dispatch in the backward pass.
const MAX_PULLBACK_NODES = 10_000

@generated function bounded_pullback(::Type{F}, t::T) where {F,T}
  remaining_type_node_budget(T, MAX_PULLBACK_NODES) >= 0 || return :(Pullback{F,Any}(t))
  return isboxed(T) ? :(Pullback{F}(Boxed(t))) : :(Pullback{F}(t))
end

# Nested AD would otherwise transform these for the signature of every pullback it differentiates.
_record_cotangent(::Nothing) = nothing
_record_cotangent(Δ) = Δ.t

_pullback(::AContext, ::typeof(bounded_pullback), F, t) =
  bounded_pullback(F, t), Δ -> (nothing, nothing, _record_cotangent(Δ))
_pullback(::AContext, ::typeof(branchy_pullback), F, t, loopy) =
  branchy_pullback(F, t, loopy), Δ -> (nothing, nothing, _record_cotangent(Δ), nothing)
_pullback(::AContext, ::typeof(unbox), x) = unbox(x), Δ -> (nothing, Δ)

typed_pullback(j::Pullback{S}) where S = Pullback{S}(map(unstack, j.t))

function needs_typed_pullback(@nospecialize(j))
  T = j.parameters[2]
  return T === Tuple || (T <: Tuple && isconcretetype(T) && StackRef in T.parameters)
end

struct CompileError
  T
  e
end

function Base.showerror(io::IO, e::CompileError)
  print(io, "Compiling $(e.T): ")
  showerror(io, e.e)
end

# interface2.jl

# Wrappers
@inline function _pullback(f::F, args::Vararg{Any,N}) where {F,N}
  y, back = _pullback(Context(), f, args...)
  y, Δ -> unref(back(Δ))
end

tailmemaybe(::Nothing) = nothing
tailmemaybe(x::Tuple) = unthunk_tangent(Base.tail(x))

# unthunking is essentially an identity operation on a lazy value, but
# `@adjoint unthunk_tangent(x) = unthunk_tangent(x), ȳ -> (ȳ,)` is not enough to make
# nested AD work, so define
@adjoint tailmemaybe(xs::Tuple) = tailmemaybe(xs), x̄s -> ((nothing, _unthunk_cotangent(Base.tail(xs), x̄s)...),)

# A `Ref` is unthunked into a `ByRef`, whose uses add to the cotangent of the `Ref` in the context.
_unthunk_cotangent(x, x̄) = x̄
_unthunk_cotangent(::RefValue, x̄) = nothing
@generated _unthunk_cotangent(x::Container, x̄::Container) =
  _holds_ref(x) ? :(map(_unthunk_cotangent, x, x̄)) : :x̄


"""
    pullback(f, args...)
    pullback(f, ::Params)

The `pullback(f, ::Params)` (implicit-parameter) form is **deprecated** and will be
removed in a future release; use `pullback(f, args...)` with explicit arguments instead.

Returns the value of the function `f` and a back-propagator function,
which can be called to obtain a tuple containing `∂f/∂x` for each argument `x`,
the derivative (for scalar `x`) or gradient.

```julia
y, back = pullback(f, args...)
∇ = back(seed)
```

`back` must be called with a start value `seed` matching the output of `f(args...)`.
If `f(args...)` returns a number, `seed` should be a number.
If `f(args...)` returns an array, `seed` should be an equally-sized array.

See also [`withgradient`](@ref) to obtain the value and gradients in one call,
and [`gradient`](@ref) for obtaining just the gradients.

```jldoctest; setup=:(using Zygote)
julia> y, back = pullback(*, 2.0, 3.0, 5.0);

julia> y
30.0

julia> back(1.0)
(15.0, 10.0, 6.0)

julia> back(2.0)
(30.0, 20.0, 12.0)

julia> y, back = pullback(x -> [x, x], 1.0);

julia> y
2-element Vector{Float64}:
 1.0
 1.0

julia> back([1.0, 1.0])
(2.0,)

julia> back([2.0, nothing])
(2.0,)
```
"""
@inline function pullback(f::F, args::Vararg{Any,N}) where {F,N}
  y, back = _pullback(Context(), f, args...)
  y, Δ -> unref(tailmemaybe(back(Δ)))
end
function pullback(f::F, cx::AContext, args::Vararg{Any,N}) where {F,N}
  y, back = _pullback(cx, f, args...)
  y, Δ -> tailmemaybe(back(Δ))
end
function pullback(cx::Context, f, args...)
  ChainRulesCore.ignore_derivatives() do
    @warn """
    Incorrect argument order for pullback, please use:

      pullback(f, __context__::Context, args)

    instead of:

      pullback(__context__::Context, f, args)

    This is usually caused by a call to pullback in a higher-order @adjoint.
    The above warning will become an error in Zygote 0.7.
    """
  end
  return pullback(f, cx, args...)
end

sensitivity(y::Number) = one(y)
sensitivity(y::Complex) = error("Output is complex, so the gradient is not defined.")
sensitivity(y::AbstractArray) = error("Output is an array, so the gradient is not defined. Perhaps you wanted jacobian.")
sensitivity(y) = error("Output should be scalar; gradients are not defined for output $(repr(y))")

# Preserves output as tuple when gradients are collapsed
_project_all(::NTuple{N}, ::Nothing) where {N} = ntuple(_ -> nothing, N)
_project_all(x::Tuple, dx::Tuple) = map(_project, x, dx)

"""
    gradient(f, args...)

Returns a tuple containing `∂f/∂x` for each argument `x`,
the derivative (for scalar `x`) or the gradient.
If no gradient is defined, `∂f/∂x` will be `nothing`.

`f(args...)` must be a real number, see [`jacobian`](@ref) for array output.

See also [`withgradient`](@ref) to keep the value `f(args...)`,
and [`pullback`](@ref "Pullbacks") for value and back-propagator.

```jldoctest; setup=:(using Zygote)
julia> gradient(*, 2.0, 3.0, 5.0)
(15.0, 10.0, 6.0)

julia> gradient(x -> sum(abs2,x), [7.0, 11.0, 13.0])
([14.0, 22.0, 26.0],)

julia> gradient([7, 11], 0, 1) do x, y, d
         p = size(x, d)
         sum(x.^p .+ y)
       end
([14.0, 22.0], 2.0, nothing)
```
"""
function gradient(f::F, args::Vararg{Any,N}) where {F,N}
  y, back = pullback(f, args...)
  grad = back(sensitivity(y))
  return _project_all(args, unthunk_tangent(grad))
end

# Base.adjoint(f::Function) = x -> gradient(f, x)[1]  # piracy!
Base.adjoint(f::Function) = x -> begin  # still piracy! avoids projection for legacy reasons
  y, back = pullback(f, x)
  back(sensitivity(y))[1]
end

"""
    withgradient(f, args...)
    withgradient(f, ::Params)

Returns both the value of the function and the [`gradient`](@ref),
as a named tuple.

```jldoctest; setup=:(using Zygote)
julia> y, ∇ = withgradient(/, 1, 2)
(val = 0.5, grad = (0.5, -0.25))

julia> ∇ == gradient(/, 1, 2)
true
```

Allows you to capture auxillary outputs, in addition to the scalar
used by `gradient`. To do this, `f` must return a Tuple or NamedTuple.
Then it calculates `grad = gradient(first∘f, args...)
but returns the whole `val = f(args...)`:

```jldoctest; setup=:(using Zygote)
julia> withgradient([1,2,4]) do x
          z = 1 ./ x
          sum(z), z  # here z is an auxillary output
       end
(val = (1.75, [1.0, 0.5, 0.25]), grad = ([-1.0, -0.25, -0.0625],))

julia> withgradient(3.0, 4.0) do x, y
          (div = x/y, mul = x*y)
       end
(val = (div = 0.75, mul = 12.0), grad = (0.25, -0.1875))
```

Also supports implicit mode, which is **deprecated** (use the explicit form above):

```jldoctest; setup=:(using Zygote)
julia> w = [3.0];

julia> res = withgradient(() -> sum(abs2, w), Params([w]))
(val = 9.0, grad = Grads(...))

julia> res.grad[w]
1-element Vector{Float64}:
 6.0
```
"""
function withgradient(f::F, args::Vararg{Any,N}) where {F,N}
  y, back = pullback(f, args...)
  grad = if y isa Tuple
    dy = (sensitivity(first(y)), map(_ -> nothing, Base.tail(y))...)
    back(dy)
  elseif y isa NamedTuple
    dy = (sensitivity(first(y)), map(_ -> nothing, Base.tail(y))...)
    back(NamedTuple{propertynames(y), typeof(dy)}(dy))
  else
    back(sensitivity(y))
  end
  results = _project_all(args, unthunk_tangent(grad))
  (val=y, grad=results)
end

# Param-style wrappers

"""
    gradient(() -> loss(), ps::Params) -> Grads

Gradient with implicit parameters. Takes a zero-argument function,
and returns a dictionary-like container, whose keys are arrays `x in ps`.

!!! warning "Deprecated"
    Implicit parameters are deprecated and will be removed in a future release.
    Use the explicit-parameter API instead, e.g. `gradient(m -> loss(m), model)`.

See also [`withgradient`](@ref) to keep the value `loss()`.

```jldoctest; setup=:(using Zygote)
julia> x = [1 2 3; 4 5 6]; y = [7, 8]; z = [1, 10, 100];

julia> g = gradient(Params([x, y])) do
         sum(x .* y .* z')
       end
Grads(...)

julia> g[x]
2×3 Matrix{Float64}:
 7.0  70.0  700.0
 8.0  80.0  800.0

julia> haskey(g, z)  # only x and y are parameters
false
```
"""
gradient

"""
    Params([A, B])

Container for implicit parameters, used when differentiating
a zero-argument function `() -> loss(A, B)` with respect to `A, B`.

!!! warning "Deprecated"
    Implicit parameters are deprecated and will be removed in a future release.
    Prefer the explicit-parameter API, e.g. `gradient(m -> loss(m), model)`.
"""
struct Params{B <: Buffer}
  order::B
  params::IdSet{Any} # TODO store ids only
end

Params() = Params(Buffer([], false), IdSet())
Params(xs) = Params(Buffer(xs, false), IdSet{Any}(xs))
Params(ps::Params) = ps
Params(xs::Tuple) = Params(collect(xs))

@forward Params.order Base.iterate, Base.length, Base.getindex

Base.in(x, ps::Params) = x in ps.params

Base.map(::typeof(_project), args::Tuple{Params}, grad) = grad  # skip _project in gradient(f, ::Params)

function Base.union!(ps::Params, itrs...)
  foreach(itr -> foreach(x -> push!(ps, x), itr), itrs)
  return ps
end

Base.copy(ps::Params) = union!(Params(), ps)
Base.union(ps::Params, itrs...) = union!(copy(ps), itrs...)
Base.issetequal(ps1::Params, ps2::Params) = issetequal(ps1.params, ps2.params)
Base.issetequal(ps1::Params, x::Base.AbstractSet) = issetequal(ps1.params, x)
Base.issetequal(x::Base.AbstractSet, ps1::Params) = issetequal(x, ps1.params)

function Base.intersect!(ps::Params, itrs...)
  for itr in itrs
    for x in collect(ps)
      x ∉ itr && delete!(ps, x)
    end
  end
  return ps
end

Base.intersect(ps::Params, itrs...) = intersect!(copy(ps), itrs...)

function Base.push!(ps::Params, x)
  if !(x in ps.params)
    push!(ps.order, x)
    push!(ps.params, x)
  end
  return ps
end

Base.push!(ps::Params, x...) = (foreach(x -> push!(ps, x), x); ps)

function Base.delete!(ps::Params, x)
  if x in ps.params
    delete!(ps.params, x)
    i = findfirst(y -> y === x, ps.order)
    deleteat!(ps.order, i)
  end
  return ps
end

Base.Broadcast.broadcasted(f, ps::Params) = broadcasted(f, ps.order)

@adjoint function Broadcast.broadcasted(f::Function, ps::Params)
  f.(ps), _ -> throw(ArgumentError("Zygote.Params does not support broadcasting within gradients, try iteration `for p in ps`"))
end

Base.:(==)(x::Params, y::Params) = x.order.data == y.order.data

function Base.show(io::IO, ps::Params)
  print(io, "Params([")
  join(io, ps.order, ", ")
  print(io, "])")
end


"""
    copy!(ps::Params, x::AbstractVector)
    copy!(x::AbstractVector, ps::Params)

Copies the content of array `x` into the parameters `ps` or viceversa.
The length of `x` has to be equal to the sum of the lengths
of all parameters.
"""
function copy!(ps::Params, x::AbstractVector)
  @assert length(x) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    p .= reshape(x[i+1:i+length(p)], size(p))
    i += length(p)
  end
  ps
end

function copy!(x::AbstractVector, ps::Params)
  @assert length(x) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    x[i+1:i+length(p)] .= vec(p)
    i += length(p)
  end
  x
end

_maybe_unthunk(x::AbstractThunk) = unthunk(x)
_maybe_unthunk(x) = x

"""
    Grads(...)

Dictionary-like container returned when taking gradients with
respect to implicit parameters. For an array `W`, appearing
within `Params([W, A, B...])`, the gradient is `g[W]`.

!!! warning "Deprecated"
    Implicit parameters (and the `Grads` object) are deprecated and will be
    removed in a future release. Prefer the explicit-parameter API.
"""
struct Grads
  grads::IdDict{Any,Any}
  params::Params
end

Base.show(io::IO, ps::Grads) = print(io, "Grads(...)")

@forward Grads.grads  Base.setindex!
@forward Grads.params  Base.length

const ADictOrGrads = Union{AbstractDict, Grads}

# Dictionary interface.
# Don't use the IdDict directly since it may contain some spurious pairs.
Base.haskey(gs::Grads, x) = x ∈ gs.params
Base.keys(gs::Grads) = gs.params
Base.values(gs::Grads) = (gs.grads[p] for p in gs.params)

function Base.iterate(gs::Grads, state...)
  res = iterate(gs.params, state...)
  isnothing(res) && return nothing
  p, next_state = res
  return gs[p], next_state
end

function Base.getindex(gs::Grads, x)
  isbits(x) && error("Only reference types can be differentiated with `Params`.")
  return gs.grads[x]
end

"""
    copy!(gs::Grads, x::AbstractVector)
    copy!(x::AbstractVector, gs::Grads)

Copies the content of array `x` into the gradient object `gs` or vice versa. The
length of `x` has to be equal to the sum of the lengths of all gradients.
"""
function copy!(gs::Grads, x::AbstractVector)
  i = 0
  for p in gs.params
    gs[p] .= reshape(x[i+1:i+length(p)], size(p))
    i += length(p)
  end
  gs
end

function copy!(x::AbstractVector,  gs::Grads)
  i = 0
  for p in gs.params
    x[i+1:i+length(p)] .= vec(gs[p])
    i += length(p)
  end
  x
end

function Base.merge!(gs_dst::Grads, gs_srcs::Grads...)
  for gs_src in gs_srcs
    union!(gs_dst.params, gs_src.params)
    merge!(gs_dst.grads, gs_src.grads)
  end
  gs_dst
end

function Base.copy(gs::Grads)
  gs_new = Grads(IdDict(), gs.params)
  merge!(gs_new, gs)
end

broadcasted(f, gs::Grads, gss::ADictOrGrads...) = map(f, gs, gss...)

broadcasted(f, a::Numeric, gs::Grads) = map(x -> f(a, x), gs)
broadcasted(f, gs::Grads, a::Numeric) = map(x -> f(x, a), gs)

function materialize!(gs1::Grads, gs2::Grads)
  issetequal(gs1.params, gs2.params) ||
    throw(ArgumentError("Expected Grads objects with the same Params."))
  for p in gs1.params
    gs1[p] = gs2[p]
  end
  return gs1
end


function Base.map(f, gs1::Grads, gss::ADictOrGrads...)
  gsout = Grads(IdDict{Any,Any}(), Params(gs1.params))
  return map!(f, gsout, gs1, gss...)
end

function Base.map!(f, gsout::Grads, gss::ADictOrGrads...)
  all(issetequal(gsout.params, keys(gs)) for gs in gss) ||
    throw(ArgumentError("map! expects Grads objects with the same Params."))
  for p in gsout.params
    gsout[p] = f((_getformap(gs, p) for gs in gss)...)
  end
  return gsout
end

function _getformap(gs, p)
  g = gs[p]
  isnothing(g) ? fill!(similar(p), 0) : g
end

function pullback(f, ps::Params)
  Base.depwarn("""
    Implicit parameters are deprecated and will be removed in a future release.
    This includes calling `gradient`, `withgradient`, `jacobian`, `withjacobian` or `pullback`
    with a `Zygote.Params` argument (which returns a `Grads` object).
    Switch to the explicit-parameter API instead, e.g. replace
        gradient(() -> loss(model, x), Params(model))
    with
        gradient(m -> loss(m, x), model)
    See https://fluxml.ai/Zygote.jl/ for details.
    """, :pullback)
  cx = Context{true}(nothing)
  y, back = _pullback(cx, f)
  y, function (Δ)
    for p in ps
      cache(cx)[p] = nothing
    end
    back(Δ)
    for p in ps
      cache(cx)[p] = unref(_maybe_unthunk(cache(cx)[p]))
    end
    Grads(cx.cache, ps)
  end
end

# No conversion required here
_project_all(_, dx::Grads) = dx

# Code Reflection

function code_ir(f, T)
  m = meta(Tuple{Typeof(f),T.parameters...})
  return IR(m)
end

function code_irm(ex)
  isexpr(ex, :call) || error("@code_ir f(args...)")
  f, args = ex.args[1], ex.args[2:end]
  :(code_ir($(esc(f)), typesof($(esc.(args)...))))
end

macro code_ir(ex)
  code_irm(ex)
end

"""
    @code_adjoint f(args...)

Show the code Zygote generates to differentiate the call `f(args...)`:
the forward pass and the pullback (backward pass). This is useful for
debugging and for learning how Zygote works. To see the code before
Zygote transforms it, use `Zygote.@code_ir`.
Calls inside `f` appear as `_pullback` calls. If an `rrule` or `@adjoint`
exists for `f` itself, Zygote uses it instead of this code.

```julia
julia> foo(x) = sin(x) * 2;

julia> Zygote.@code_adjoint foo(1.0)
Zygote.Adjoint(1: (%3, %4 :: Zygote.Context, %1, %2)
  %5 = Zygote._pullback(%4, Main.sin, %2)
  %6 = Base.getindex(%5, 1)
  %7 = Base.getindex(%5, 2)
  %8 = Zygote._pullback(%4, Main.:*, %6, 2)
  %9 = Base.getindex(%8, 1)
  %10 = Base.getindex(%8, 2)
  return %9, 1: (%1)
  %2 = Zygote.unbuffer(%1)
  %3 = (@10)(%2)
  %4 = Zygote.gradindex(%3, 2)
  %5 = (@7)(%4)
  %6 = Zygote.gradindex(%5, 2)
  %7 = Zygote.tuple(nothing, %6)
  return %7)
```
"""
macro code_adjoint(ex)
  :(Adjoint($(code_irm(ex)), varargs = varargs($(esc(:($InteractiveUtils.@which $ex))), length(($(esc.(ex.args)...),)))))
end
