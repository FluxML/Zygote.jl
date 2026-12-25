using Base: RefValue
using Base: ismutabletype

# Interfaces

accum() = nothing
accum(x) = x

accum(x, y) =
  x === nothing ? y :
  y === nothing ? x :
  x + y

# Unrolled because `map` over tuples of ≥ 32 elements and splats of ≥ 33 arguments are not,
# which made backward passes over long tuples quadratic and allocation-heavy.
# The non-generated branches are what inference sees for non-concrete types.
# `nothing` arguments are dropped up front, leaving fewer (and more often tuple-only) arguments.
function accum(x, y, zs...)
  if @generated
    args = Any[:x, :y, [:(zs[$i]) for i in 1:length(zs)]...]
    keep = findall(!isequal(Nothing), Any[x, y, zs...])
    length(keep) < length(args) && return :(accum($(args[keep]...)))
    ex = :(accum(x, y))
    for i in 1:length(zs)
      ex = :(accum($ex, zs[$i]))
    end
    ex
  else
    accum(accum(x, y), zs...)
  end
end

function accum(x::Tuple, y::Tuple)
  if @generated
    N = min(length(x.parameters), length(y.parameters))
    Expr(:tuple, [:(accum(x[$i], y[$i])) for i in 1:N]...)
  else
    map(accum, x, y)
  end
end

# The `getindex` adjoints give mostly-`nothing` tuples. Accumulating each position over its
# non-`nothing` entries avoids rebuilding the whole tuple at every step (quadratic in its length).
function accum(x::Tuple, y::Tuple, z::Tuple, zs::Tuple...)
  if @generated
    args = Any[:x, :y, :z, [:(zs[$i]) for i in 1:length(zs)]...]
    types = Any[x, y, z, zs...]
    N = length(x.parameters)
    all(t -> length(t.parameters) == N, types) || return :(accum(accum(x, y), z, zs...))
    Expr(:tuple, [:(accum($([:($a[$i]) for (a, t) in zip(args, types) if t.parameters[i] !== Nothing]...)))
                  for i in 1:N]...)
  else
    accum(accum(x, y), z, zs...)
  end
end

# Two or more: `accum(x)`, left by the n-ary methods above dropping `nothing`s, must not copy `x` (#1748).
accum(x::AbstractArray, y::AbstractArray, zs::AbstractArray...) =
  Base.broadcast_preserving_zero_d(accum, x, y, zs...)
accum(::Tuple{}, ::NamedTuple{}) = ()
accum(::NamedTuple{}, ::Tuple{}) = ()

@generated function accum(x::NamedTuple, y::NamedTuple)
  # assumes that y has no keys apart from those also in x
  fieldnames(y) ⊆ fieldnames(x) || throw(ArgumentError("$y keys must be a subset of $x keys"))

  grad(field) = field in fieldnames(y) ? :(y.$field) : :nothing
  Expr(:tuple, [:($f=accum(x.$f, $(grad(f)))) for f in fieldnames(x)]...)
end

function accum(x::RefValue, y::RefValue)
  @assert x === y
  return x
end
function accum(x::NamedTuple, ref::RefValue)
    # We do not actually do any accumulation here, because the ref will already have been mutated.
  fieldnames(typeof(ref[])) ⊆ fieldnames(typeof(x)) || throw(ArgumentError("$(ref[]) keys from Ref must be a subset of $x keys"))
  ref
end
function accum(ref::RefValue, x::NamedTuple)
    # We do not actually do any accumulation here, because the ref will already have been mutated.
  fieldnames(typeof(x)) ⊆ fieldnames(typeof(ref[])) || throw(ArgumentError("$x keys must be a subset of $(ref[]) keys from Ref"))
  ref
end

accum(x::NamedTuple, y::ChainRulesCore.Tangent) = accum(x, wrap_chainrules_output(y))
accum(x::ChainRulesCore.Tangent, y::NamedTuple) = accum(wrap_chainrules_output(x), y)

# Deferred cotangents (#1741, #1722)

"""
    Deferred{T}(f, depth)

The function of a `Thunk` of `f()::T`, computed at most once, as it may be shared or
unthunked more than once. `depth` is the length of the chain of `Deferred`s it waits on,
which a loop could make arbitrarily long, each link holding what its value is computed from
(e.g. the arrays of a broadcast). `f` is untyped so that the type doesn't grow with it.
"""
mutable struct Deferred{T}
  f::Any
  depth::Int
  val::T
  Deferred{T}(f, depth) where {T} = new{T}(f, depth)
end

function (d::Deferred{T})() where {T}
  f = d.f
  if f !== nothing
    d.val = f()::T
    d.f = nothing
    d.depth = 0
  end
  return d.val
end

# The `i`-th of a tuple of cotangents in a `Deferred`, each of which may be deferred too.
struct DeferredSlot{i,D<:Deferred}
  d::D
end
DeferredSlot{i}(d::D) where {i,D} = DeferredSlot{i,D}(d)
(s::DeferredSlot{i})() where {i} = unthunk(s.d()[i])

const DeferredThunk = Thunk{<:Union{Deferred,DeferredSlot}}

defer_depth(x) = 0
defer_depth(x::Thunk{<:Deferred}) = x.f.depth
defer_depth(x::Thunk{<:DeferredSlot}) = x.f.d.depth

const MAX_DEFER_DEPTH = 8

function deferred(::Type{T}, f, depth) where {T}
  d = Deferred{T}(f, depth)
  depth > MAX_DEFER_DEPTH && d()
  return d
end

# A rule's thunk unthunks to ChainRules tangents (e.g. an array of `ZeroTangent()`s, #1740),
# which Zygote's own pullbacks can't take.
_unthunk(x) = x
_unthunk(x::AbstractThunk) = unthunk_tangent(x)

_unthunked(f, xs...) = f(map(_unthunk, xs)...)

"""
    defer(f, xs...)

`f(unthunk.(xs)...)`, deferred if it is a number: the cotangent of a scalar is often a
reduction (read back to the host on a GPU) that is then dropped, being that of a constant.
So is an array if all `xs` were deferred by Zygote, as the cotangents of data used repeatedly
in broadcasts (#1722), but not by rules, as those of the weights of `W * x` in a loop.
"""
function defer(f::F, xs::Vararg{Any,N}) where {F,N}  # specialized, for `promote_op` to be inferred
  T = Base.promote_op(_unthunked, F, map(Core.Typeof, xs)...)
  isconcretetype(T) && (T <: Number || T <: AbstractArray{<:Number} && all(x -> x isa DeferredThunk, xs)) ||
    return _unthunked(f, xs...)
  return Thunk(deferred(T, () -> _unthunked(f, xs...), maximum(defer_depth, xs) + 1))
end

# Nested AD cannot differentiate the construction of a `Thunk`, so evaluate eagerly.
_pullback(cx::AContext, ::typeof(defer), f, xs...) = _pullback(cx, _unthunked, f, xs...)

_deferrable(::Type) = false
_deferrable(::Type{<:Number}) = true
_deferrable(::Type{<:AbstractArray{<:Number}}) = true
_deferrable(::Type{Thunk{Deferred{T}}}) where {T} = _deferrable(T)

defer_pullback(s::S, dy::D) where {S,D} = defer_pullback(s, dy, Base.promote_op(_unthunked, S, D))

# Only when it is known which cotangents are `nothing`: a thunk of `nothing` would reach rules.
@generated function defer_pullback(s, dy, ::Type{T}) where {T}
  T === Nothing && return :nothing
  Ts = T <: Tuple && isconcretetype(T) ? fieldtypes(T) : ()
  all(S -> S === Nothing || _deferrable(S), Ts) && any(_deferrable, Ts) || return :(s(dy))
  slots = [S === Nothing ? :nothing : :(Thunk(DeferredSlot{$i}(dxs))) for (i, S) in enumerate(Ts)]
  return :(dxs = _deferred_pullback($T, s, dy); $(Expr(:tuple, slots...)))
end
_deferred_pullback(::Type{T}, s, dy) where {T} = deferred(T, () -> s(_unthunk(dy)), defer_depth(dy) + 1)

# Eager under nested AD, like `defer`.
_pullback(cx::AContext, ::typeof(defer_pullback), s, dy) =
  _pullback(cx, (s, dy) -> s(dy), s, dy)

accum(x::Nothing, y::AbstractThunk) = y
accum(x::AbstractThunk, y::Nothing) = x

accum(x, y::AbstractThunk) = accum(x, _unthunk(y))
accum(x::AbstractThunk, y) = accum(_unthunk(x), y)
accum(x::AbstractThunk, y::AbstractThunk) = defer(accum, x, y)
accum(x::Number, y::AbstractThunk) = defer(accum, x, y)
accum(x::AbstractThunk, y::Number) = defer(accum, x, y)

# In-place accumulation (#365)

const BufferArray = Union{Array{<:Number},AbstractGPUArray{<:Number}}
# Of the entries of an array of e.g. arrays or structs, `nothing` where there is none yet
const ElementArray = Array{>:Nothing}

"""
    AccumBuffer(data, project=identity)

A cotangent array allocated by `accum!!`, and referenced by nothing but the sum
being accumulated, so that further cotangents can be added into it in place. Otherwise
each `x[i]` in a loop would copy the whole cotangent of `x`.

The reverse pass uses each partial sum once, and calls `unbuffer` on it before
handing it to a pullback or returning it, so the buffer never escapes. For
wrapped arrays this is when `project` restores the structure of the sum.

It is mutable to be allocated once, instead of boxed anew at each step of a loop.
"""
mutable struct AccumBuffer{A<:Union{BufferArray,ElementArray,Diagonal},P}
  const data::A
  const project::P
end
AccumBuffer(data) = AccumBuffer(data, identity)

const ElementBuffer = AccumBuffer{<:ElementArray}

# Whether a type is, or a tuple of that type contains, an `S`
_holds(S, T) = T <: S || (T <: Union{Tuple,NamedTuple} && any(F -> _holds(S, F), fieldtypes(T)))

unbuffer(x) = x
unbuffer(x::AccumBuffer) = x.project(x.data)
unbuffer(x::ElementBuffer) = _narrow(x.data)
unbuffer(x::NamedTuple) = map(unbuffer, x)
@generated unbuffer(x::Tuple) = _holds(AccumBuffer, x) ? :(map(unbuffer, x)) : :x

"""
    accum!!(x, y, zs...)

Like `accum`, but may return an `AccumBuffer`, and mutates any `AccumBuffer` it is given.
"""
accum!!() = nothing
accum!!(x) = x

accum!!(x, y) = accum(unbuffer(x), unbuffer(y))
accum!!(x, ::Nothing) = x
accum!!(::Nothing, y) = y
accum!!(::Nothing, ::Nothing) = nothing

accum!!(x::Union{AbstractArray,AbstractThunk}, y::Union{AbstractArray,AbstractThunk}) =
  x isa IndexedCotangent || y isa IndexedCotangent ? _accum_indexed(x, y) : _buffer(_unthunk(x), _unthunk(y))
accum!!(x::AbstractThunk, y::AbstractThunk) =
  x isa IndexedCotangent || y isa IndexedCotangent ? _accum_indexed(x, y) : defer(_buffer, x, y)
accum!!(x::DeferredThunk, y::DeferredThunk, zs::DeferredThunk...) = defer(accum, x, y, zs...)
# Kept as entries for the pullback of the wrapper, see `wrapper_cotangent`
accum!!(x::EntryThunk{<:FlippedOrProjected}, y::EntryThunk{<:FlippedOrProjected}, zs::EntryThunk{<:FlippedOrProjected}...) =
  Thunk(IndexSum((x, y, zs...)))

accum!!(x::AccumBuffer, y) = _add!!(x, y)
@inline accum!!(x::AccumBuffer, y::EntryThunk) = _add!!(x, y)
accum!!(x, y::AccumBuffer) = _add!!(y, x)
accum!!(x::AccumBuffer, y::AccumBuffer) = _add!!(x, unbuffer(y))
accum!!(x::AccumBuffer, ::Nothing) = x
accum!!(::Nothing, y::AccumBuffer) = y

@generated function accum!!(x::NamedTuple, y::NamedTuple, zs::NamedTuple...)
  types = (x, y, zs...)
  all(t -> fieldnames(t) ⊆ fieldnames(x), types) ||
    return :(accum(unbuffer(x), unbuffer(y), map(unbuffer, zs)...))
  args = (:x, :y, (:(zs[$i]) for i in 1:length(zs))...)
  terms(f) = [:($a.$f) for (a, t) in zip(args, types) if f in fieldnames(t) && fieldtype(t, f) !== Nothing]
  Expr(:tuple, [:($f=accum_field!!($(terms(f)...))) for f in fieldnames(x)]...)
end

@generated function accum!!(x::Tuple, y::Tuple, zs::Tuple...)
  types = (x, y, zs...)
  args = (:x, :y, (:(zs[$i]) for i in 1:length(zs))...)
  any(T -> _holds(Union{AbstractArray,AbstractThunk,AccumBuffer}, T), types) || return :(accum($(args...)))
  allequal(map(fieldcount, types)) || return :(accum($((:(unbuffer($a)) for a in args)...)))
  terms(i) = [:($a[$i]) for (a, t) in zip(args, types) if fieldtype(t, i) !== Nothing]
  Expr(:tuple, [:(accum_field!!($(terms(i)...))) for i in 1:fieldcount(x)]...)
end

accum_field!!(xs...) = accum!!(xs...)
accum_field!!(x::SingleIndexCotangent, y::SingleIndexCotangent, zs::SingleIndexCotangent...) =
  Thunk(IndexSum((x, y, zs...)))

# Unrolled like `accum(x, y, zs...)`, which it defers to when nothing can be buffered
# (keeping its position-wise accumulation of tuples). Without a buffer to add into,
# arrays are summed by one broadcast, as `accum` does.
function accum!!(x, y, zs...)
  if @generated
    args = Any[:x, :y, [:(zs[$i]) for i in 1:length(zs)]...]
    types = Any[x, y, zs...]
    any(T -> T <: Union{AbstractArray,AbstractThunk,AccumBuffer,NamedTuple}, types) ||
      return :(accum($(args...)))
    keep = findall(!isequal(Nothing), types)
    length(keep) < length(args) && return :(accum!!($(args[keep]...)))
    if any(T -> T <: IndexedCotangent, types)
      # to add each in place: first any buffer, last what is cheap to add to one
      if all(T -> T <: Union{AbstractArray,AbstractThunk,AccumBuffer}, types)
        args = args[sortperm(types; by = T -> T <: AccumBuffer ? 1 : T <: IndexedCotangent ? 3 : 2)]
      end
    else
      all(T -> T <: AbstractThunk, types) && return :(defer(_buffer, $(args...)))
      all(T -> T <: Union{AbstractArray,AbstractThunk}, types) &&
        return :(_buffer($([:(_unthunk($a)) for a in args]...)))
    end
    foldl((ex, a) -> :(accum!!($ex, $a)), args)
  else
    accum!!(accum!!(x, y), zs...)
  end
end

# `accum` of arrays broadcasts into a fresh array, which can then be owned, but passes on a lone
# one (#1748). These are told apart by type, as loops and sums of `x[i]` are slow if the type of
# the result isn't inferred.
_buffer(x::AbstractArray, ::Nothing...) = x
_buffer(::Nothing, y, zs...) = _buffer(y, zs...)
function _buffer(x, ys...)
  z = accum(any(y -> y isa AnyGPUArray, ys) ? x : _flat_gpu(x), ys...)
  z isa BufferArray || return z
  return AccumBuffer(any(y -> _mightalias(z, y), (x, ys...)) ? copy(z) : z)
end
_mightalias(z, x) = x isa AbstractArray && Base.mightalias(z, x)

# The cotangent of `x[inds...]` is added in place, to an array made from the other one or itself.
_accum_indexed(x::IndexedCotangent, y) = _accum_indexed(y, x)
_accum_indexed(x::IndexedCotangent, y::IndexedCotangent) = _add!!(_own(x), y)
function _accum_indexed(x, y::IndexedCotangent)
  y isa EntryCotangent{<:ProjectedMatrix} && return _add!!(_own(y), _unthunk(x))
  b = _own(x)
  return b isa AccumBuffer ? _add!!(b, y) : _add!!(_own(y), b)
end

# `x` in a new array, if it can be a buffer
_own(x) = x
_own(x::AbstractThunk) = _own(_unthunk(x))
_own(x::BufferArray) = AccumBuffer(copy(x))
_own(x::ChainRules.OneElement) = _own_new(_dense(x))
_own(t::IndexThunk) = _own_new(wrap_chainrules_output(t.f()))
# Project the sum once. Projecting each entry of e.g. a Symmetric matrix
# would allocate a whole matrix per read.
_own(t::Union{Thunk{<:IndexCotangent{<:ProjectedMatrix}},Thunk{<:IndexCotangent{<:Any,ParentEntry}}}) = entry_buffer(t.f)
_own(t::IndexSumThunk) = _own(t.f)
_own(t::ElementThunk) = (dx = element_adjoint(t.f); dx === nothing ? nothing : AccumBuffer(dx))
_own(s::IndexSum) = foldl(_add!!, Base.tail(s.terms); init=_own(first(s.terms)))
_own_new(x) = x isa BufferArray ? AccumBuffer(x) : x
_own_new(x::ChainRules.OneElement) = _own(x)

function _dense(x::ChainRules.OneElement{T}) where {T}
  dx = fill!(similar(Array{T}, axes(x)), zero(T))
  dx[x.ind...] = x.val
  return dx
end

_add!!(x, y) = accum(x, _unthunk(y))
_add!!(b::AccumBuffer, ::Nothing) = b
_add!!(b::AccumBuffer, y::AbstractThunk) = _add!!(b, _unthunk(y))
_add!!(b::AccumBuffer, y::IndexSumThunk) = foldl(_add!!, y.f.terms; init=b)
@inline function _add!!(b::AccumBuffer, y::IndexThunk)
  dx, c = b.data, y.f
  dy = slice_cotangent(c)
  dy isa AbstractZero && return b
  if axes(dx) == axes(c.x) && promote_type(eltype(dx), eltype(dy)) == eltype(dx) &&
     (dx isa AbstractGPUArray) == (c.x isa AnyGPUArray)
    project = index_projector(c.x)
    if b.project === project || b.project === identity
      addindex!(dx, dy, c.inds)
      return b.project === project ? b : AccumBuffer(dx, project)
    end
  end
  return _buffer(unbuffer(b), index_adjoint(c.x, dy, c.inds))
end
_add!!(b::AccumBuffer, y) = accum(unbuffer(b), y)
function _add!!(b::AccumBuffer, y::AbstractArray)
  b.project === identity || return _add_projected!!(b, y)
  x = b.data
  # `add!!` adds a `OneElement` (from scalar `getindex`) in O(1).
  if ChainRulesCore.is_inplaceable_destination(x) && axes(x) == axes(y) &&
     promote_type(eltype(x), eltype(y)) == eltype(x) &&
     Broadcast.combine_styles(x, y) isa Broadcast.DefaultArrayStyle
    add!!(x, y)
    return b
  end
  return _buffer(x, y)
end
function _add!!(b::AccumBuffer{<:AbstractGPUArray{<:Number}}, y::AbstractArray)
  x = b.data
  _on_gpu(y) && axes(x) == axes(y) && promote_type(eltype(x), eltype(y)) == eltype(x) ||
    return _buffer(x, y)
  x .+= y
  return b
end

# `project` is linear, so can wait for the end of the sum here too.
function _add_projected!!(b::AccumBuffer, y)
  x = b.data
  axes(x) == axes(y) && eltype(y) <: Number && !(y isa AnyGPUArray) || return _buffer(unbuffer(b), y)
  x isa Diagonal && (y = Diagonal(y))
  promote_type(eltype(x), eltype(y)) == eltype(x) || return AccumBuffer(x + y, b.project)
  x isa Diagonal ? (x.diag .+= y.diag) :
    ChainRulesCore.is_inplaceable_destination(x) ? add!!(x, y) : (x .+= y)
  return b
end

_add!!(b::ElementBuffer, ::Nothing) = b
_add!!(b::ElementBuffer, y::ElementThunk) = addelement!!(b, element_cotangent(y.f), y.f.ind)
function _add!!(b::ElementBuffer, y::AbstractArray)
  axes(b.data) == axes(y) || return accum(unbuffer(b), y)
  return foldl((b, i) -> addelement!!(b, y[i], i), eachindex(IndexLinear(), y); init=b)
end

# Nested AD differentiates the reverse pass, so must not see the mutation.
_pullback(cx::AContext, ::typeof(accum!!), xs...) = _pullback(cx, accum, xs...)
@_adjoint_keepthunks unbuffer(x) = unbuffer(x), Δ -> (Δ,)

# Core functions
@_adjoint_keepthunks deepcopy(x) = deepcopy(x), ȳ -> (ȳ,)

@_adjoint_keepthunks (::Type{V})(x...) where V<:Val = V(x...), _ -> nothing

@_adjoint_keepthunks ifelse(cond::Bool, t, f) =
  ifelse(cond, t, f),
  Δ -> cond ? (nothing, Δ, zero(Δ)) : (nothing, zero(Δ), Δ)

@_adjoint_keepthunks Base.typeassert(x, T) = Base.typeassert(x, T), Δ -> (Δ, nothing)

accum_param(::Context{false}, _, Δ) = Δ
@generated function accum_param(cx::Context, x, Δ)
  isbitstype(x) && return :(Δ)
  quote
    if haskey(cache(cx), x)
      cache(cx)[x] = accum(cache(cx)[x],Δ)
      return
    else
      return Δ
    end
  end
end

function accum_global(cx::Context, ref, x̄)
  (x̄ === nothing || isconst(ref.mod, ref.name)) && return
  gs = cache(cx)
  gs[ref] = accum(get(gs, ref, nothing), x̄)
  return
end

unwrap(x) = x

@_adjoint_keepthunks unwrap(x) = unwrap(x), x̄ -> (accum_param(__context__, x, x̄),)

unwrap(ref, x) = x

@_adjoint_keepthunks unwrap(ref, x) = unwrap(x), function (x̄)
  accum_global(__context__, ref, x̄)
  (accum_param(__context__, x, x̄),)
end

function global_set(ref, val)
    setglobal!(ref.mod, ref.name, val)
end

@_adjoint_keepthunks! function global_set(ref, x)
  global_set(ref, x), function (x̄)
    gs = cache(__context__)
    x̄ = accum(get(gs, ref, nothing), x̄)
    gs[ref] = nothing
    return (nothing, x̄)
  end
end

# Tuples

using Base: tail

# The thunks of the elements are kept, but a thunk for the whole tuple, such as ChainRules'
# rules for `x .* (1, 2)` give, has to be unthunked into one (#1755).
@_adjoint_keepthunks tuple(xs...) = xs, _unthunk_whole

@generated onehot_tuple(::Val{N}, ::Val{i}, Δ) where {N,i} =
  Expr(:tuple, [j == i ? :Δ : :nothing for j in 1:N]...)

@_adjoint_keepthunks function literal_getindex(xs::NTuple{N,Any}, ::Val{i}) where {N,i}
  val = xs[i]
  function back(Δ)
    accum_param(__context__, val, Δ) === nothing && return
    return onehot_tuple(Val(N), Val(i), Δ), nothing
  end
  val, back
end

@_adjoint_keepthunks function getindex(xs::NTuple{N,Any}, i::Integer) where N
  val = xs[i]
  function back(Δ)
    accum_param(__context__, val, Δ) === nothing && return
    return ntuple(j -> i == j ? Δ : nothing, Val(N)), nothing
  end
  return val, back
end

@_adjoint_keepthunks getindex(xs::NTuple{N,Any}, r::AbstractUnitRange) where N =
  (xs[r], Δ -> (ntuple(j -> j in r ? Δ[findfirst(isequal(j), r)] : nothing, Val(N)), nothing))

@_adjoint_keepthunks function getindex(xs::NTuple{N,Any}, r::AbstractVector) where N
  val = xs[r]
  function back(Δ)
    dxs = ntuple(Val(length(xs))) do x
      total = nothing
      for r_i in eachindex(r)
        r[r_i] === x || continue
        total = accum(total, Δ[r_i])
      end
      return total
    end
    return (dxs, nothing)
  end
  val, back
end

function _pullback(cx::AContext, ::typeof(literal_indexed_iterate), xs::Tuple, ::Val{i}) where i
  y, b = _pullback(cx, literal_getindex, xs, Val(i))
  back(::Nothing) = nothing
  back(ȳ) = b(ȳ[1])
  (y, i+1), back
end

function _pullback(cx::AContext, ::typeof(literal_indexed_iterate), xs::Tuple, ::Val{i}, st) where i
  y, b = _pullback(cx, literal_getindex, xs, Val(i))
  back(::Nothing) = nothing
  back(ȳ) = (b(ȳ[1])..., nothing)
  (y, i+1), back
end

function _pullback(cx::AContext, ::typeof(literal_indexed_iterate), p::Pair, ::Val{i}, st...) where i
  y, b = _pullback(cx, literal_getfield, p, Val(fieldname(typeof(p), i)))
  function back(ȳ)
    dxs = ȳ === nothing ? nothing : b(ȳ[1])
    return dxs === nothing ? nothing : (nothing, dxs[2], nothing, map(_ -> nothing, st)...)
  end
  return (y, i+1), back
end

# Needed for iteration lowering
@_adjoint_keepthunks Core.getfield(xs::NTuple{N,Any}, i::Int) where N =
  (xs[i], Δ -> (ntuple(j -> i == j ? Δ : nothing, Val(N)), nothing))

@_adjoint_keepthunks Core.getfield(xs::NamedTuple{K,<:NTuple{N,Any}}, i::Int) where {K,N} =
  (xs[i], Δ -> (NamedTuple{K}(ntuple(j -> i == j ? Δ : nothing, Val(N))), nothing))

@_adjoint_keepthunks function Base.first(xs::Tuple)
  drest = map(_->nothing, tail(xs))
  first(xs), Δ -> ((Δ, drest...),)
end

@_adjoint_keepthunks Base.tail(xs::Tuple) = tail(xs), x̄s -> ((nothing, x̄s...),)

_empty(x) = length(x)
_empty(x::Union{Tuple,NamedTuple}) = map(_->nothing, x)

# A splatted array gets an array cotangent, so that it can be accumulated with the cotangents of
# its other uses (#731, #1717).
#
# `Z` is the element type of an array of numbers, so that the cotangent of an element the function
# doesn't use can be a zero of that type, and `Nothing` otherwise. It is a type parameter and not
# a field, which would make the struct, and the closure that holds it, larger.
struct SplatArray{A<:Tuple,Z}
  axes::A
  length::Int
end
SplatArray(axes::Tuple, length::Int, ::Type{Z}=Nothing) where {Z} = SplatArray{typeof(axes),Z}(axes, length)

_empty(x::AbstractArray) = SplatArray(axes(x), length(x), _splat_type(x))

_splat_type(x::AbstractArray{T}) where {T<:Number} = isconcretetype(T) ? T : Nothing
_splat_type(x::AbstractArray) = Nothing

# The elements that aren't used get `nothing`. For an array of numbers they become zeros, so
# that the cotangent is a numeric array (#1765), and no element used at all gives `nothing`.
function _splat_cotangent(dxs::AbstractArray{E}, ::Type{Z}) where {E,Z}
  # Numbers are not `nothing` or thunks, so when every cotangent is one (known from the element
  # type, as when all of the elements are used) the array is the gradient already.
  E <: Number && return dxs
  all(isnothing, dxs) && return nothing
  # The cotangents of the elements may be thunks, such as a broadcast's deferred reductions.
  # An array of thunks can't go through further pullbacks, so they are unthunked here.
  any(dx -> dx isa AbstractThunk, dxs) && (dxs = map(unthunk_tangent, dxs))
  (Z === Nothing || !any(isnothing, dxs)) && return dxs
  T = mapreduce(typeof, promote_type, Iterators.filter(!isnothing, dxs); init = Z)
  T <: Number || return dxs
  return T[dx === nothing ? zero(T) : dx for dx in dxs]
end

# The flat tuple of cotangents is consumed from the left. Taking the `tail` of a long tuple or
# slicing it specialises on its length, which made the first gradient take seconds for a hundred
# arguments (#1716), so a long one is consumed as a vector instead.
_tail(xs::Tuple) = length(xs) > 32 ? _tail(collect(xs)) : tail(xs)
_tail(xs::AbstractVector) = @view xs[2:end]

_unapply(t::SplatArray, xs::Tuple) = _unapply(t, collect(xs))

_splat_eltype(::SplatArray{A,Z}) where {A,Z} = Z

function _unapply(t::SplatArray, xs::AbstractVector)
  n = t.length
  dx = n == 0 ? nothing : _splat_cotangent(reshape(xs[1:n], t.axes), _splat_eltype(t))
  dx, @view xs[n+1:end]
end

_unapply(t::Integer, xs::AbstractVector) = Tuple(xs[1:t]), @view xs[t+1:end]
_unapply(t::Integer, xs::Tuple) = xs[1:t], xs[t+1:end]
_unapply(t, xs) = first(xs), _tail(xs)
_unapply(t::Tuple{}, xs) = (), xs

function _unapply(t::Tuple, xs)
  t1, xs1 = _unapply(first(t), xs)
  t2, xs2 = _unapply(tail(t), xs1)
  (t1, t2...), xs2
end

function _unapply(t::NamedTuple{K}, xs) where K
  t, rst = _unapply(Tuple(t), xs)
  NamedTuple{K}(t), rst
end

unapply(t, xs) = _unapply(t, xs)[1]

# Whether iterating a `T` calls the function of a generator
_generates(::Type) = false
_generates(::Type{<:Base.Generator}) = true
_generates(::Type{<:Iterators.Enumerate{I}}) where {I} = _generates(I)
_generates(::Type{<:Iterators.Take{I}}) where {I} = _generates(I)
_generates(::Type{<:Union{Iterators.Zip{Is},Iterators.ProductIterator{Is}}}) where {Is} = any(_generates, fieldtypes(Is))
@generated _has_generator(x) = _generates(x)
@generated _collected_in_splat(args::Tuple) = any(T -> _generates(T) || T <: Base.ValueIterator, fieldtypes(args))

# Calling the builtin directly avoids the inference recursion limit that the
# Core._apply wrapper can trigger in nested splats (#1810).
@_adjoint_keepthunks! function Core._apply(f, args...)
  y, back = Core._apply_iterate(iterate, _pullback, (__context__, f), args...)
  st = map(_empty, args)
  y, function (Δ)
    Δ = back(Δ)
    Δ === nothing ? nothing :
      (first(Δ), unapply(st, _tail(Δ))...)
  end
end

@_adjoint_keepthunks! function Core._apply_iterate(::typeof(iterate), f, args...)
  _collected_in_splat(args) && return _splat_generators_pullback(__context__, f, args)
  y, back = Core._apply_iterate(iterate, _pullback, (__context__, f), args...)
  st = map(_empty, args)
  y, function (Δ)
    Δ = back(Δ)
    Δ === nothing ? nothing :
      (nothing, first(Δ), unapply(st, _tail(Δ))...)
  end
end

# A splatted generator is collected first, see `_collect_generators`, and so are the values
# of a dictionary, whose cotangent can't be a tuple.
function _splat_generators_pullback(cx, f, args)
  xs_backs = map(arg -> _pullback(cx, _collect_if_generator, arg), args)
  y, back = _pullback(cx, Core._apply_iterate, iterate, f, map(first, xs_backs)...)
  return y, function (Δ)
    dxs = back(Δ)
    dxs === nothing && return nothing
    dargs = map((x_back, dx) -> gradindex(last(x_back)(dx), 2), xs_backs, Base.tail(Base.tail(Base.tail(dxs))))
    return (nothing, dxs[3], dargs...)
  end
end

# Structs

deref!(x) = x

function deref!(x::Ref)
  d = x[]
  x[] = nothing
  return d
end

@generated nt_nothing(x) = Expr(:tuple, [:($f=nothing) for f in fieldnames(x)]...)

@generated pair(::Val{k}, v) where k = :($k = v,)

function field_tangent(cx, x, ::Val{f}, Δ) where f
  key = f isa Int ? fieldname(typeof(x), f) : f
  if isimmutable(x)
    dx = (; nt_nothing(x)..., pair(Val(key), Δ)...)
    return _project(x, dx)
  else
    dx = grad_mut(cx, x)
    dx[] = (; dx[]..., pair(Val(key), accum(getfield(dx[], key), Δ))...)
    return dx
  end
end
field_tangent(cx, x::Tuple, i::Val, Δ) = onehot_tuple(Val(length(x)), i, Δ)
field_tangent(cx, x::Module, i::Val, Δ) = nothing

@_adjoint_keepthunks function literal_getfield(x, ::Val{f}) where f
  val = getfield(x, f)
  function back(Δ)
    accum_param(__context__, val, Δ) === nothing && return
    return (field_tangent(__context__, x, Val(f), Δ), nothing)
  end
  unwrap(val), back
end

# Preserve the memory order and bounds check on the original read.
@_adjoint_keepthunks function getfield(x, f, option, rest...)
  val = getfield(x, f, option, rest...)
  function back(Δ)
    accum_param(__context__, val, Δ) === nothing && return
    dx = field_tangent(__context__, x, Val(f), Δ)
    return (dx, nothing, nothing, map(_ -> nothing, rest)...)
  end
  unwrap(val), back
end

_pullback(cx::AContext, ::typeof(getfield), x, field_name::Symbol) =
  _pullback(cx, literal_getfield, x, Val(field_name))

# Field access by a non-literal integer index (e.g. `ColorTypes._comp(Val{N}, c)`
# lowers to `getfield(c, N)` with `N` a runtime `Int`). Convert the index to the
# field *name* and reuse the `Symbol` path, so the tangent is built with a valid
# field name rather than the bare integer. For a `Tuple`, `fieldname` returns the
# integer itself, which routes on to `literal_getindex` as usual. (Literal-integer
# `getfield` is already handled at IR level by `instrument_getfield!`.)
_pullback(cx::AContext, ::typeof(getfield), x, i::Int) =
  _pullback(cx, literal_getfield, x, Val(fieldname(typeof(x), i)))

function _pullback(cx::AContext, ::typeof(literal_getproperty), x::NamedTuple,
                   ::Val{property_name}) where {property_name}
  return _pullback(cx, literal_getfield, x, Val(property_name))
end
function _pullback(cx::AContext, ::typeof(literal_getindex), x::NamedTuple,
                   ::Val{key}) where {key}
  return _pullback(cx, literal_getfield, x, Val(key))
end

function _pullback(cx::AContext, ::typeof(literal_getproperty), x::Tuple,
                   ::Val{index}) where {index}
  return _pullback(cx, literal_getindex, x, Val(index))
end
function _pullback(cx::AContext, ::typeof(literal_getfield), x::Tuple,
                   ::Val{index}) where {index}
  return _pullback(cx, literal_getindex, x, Val(index))
end

# Reading a binding out of a `Module` is not differentiable: a module global is a
# constant from AD's point of view, never a differentiable input. Without these
# methods the source transform recurses through `getproperty(::Module, ::Symbol)`
# into the `getglobal` builtin, which has no IR and no adjoint — historically
# surfacing as a cryptic `UndefVarError: j` (issues #194, #252, #467, #619). The
# `accum_param` call keeps the legacy implicit-`Params` mode working when the
# binding's *value* (e.g. a qualified global array) is a tracked parameter.
function _pullback(cx::AContext, ::typeof(literal_getproperty), m::Module,
                   ::Val{property_name}) where {property_name}
  val = getproperty(m, property_name)
  module_getproperty_pullback(Δ) = (accum_param(cx, val, Δ); nothing)
  return val, module_getproperty_pullback
end
function _pullback(cx::AContext, ::typeof(literal_getfield), m::Module,
                   ::Val{field_name}) where {field_name}
  val = getfield(m, field_name)
  module_getfield_pullback(Δ) = (accum_param(cx, val, Δ); nothing)
  return val, module_getfield_pullback
end

grad_mut(x) = Ref{Any}(nt_nothing(x))

grad_mut(cx::Context, x) = _get!(() -> grad_mut(x), cache(cx), x)

# needed for reverse-over-reverse pending rrule for Base.get!
function _get!(default::Base.Callable, ch, x)
  if haskey(ch, x)
    ch[x]
  else
    ch[x] = default()
  end
end

@_adjoint_keepthunks! function setfield!(x, f, val)
  y = setfield!(x, f, val)
  g = grad_mut(__context__, x)
  y, function (_)
    Δ = getfield(g[], f)
    g[] = (;g[]...,pair(Val(f),nothing)...)
    (nothing, nothing, Δ)
  end
end

struct Jnew{T,G,splat}
  g::G
end

Jnew{T}(g) where T = Jnew{T,typeof(g)}(g)

@_adjoint_keepthunks! function __new__(T, args...)
  x = __new__(T, args...)
  g = !ismutabletype(T) || fieldcount(T) == 0 ? nothing : grad_mut(__context__, x)
  x, Jnew{T,typeof(g),false}(g)
end

@_adjoint_keepthunks! function __splatnew__(T, args)
  x = __splatnew__(T, args)
  g = !ismutabletype(T) || fieldcount(T) == 0 ? nothing : grad_mut(__context__, x)
  x, Jnew{T,typeof(g),true}(g)
end

# TODO captured mutables + multiple calls to `back`
@generated function (back::Jnew{T,G,false})(Δ::Union{NamedTuple,Nothing,RefValue}) where {T,G}
  !ismutabletype(T) && Δ == Nothing && return :nothing
  Δ = G == Nothing ? :Δ :
      Δ <: RefValue ? :(back.g[]) :
      :(accum(back.g[], Δ))
  quote
    x̄ = $Δ
    $(G == Nothing || :(back.g[] = nt_nothing($Δ)))
    (nothing, $(map(f -> :(x̄.$f), fieldnames(T))...))
  end
end

@generated function (back::Jnew{T,G,true})(Δ::Union{NamedTuple,Nothing,RefValue}) where {T,G}
  !ismutabletype(T) && Δ == Nothing && return :nothing
  Δ = G == Nothing ? :Δ : :(back.g)
  quote
    x̄ = $Δ
    $(G == Nothing || :($Δ = nt_nothing($Δ)))
    (nothing, ($(map(f -> :(x̄.$f), fieldnames(T))...),))
  end
end

(back::Jnew{T})(Δ) where T = error("Need an adjoint for constructor $T. Gradient is of type $(typeof(Δ))")
