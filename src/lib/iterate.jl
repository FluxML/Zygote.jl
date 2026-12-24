# Differentiating the code of `iterate` would record its bounds checks and the arithmetic of its
# state at each step of a loop, and nested AD fails on it for many iterators. The pullbacks below
# have the same type whether or not the loop ends there, so that the stack of a loop stays typed.

using Base.Iterators: Enumerate, Reverse, Zip

const IndexIterator = Union{UnitRange,AbstractRange{<:Integer},LinearIndices,CartesianIndices}
@_adjoint_keepthunks iterate(r::IndexIterator, i...) = iterate(r, i...), _ -> nothing

# For iterators `I` over the entries of an array `x`, given the linear index of the one read
struct EntryPullback{I,C<:AContext,X<:AbstractArray}
  cx::C
  x::X
  i::Int
end
EntryPullback(::Type{I}, cx::C, x::X, i) where {I,C,X} = EntryPullback{I,C,X}(cx, x, i)

function (b::EntryPullback{I})(Δ) where {I}
  Δ === nothing && return nothing
  dy = entry_cotangent(I, Δ[1])
  dy === nothing && return nothing
  _, back = _pullback(b.cx, getindex, b.x, b.i)
  dxs = back(dy)
  return dxs === nothing ? nothing : (nothing, iterator_cotangent(I, dxs[2]), nothing)
end

entry_cotangent(I, dy) = dy
iterator_cotangent(I, dx) = dx

_pullback(cx::AContext, ::typeof(iterate), x::Array) = _pullback(cx, iterate, x, 1)
_pullback(cx::AContext, ::typeof(iterate), x::Array, i::Int) = iterate(x, i), EntryPullback(Array, cx, x, i)

const HostWrapper = Union{StructuredMatrix,SubArray{<:Any,<:Any,<:Array},
  LinearAlgebra.Adjoint{<:Any,<:Array},LinearAlgebra.Transpose{<:Any,<:Array}}

_pullback(cx::AContext, ::typeof(iterate), x::HostWrapper) =
  iterate(x), EntryPullback(HostWrapper, cx, x, 1)
_pullback(cx::AContext, ::typeof(iterate), x::HostWrapper, state) =
  iterate(x, state), EntryPullback(HostWrapper, cx, x, next_index(x, state))

iterator_cotangent(::Type{Reverse}, dx) = (itr = dx,)

_pullback(cx::AContext, ::typeof(iterate), r::Reverse{<:Array}) =
  iterate(r), EntryPullback(Reverse, cx, r.itr, length(r.itr))
_pullback(cx::AContext, ::typeof(iterate), r::Reverse{<:Array}, state) =
  iterate(r, state), EntryPullback(Reverse, cx, r.itr, next_index(r.itr, state))

const ArrayPairs = Base.Pairs{<:Any,<:Any,<:IndexIterator,<:Array}
entry_cotangent(::Type{Base.Pairs}, dy) = gradindex(_unthunk(dy), 2)
iterator_cotangent(::Type{Base.Pairs}, dx) = (data = dx, itr = nothing)

function _pullback(cx::AContext, ::typeof(iterate), p::ArrayPairs, state...)
  x = getfield(p, :data)
  return iterate(p, state...), EntryPullback(Base.Pairs, cx, x, next_index(x, (getfield(p, :itr), state...)))
end

# The linear index of the next entry, or 0 at the end. The state may be that of an iterator of indices.
next_index(x, i::Integer) = i
function next_index(x, state::Tuple)
  y = iterate(state...)
  return y === nothing ? 0 : LinearIndices(x)[y[1]]
end
ChainRulesCore.@non_differentiable next_index(::Any, ::Any)

struct EnumeratePullback{B}
  back::B
end

function (b::EnumeratePullback)(Δ)
  Δ === nothing && return nothing
  dy = gradindex(_unthunk(Δ[1]), 2)
  dy === nothing && return nothing
  dxs = b.back((dy, nothing))
  return dxs === nothing ? nothing : (nothing, (itr = dxs[2],), nothing)
end

# `Enumerate` has a field `from` as of Julia 1.15
_pullback(cx::AContext, ::typeof(iterate), e::Enumerate) =
  _pullback(cx, iterate, e, (hasfield(typeof(e), :from) ? getfield(e, :from) : 1,))
function _pullback(cx::AContext, ::typeof(iterate), e::Enumerate, state)
  n, back = _pullback(cx, iterate, e.itr, Base.tail(state)...)
  y = n === nothing ? nothing : ((state[1], n[1]), (state[1] + 1, n[2]))
  return y, EnumeratePullback(back)
end

struct ZipPullback{B<:Tuple}
  backs::B
end

function (b::ZipPullback)(Δ)
  Δ === nothing && return nothing
  dys = _unthunk(Δ[1])
  dys === nothing && return nothing
  return (nothing, (is = map(_iterator_pullback, b.backs, dys),), nothing)
end
_iterator_pullback(back, ::Nothing) = nothing
_iterator_pullback(back, dy) = gradindex(back((dy, nothing)), 2)

# Those with a rule above. Iterating them has no side effects, so all of them can be, even at the end.
const ArrayZip = Zip{<:Tuple{Vararg{Union{IndexIterator,Array,HostWrapper,Reverse{<:Array},ArrayPairs}}}}

_pullback(cx::AContext, ::typeof(iterate), z::ArrayZip) =
  zip_pullback(map(x -> _pullback(cx, iterate, x), z.is))
_pullback(cx::AContext, ::typeof(iterate), z::ArrayZip, states) =
  zip_pullback(map((x, state) -> _pullback(cx, iterate, x, state), z.is, states))

function zip_pullback(ys_backs)
  ys = map(first, ys_backs)
  y = any(isnothing, ys) ? nothing : (map(first, ys), map(last, ys))
  return y, ZipPullback(map(last, ys_backs))
end
