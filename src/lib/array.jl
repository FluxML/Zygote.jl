using Random, FillArrays, AbstractFFTs
using SparseArrays: SparseArrays
using FillArrays: AbstractFill, getindex_value
using Base.Broadcast: broadcasted, broadcast_shape
using Distributed: pmap, AbstractWorkerPool
using LinearAlgebra: Diagonal, Hermitian, LowerTriangular, UpperTriangular
using LinearAlgebra: UnitLowerTriangular, UnitUpperTriangular
using LinearAlgebra: BlasFloat, ColumnNorm, LU, QRPivoted

@adjoint Array(xs::AbstractArray) = Array(xs), ȳ -> (ȳ,)
@adjoint Array(xs::Array) = Array(xs), ȳ -> (ȳ,)

@adjoint copy(x::AbstractArray) = copy(x), ȳ -> (ȳ,)

@adjoint function collect(x::Tuple)
  collect_tuple_pullback(dy) = (Tuple(dy),)
  collect(x), collect_tuple_pullback
end

@adjoint function collect(x::NamedTuple{names}) where names
  collect_namedtuple_pullback(dy) = (NamedTuple{names}(Tuple(dy)),)
  collect(x), collect_namedtuple_pullback
end

@adjoint function collect(x::AbstractArray)
  collect_array_pullback(dy) = (dy,)
  collect(x), collect_array_pullback
end

@adjoint function collect(d::Dict)
  ps = collect(d)
  collect_dict_pullback(Δ) = (_accum_pairs(__context__, d, ps, map(last_or_nothing, Δ)),)
  ps, collect_dict_pullback
end

# Array Constructors
@adjoint function (::Type{T})(x::Number, sz) where {T <: Fill}
    back(Δ::ChainRules.OneElement) = (isderiving() ? sum(Δ) : Δ.val, nothing)
    back(Δ::AbstractArray) = (lazy_cotangent(x, () -> sum(Δ)), nothing)
    back(Δ::NamedTuple) = (Δ.value, nothing)
    return Fill(x, sz), back
end

@adjoint (::Type{T})(sz) where {T<:Zeros} = T(sz), Δ->(nothing,)
@adjoint (::Type{T})(sz) where {T<:Ones} = T(sz), Δ->(nothing,)

"""
    OneElement(val, ind, axes) <: AbstractArray

Extremely simple `struct` used for the gradient of scalar `getindex`.
"""
struct OneElement{T,N,I,A} <: AbstractArray{T,N}
  val::T
  ind::I
  axes::A
  OneElement(val::T, ind::I, axes::A) where {T<:Number, I<:NTuple{N,Int}, A<:NTuple{N,AbstractUnitRange}} where {N} = new{T,N,I,A}(val, ind, axes)
end
Base.size(A::OneElement) = map(length, A.axes)
Base.axes(A::OneElement) = A.axes
Base.getindex(A::OneElement{T,N}, i::Vararg{Int,N}) where {T,N} = ifelse(i==A.ind, A.val, zero(T))


_zero(xs::AbstractArray{<:Number}, T::Type{Nothing}) = fill!(similar(xs), zero(eltype(xs)))
_zero(xs::AbstractArray{<:Number}, T) = fill!(similar(xs, T), false)
_zero(xs::AbstractArray, T) = fill!(similar(xs, Union{Nothing, T}), nothing)

_droplike(dy, dxv) = dy
_droplike(dy::Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose}, dxv::AbstractVector) =
  dropdims(dy; dims=2)

@adjoint getindex(::Type{T}, xs...) where {T} = T[xs...], dy -> (nothing, dy...)

_throw_mutation_error(f, args...) = error("""
Mutating arrays is not supported -- called $f($(join(map(typeof, args), ", ")), ...)
This error occurs when you ask Zygote to differentiate operations that change
the elements of arrays in place (e.g. setting values with x .= ...)

Possible fixes:
- avoid mutating operations (preferred)
- or read the documentation and solutions for this error
  https://fluxml.ai/Zygote.jl/latest/limitations
""")

@adjoint! setindex!(xs::AbstractArray, x...) = setindex!(xs, x...),
  _ -> _throw_mutation_error(setindex!, xs)

@adjoint! copyto!(xs, args...) = copyto!(xs, args...),
  _ -> _throw_mutation_error(copyto!, xs)

for f in [push!, pop!, pushfirst!, popfirst!]
  @eval @adjoint! $f(x::AbstractVector, ys...) = $f(x, ys...),
    _ -> _throw_mutation_error($f, x)
end

# General

@adjoint collect(x::Array) = collect(x), Δ -> (Δ,)

@adjoint permutedims(xs) = permutedims(xs), Δ -> (permutedims(Δ),)

@adjoint permutedims(xs::AbstractVector) = permutedims(xs), Δ -> (vec(permutedims(Δ)),)

@adjoint permutedims(xs, dims) = permutedims(xs, dims),
  Δ -> (permutedims(Δ, invperm(dims)), nothing)

@adjoint PermutedDimsArray(xs, dims) = PermutedDimsArray(xs, dims),
  Δ -> (PermutedDimsArray(Δ, invperm(dims)), nothing)

# `Δ` is normally an array (or an `AbstractThunk`, which `reshape` handles), but it
# can be a sentinel `nothing`/`AbstractZero` when `xs` is non-differentiable, e.g.
# `reshape(::Array{Bool}, ...)` (#1567). `reshape` has no method for those, so pass
# them straight through.
_reshape_pullback(Δ, sz) = reshape(Δ, sz)
_reshape_pullback(::Nothing, sz) = nothing
_reshape_pullback(Δ::AbstractZero, sz) = Δ

@adjoint reshape(xs, dims...) = reshape(xs, dims...),
  Δ -> (_reshape_pullback(Δ, size(xs)), map(_->nothing,dims)...)

# Typed array literals (`Float32[1 0 0 x]`, `Float32[1 0; 0 x]`) and the `;;`/`;;;`
# n-dimensional concatenation (`[x ;; 1]`) lower to `typed_hcat`/`typed_vcat`/
# `typed_hvcat`/`hvncat`, none of which have a ChainRules rule, so Zygote tried to
# differentiate their mutating `setindex!` fallback (#1413, #1572). Reuse the rules
# for the untyped `hcat`/`vcat`/`hvcat`/`cat`, which produce numerically identical
# values and identical cotangents (the element type only affects projection).
for (typed, untyped) in ((:typed_hcat, :hcat), (:typed_vcat, :vcat))
  @eval function _pullback(cx::AContext, ::typeof(Base.$typed), ::Type{T}, xs...) where {T}
    y, back = _pullback(cx, $untyped, xs...)
    function $(Symbol(typed, :_pullback))(Δ)
      dxs = back(Δ)
      dxs === nothing && return nothing  # e.g. the literal's value is not used
      return (nothing, nothing, Base.tail(dxs)...)
    end
    return Base.$typed(T, xs...), $(Symbol(typed, :_pullback))
  end
end

function _pullback(cx::AContext, ::typeof(Base.typed_hvcat), ::Type{T}, rows::Tuple{Vararg{Int}}, xs...) where {T}
  y, back = _pullback(cx, hvcat, rows, xs...)
  function typed_hvcat_pullback(Δ)
    dxs = back(Δ)
    dxs === nothing && return nothing
    return (nothing, nothing, nothing, Base.tail(Base.tail(dxs))...)
  end
  return Base.typed_hvcat(T, rows, xs...), typed_hvcat_pullback
end

function _pullback(cx::AContext, ::typeof(Base.hvncat), dim::Int, xs...)
  catdims(args...) = cat(args...; dims = dim)
  y, back = _pullback(cx, catdims, xs...)
  hvncat_pullback(Δ) = (nothing, nothing, Base.tail(back(Δ))...)
  return y, hvncat_pullback
end

# Splatting a vector of arrays (`vcat(vs...)`) lowers to `_apply_iterate`, whose generic pullback
# is specialised on `length(vs)`: the first gradient takes seconds and grows with it (#1687).
# Reuse the `reduce(vcat/hcat, vs)` rule instead. Vectors and matrices are not mixed because
# that rule would return matrix cotangents for the vectors.
const _VecOfVecOrVecOfMat = Union{AbstractVector{<:AbstractVector}, AbstractVector{<:AbstractMatrix}}

for cat in (:vcat, :hcat)
  @eval function _pullback(cx::AContext, ::typeof(Core._apply_iterate), ::typeof(iterate), ::typeof($cat), xs::_VecOfVecOrVecOfMat)
    isempty(xs) && return $cat(xs...), _ -> nothing  # `reduce` throws on empty input
    y, back = _pullback(cx, reduce, $cat, xs)
    function apply_iterate_cat_pullback(Δ)
      # ChainRules' `reduce(vcat/hcat)` pullbacks index the cotangent without unthunking it, which is
      # quadratic for a thunk (JuliaDiff/ChainRules.jl#860); remove once fixed upstream
      dxs = back(unthunk(Δ))
      dxs === nothing ? nothing : (nothing, nothing, nothing, dxs[3])
    end
    return y, apply_iterate_cat_pullback
  end
end

# Splatting a vector of numbers is a reshaped copy, so the cotangent of the vector is that of the result (#1716).
for cat in (:vcat, :hcat)
  @eval function _pullback(cx::AContext, ::typeof(Core._apply_iterate), ::typeof(iterate), ::typeof($cat), xs::AbstractVector{<:Number})
    apply_iterate_cat_pullback(Δ) = (nothing, nothing, nothing, vec(unthunk(Δ)))
    return $cat(xs...), apply_iterate_cat_pullback
  end
end

_repeat_counts(n::Integer) = (n,)
_repeat_counts(n) = Tuple(n)

# Each dim of the output, of size inner*S*outer, is viewed as (inner, S, outer) with
# inner varying fastest; the cotangent sums over the inner and outer axes.
function _repeat_pullback(Δ, xs, inner, outer)
  inner, outer = _repeat_counts(inner), _repeat_counts(outer)
  N = max(ndims(xs), length(inner), length(outer))
  reps(c, d) = d <= length(c) ? c[d] : 1
  shape = ntuple(3N) do k
    d, r = fldmod1(k, 3)
    r == 1 ? reps(inner, d) : r == 2 ? size(xs, d) : reps(outer, d)
  end
  sumdims = ntuple(i -> 3 * ((i - 1) ÷ 2) + (isodd(i) ? 1 : 3), 2N)
  return reshape(sum(reshape(Δ, shape); dims = sumdims), size(xs))
end

@adjoint function repeat(xs; inner=ntuple(_->1, ndims(xs)), outer=ntuple(_->1, ndims(xs)))
  repeat(xs, inner = inner, outer = outer), Δ -> (_repeat_pullback(Δ, xs, inner, outer),)
end

@adjoint repeat(x::AbstractVector, m::Integer) =
   repeat(x, m), ȳ -> (dropdims(sum(reshape(ȳ, length(x), :); dims=2); dims=2), nothing)

@adjoint function repeat(x::AbstractVecOrMat, m::Integer, n::Integer=1)
   return repeat(x, m, n), function (ȳ)
      ȳ′ = reshape(ȳ, size(x,1), m, size(x,2), n)
      return reshape(sum(ȳ′; dims=(2,4)), size(x)), nothing, nothing
   end
end

@_adjoint_keepthunks getindex(i::Int, j::Int) = i[j], _ -> nothing

struct StaticGetter{i} end
(::StaticGetter{i})(v) where {i} = v[i]
(::StaticGetter{i})(::Nothing) where {i} = nothing
function _unzip(tuples, ::Val{N}) where {N}
  getters = ntuple(n -> StaticGetter{n}(), N)
  map(g -> map(g, tuples), getters)
end
function unzip(tuples)
  N = length(first(tuples))
  _unzip(tuples, Val(N))
end

# Reverse iteration order in ∇map, for stateful functions.
# This is also used by comprehensions, which do guarantee iteration order.
# Not done for pmap, presumably because all is lost if you are relying on its order.
_tryreverse(m, backs, Δ) = backs, Δ
_tryreverse(m::typeof(map), backs, Δ) = _reverse(backs), _reverse(Δ)

_tryreverse(m, x) = x
_tryreverse(m::typeof(map), x) = _reverse(x)

# Fallback
_reverse(x) = reverse(x)

# Known cases in the standard library on which `reverse` errors (issue #1393)
_reverse(x::LowerTriangular) = UpperTriangular(_reverse(parent(x)))
_reverse(x::UpperTriangular) = LowerTriangular(_reverse(parent(x)))
_reverse(x::UnitLowerTriangular) = UnitUpperTriangular(_reverse(parent(x)))
_reverse(x::UnitUpperTriangular) = UnitLowerTriangular(_reverse(parent(x)))
_reverse(x::Hermitian) = Hermitian(_reverse(x.data), x.uplo == 'U' ? :L : :U)
_reverse(x::Symmetric) = Symmetric(_reverse(x.data), x.uplo == 'U' ? :L : :U)

# With mismatched lengths, map stops early. With mismatched shapes, it makes a vector.
# So we keep axes(x) to restore gradient dx to its full length & correct shape.
_tryaxes(x) = (s = Base.IteratorSize(x); s isa Base.HasShape ? axes(x) : s isa Base.HasLength ? (Base.OneTo(length(x)),) : throw(ArgumentError("iterator size must be finite")))
_tryaxes(x::AbstractArray) = axes(x)
_tryaxes(x::Tuple) = Val(length(x))
_tryaxes(x::NamedTuple{K}) where {K} = NamedTuple{K}
_tryaxes(x::Number) = x
_restore(dx::AbstractArray{Nothing}, ax::Tuple) = similar(dx, ax)
_restore(dx, ax::Tuple) = axes(dx) == ax ? dx : reshape(vcat(dx, falses(prod(map(length, ax)) - length(dx))), ax)
_restore(dx, ::Val{N}) where {N} = ntuple(i -> get(dx,i,nothing), N)
_restore(dx, ::Type{NamedTuple{K}}) where {K} = NamedTuple{K}(_restore(dx, Val(length(K))))
_restore(dx, ::Number) = only(dx)
# `map` over a tuple or named tuple with a vector Δ (as from a comprehension over it) gives a
# vector cotangent; restore it to the argument's type, as the other branches of `∇map` do,
# so that cotangents from both can be accumulated.
_restore_vector(dx, ax) = dx
_restore_vector(dx::AbstractVector, ax::Union{Val, Type{<:NamedTuple}}) = _restore(dx, ax)

# Sometimes a pullback doesn't return a Tuple, but rather returns only a
# single nothing to say "all arguments have zero cotangent". This function is needed to
# account for that inside the pullback for map.
last_or_nothing(::Nothing) = nothing
last_or_nothing(x) = last(x)

for (mapfunc,∇mapfunc) in [(:map,:∇map),(:pmap,:∇pmap)]
  @eval function $∇mapfunc(cx, f::F, args::Vararg{Any, N}) where {F, N}
    ys_and_backs = $mapfunc((args...) -> _pullback(cx, f, args...), args...)
    ys = map(first, ys_and_backs)
    arg_ax = map(_tryaxes, args)
    function map_back(Δ)
      if Base.issingletontype(F) && length(args) == 1
        Δarg = $mapfunc(((_,pb), δ) -> last_or_nothing(pb(δ)), ys_and_backs, Δ) # No unzip needed
        (nothing, _restore_vector(Δarg, arg_ax[1]))
      elseif Base.issingletontype(F)
        # Ensures `f` is pure: nothing captured & no state.
        unzipped = _unzip($mapfunc(((_,pb), δ) -> tailmemaybe(pb(δ)), ys_and_backs, Δ), Val(N))
        Δargs = map(_restore, unzipped, arg_ax)
        (nothing, Δargs...)
      else
        # Apply pullbacks in reverse order. Needed for correctness if `f` is stateful.
        Δf_and_args_zipped = $mapfunc(((_,pb), δ) -> pb(δ), _tryreverse($mapfunc, ys_and_backs, Δ)...)
        Δf_and_args = _unzip(_tryreverse($mapfunc, Δf_and_args_zipped), Val(N + 1))
        Δf = unbuffer(reduce(accum!!, Δf_and_args[1]; init=nothing))
        Δargs = map(_restore, Δf_and_args[2:end], arg_ax)
        (Δf, Δargs...)
      end
    end
    map_back(::Nothing) = nothing
    return ys, map_back
  end

  @eval @adjoint function $mapfunc(f, args::Union{AbstractArray,Tuple}...)
    $∇mapfunc(__context__, f, args...)
  end
end

# The cotangents in a tuple stay deferred, as those of the third and later arguments of a
# broadcast, which Base passes through `map(broadcastable, args)` (#1720).
@_adjoint_keepthunks function map(f, args::Tuple...)
  ys, back = ∇map(__context__, f, args...)
  return ys, back ∘ _unthunk_whole
end
_unthunk_whole(Δ) = Δ
_unthunk_whole(Δ::AbstractThunk) = unthunk_tangent(Δ)

@adjoint function pmap(f, wp::AbstractWorkerPool, args...; kwargs...)
  ys_backs = pmap((x...) -> _pullback(__context__, f, x...), wp, args...; kwargs...)
  ys, backs = unzip(ys_backs)
  ys, function (Δ)
    res = pmap((df,d) -> df(d), wp, backs, Δ; kwargs...)
    Δf_and_args = unzip(res)
    Δf = reduce(accum, Δf_and_args[1])
    (Δf, nothing, Δf_and_args[2:end]..., nothing, nothing)
  end
end

# The cotangent of a collected iterator is an array, from which that of a generator inside it can't
# be computed. So the functions of its generators are composed into one, mapped over an iterator
# without generators. This keeps their calls interleaved.
function _collect_generators(iter)
  f, xs = _split_generators(iter)
  # `map` over a tuple gives a tuple
  return collect(Base.Generator(f, xs isa Union{Tuple,NamedTuple} ? collect(xs) : xs))
end
_collect_generators(iter, ::Val{false}) = iter
_collect_generators(iter, ::Val{true}) = _collect_generators(iter)
_collect_if_generator(iter) = _collect_generators(iter, Val(_has_generator(iter)))
_collect_if_generator(iter::Base.ValueIterator) = [v for v in iter]

# `f, xs` such that `iter` gives `f(x) for x in xs`
_split_generators(iter) = identity, iter
function _split_generators(g::Base.Generator)
  f, xs = _split_generators(g.iter)
  return f === identity ? g.f : g.f ∘ f, xs
end
function _split_generators(e::Iterators.Enumerate)
  f, xs = _split_generators(e.itr)
  start = @static hasfield(Iterators.Enumerate, :from) ? (; from = e.from) : (;)
  return ((i, x),) -> (i, f(x)), enumerate(xs; start...)
end
function _split_generators(t::Iterators.Take)
  f, xs = _split_generators(t.xs)
  return f, Iterators.take(xs, t.n)
end
function _split_generators(z::Iterators.Zip)
  fs_xs = map(_split_generators, z.is)
  fs = map(first, fs_xs)
  return x -> map(|>, x, fs), zip(map(last, fs_xs)...)
end
# Only the first generator is run again for each entry of the others.
function _split_generators(p::Iterators.ProductIterator)
  f, xs = _split_generators(first(p.iterators))
  rest = map(_collect_if_generator, Base.tail(p.iterators))
  return x -> (f(first(x)), Base.tail(x)...), Iterators.product(xs, rest...)
end

function _collect_generators_pullback(cx, iter)
  y, back = _pullback(cx, _collect_generators, iter)
  return y, Δ -> (dxs = back(Δ); dxs === nothing ? nothing : Base.tail(dxs))
end

function _pullback(cx::AContext, ::typeof(collect), g::Base.Generator)
  _has_generator(g.iter) && return _pullback(cx, _collect_generators, g)
  giter, restore = _mappable(cx, g.iter)
  y, map_pullback = ∇map(cx, g.f, giter)

  collect_pullback(::Nothing) = nothing

  function collect_pullback(ȳ)
    f̄, x̄ = map_pullback(ȳ)
    _generator_cotangent(f̄, restore(x̄))
  end
  y, collect_pullback ∘ unthunk_tangent
end

# Functions, for the type of a dictionary's cotangent, a `Union`, to be split in inference.
_generator_cotangent(f̄, x̄) = (nothing, (f = f̄, iter = x̄))
_values_cotangent(::Nothing) = nothing
_values_cotangent(d̄) = (; dict = d̄)

# Collects what `map` is not defined for, or does not map to an array of (value, pullback) pairs.
# The second output gives the cotangent of `x` from that of the array.
_mappable(cx, x) = x, identity
_mappable(cx, x::Union{LinearAlgebra.AdjOrTransAbsVec,SparseArrays.AbstractSparseArray}) =
  collect(x), dx -> dx isa AbstractArray{Nothing} ? nothing : _project(x, _iter_cotangent(x, dx))
_mappable(cx, x::Number) = collect(x), only
_mappable(cx, x::Base.KeySet) = collect(x), Returns(nothing)  # we don't compute gradients with respect to keys
function _mappable(cx, x::Base.ValueIterator)
  ps = collect(x.dict)
  return map(last, ps), dx -> _values_cotangent(_accum_pairs(cx, x.dict, ps, dx))
end
_mappable(cx, x::Union{AbstractSet,AbstractString}) = collect(x), dx -> dx isa AbstractArray{Nothing} ? nothing : dx
function _mappable(cx, x::AbstractDict)
  ps = collect(x)
  return ps, dx -> _accum_pairs(cx, x, ps, map(last_or_nothing, dx))
end
function _mappable(cx, x::Base.Pairs)
  data = getfield(x, :data)
  function restore(dx)
    dx isa AbstractArray{Nothing} && return nothing
    dvals = map(dp -> dp === nothing ? nothing : dp.second, dx)
    return (data = _restore(_iter_cotangent(data, dvals), _tryaxes(data)), itr = nothing)
  end
  return collect(x), restore
end

# Iterators

# Julia 1.15 adds a keyword `from` to `enumerate`, and a field to `Enumerate`, so the
# cotangent of the iterator can also be `(itr = ..., from = ...)` (#1809).
@adjoint function enumerate(xs; kw...)
  back(::AbstractArray{Nothing}) = nothing
  back(dy::NamedTuple) = tuple(dy.itr)
  back(diys::AbstractArray{Union{Nothing, T}}) where T =
    (_iter_cotangent(xs, map(x -> x === nothing ? x : last(x), diys)),)
  back(diys) = (map(last, diys),)
  enumerate(xs; kw...), back
end

function _pullback(cx::AContext, ::Type{<:Iterators.Filter}, f, x)
  _has_generator(x) && return _pullback(cx, (f, x) -> filter(f, _collect_generators(x)), f, x)
  xs, restore = _mappable(cx, x)
  res, back = _pullback(cx, filter, f, collect(xs))
  function filter_pullback(Δ)
    dxs = back(unthunk_tangent(Δ))
    return dxs === nothing ? nothing : (dxs[1], dxs[2], restore(_unthunk(dxs[3])))
  end
  return res, filter_pullback
end

_ndims(::Base.HasShape{d}) where {d} = d
_ndims(x) = Base.IteratorSize(x) isa Base.HasShape ? _ndims(Base.IteratorSize(x)) : 1

function productfunc(xs, dy)
  @assert length(first(dy)) == length(xs)
  ndim = map(Zygote._ndims, xs)
  cdim = cumsum((1, ndim[begin:end-1]...))
  getters = ntuple(n -> StaticGetter{n}(), length(xs))
  map(first(dy), xs, cdim, getters) do dyn, x, cd, getter
    dyn === nothing && return nothing
    nd = _ndims(x)
    dims = nd == 0 ? (:) : ntuple(i -> i<cd ? i : i+nd, Val(ndims(dy)-nd))
    init = map(zero, dyn) # allows for tuples, which accum can add:
    red = mapreduce(getter, accum, dy; dims, init)
    return _project(x, nd == 0 ? red : reshape(red, axes(x)))
  end
end

@adjoint function Iterators.product(xs...)
  product_pullback(::AbstractArray{Nothing}) = nothing
  product_pullback(dy::NamedTuple{(:iterators,)}) = dy.iterators
  product_pullback(dy::AbstractArray) = productfunc(xs, dy)
  Iterators.product(xs...), product_pullback
end

@adjoint function Base.collect(p::Base.Iterators.ProductIterator)
  _has_generator(p) && return _collect_generators_pullback(__context__, p)
  collect_product_pullback(dy) = ((iterators=productfunc(p.iterators, dy),),)
  return collect(p), collect_product_pullback
end

# Like splatting (#1765), an element that isn't used, e.g. one skipped by a conditional generator,
# has cotangent `nothing`. For an array of numbers it becomes a zero, so the gradient is numeric.
# Arrays of other things, and arrays where no element is used at all, are left as they are.
function _iter_cotangent(x::AbstractArray, dx::AbstractArray)
  d = _splat_cotangent(dx, _splat_type(x))
  return d === nothing ? dx : d
end
_iter_cotangent(x, dx) = dx

function zipfunc(xs, dy)
  getters = ntuple(n -> StaticGetter{n}(), length(xs))
  map(xs, getters) do x, getter
    dx = _iter_cotangent(x, map(getter, dy))
    _project(x, _restore(dx, _tryaxes(x)))
  end
end

@adjoint function Iterators.zip(xs...)
  zip_pullback(::AbstractArray{Nothing}) = nothing
  zip_pullback(dy::NamedTuple{(:is,)}) = dy.is
  zip_pullback(dy::AbstractArray) = zipfunc(xs, dy)
  Iterators.zip(xs...), zip_pullback
end

@adjoint function Base.collect(z::Base.Iterators.Zip)
  _has_generator(z) && return _collect_generators_pullback(__context__, z)
  collect_zip_pullback(dy::AbstractArray) = ((is=zipfunc(z.is, dy),),)
  collect(z), collect_zip_pullback
end

takefunc(itr, dy) = _restore(dy, _tryaxes(itr))

@adjoint function Iterators.take(itr, n)
  take_pullback(::AbstractArray{Nothing}) = nothing
  take_pullback(dy::NamedTuple{(:xs,:n)}) = (dy.xs, dy.n)
  take_pullback(dy::NamedTuple{(:n,:xs)}) = (dy.xs, dy.n)
  take_pullback(dy::AbstractArray) = (takefunc(itr, dy), nothing)
  Iterators.take(itr, n), take_pullback
end

@adjoint function Base.collect(t::Iterators.Take)
    _has_generator(t) && return _collect_generators_pullback(__context__, t)
    collect_take_pullback(dy) = ((xs=takefunc(t.xs, dy), n=nothing),)
    collect(t), collect_take_pullback
end

# Reductions

# The generic sum rule adds closure tangents with `+`, materialising a whole array
# for each `x[i]` or `view(x, :, i)` captured by the closure (#365).
function _use_sum_pullback(rule, f, args)
  rule === nothing && return false
  f === typeof(sum) || args[1] <: NamedTuple{(:dims,)} || return false
  return rule.method.module === ChainRules &&
    rule.method.sig == Tuple{typeof(rrule), RuleConfig{>:HasReverseMode}, typeof(sum), Any, AbstractArray} &&
    !Base.issingletontype(args[end-1])
end

_sum_pullback(cx, _, args...) = ∇sum(cx, args...)

function ∇sum(cx, kws, ::typeof(sum), f, xs)
  y, back = ∇sum(cx, f, xs, kws.dims)
  return y, kw_pullback(back)
end

function ∇sum(cx, f::F, xs, dims=:) where F
  # A comprehension also works for row vectors, where map would adjoint each pair.
  ys_and_backs = [_pullback(cx, f, x) for x in xs]
  function sum_back(Δ)
    dy = _unthunk(Δ)
    ds = dims isa Colon ? map(yb -> last(yb)(dy), ys_and_backs) :
      broadcast((yb, d) -> last(yb)(d), ys_and_backs, dy)
    df = unbuffer(mapfoldl(StaticGetter{1}(), accum!!, ds; init=nothing))
    dxs = map(_unthunk ∘ StaticGetter{2}(), ds)
    return (nothing, df, _project(xs, dxs))
  end
  sum_back(::Nothing) = nothing
  return sum(first, ys_and_backs; dims), sum_back
end

function _pullback(cx::AContext, ::typeof(prod), f, xs::AbstractArray)
  return _pullback(cx, (f, xs) -> prod(f.(xs)), f, xs)
end

# `mapreduce`/`reduce` with `+` or `*` over an array, and `sum`/`prod`/`reduce` over a
# generator of an array, are routed to `sum`/`prod`: the generic Base reduction would
# otherwise be differentiated element by element, with a quadratic cost (#1691).
# Other operators keep using the generic path.
const ArrayOrGenerator = Union{AbstractArray, Base.Generator{<:AbstractArray}}

# Keep the two generators lazy and accumulate their captures in the map pullback (#1487).
function _pullback(cx::AContext, ::typeof(mapreduce), f, ::typeof(+),
                   g::Base.Generator{<:AbstractVector}, h::Base.Generator{<:AbstractVector})
  (isempty(g.iter) || isempty(h.iter)) && return mapreduce(f, +, g, h), _ -> nothing
  return _pullback(cx, _mapreduce_generators, f, +, g, h)
end

function _mapreduce_generators(f, op, g, h)
  gf, hf = g.f, h.f
  ys = map((i, j) -> f(gf(i), hf(j)), g.iter, h.iter)
  # The foldl rule needs two inputs. Base widens a lone Bool to Int.
  return length(ys) == 1 ? Base.reduce_first(op, only(ys)) : foldl(op, ys)
end

for (op, red) in ((:+, :sum), (:*, :prod))
  @eval begin
    function _pullback(cx::AContext, ::typeof(mapreduce), f, ::typeof($op), xs::AbstractArray)
      isempty(xs) && return mapreduce(f, $op, xs), _ -> (nothing, nothing, nothing, zero.(xs))
      y, back = _pullback(cx, $red, f, xs)
      mapreduce_pullback(Δ) = (b = back(Δ); b === nothing ? nothing : (nothing, b[2], nothing, b[3]))
      return y, mapreduce_pullback
    end

    function _pullback(cx::AContext, ::typeof(mapreduce), f, ::typeof($op), g::Base.Generator{<:AbstractArray})
      isempty(g.iter) && return mapreduce(f, $op, g), _ -> (nothing, nothing, nothing, (f = nothing, iter = zero.(g.iter)))
      gf = g.f
      fg = x -> f(gf(x))
      y, back = _pullback(cx, mapreduce, fg, $op, g.iter)
      function mapreduce_generator_pullback(Δ)
        b = back(Δ)
        b === nothing && return nothing
        Δfg = b[2]  # tangent of the closure `fg`, with fields `f` and `gf`
        (nothing, Δfg === nothing ? nothing : Δfg.f, nothing,
         (f = Δfg === nothing ? nothing : Δfg.gf, iter = b[4]))
      end
      return y, mapreduce_generator_pullback
    end

    function _pullback(cx::AContext, ::typeof(reduce), ::typeof($op), xs::ArrayOrGenerator)
      y, back = _pullback(cx, $red, xs)
      reduce_pullback(Δ) = (b = back(Δ); b === nothing ? nothing : (nothing, nothing, b[2]))
      return y, reduce_pullback
    end

    function _pullback(cx::AContext, ::typeof($red), g::Base.Generator{<:AbstractArray})
      isempty(g.iter) && return $red(g), _ -> nothing
      y, back = _pullback(cx, $red, g.f, g.iter)
      generator_pullback(Δ) = (b = back(Δ); b === nothing ? nothing : (nothing, (f = b[2], iter = b[3])))
      return y, generator_pullback
    end
  end
end

# Keyword arguments: `init` is applied once on top of the `dims` reduction.
_reduce_dims(f, ::typeof(+), xs, dims) = sum(f, xs; dims)
_reduce_dims(::typeof(identity), ::typeof(+), xs, dims) = sum(xs; dims)
_reduce_dims(f, ::typeof(*), xs, dims) = prod(f.(xs); dims)
_reduce_dims(::typeof(identity), ::typeof(*), xs, dims) = prod(xs; dims)

function _mapreduce_init(f, op, xs; dims=:, init=nothing)
  y = _reduce_dims(f, op, xs, dims)
  init === nothing && return y
  dims isa Colon ? op(init, y) : map(yi -> op(init, yi), y)
end

_mapreduce_kw(kws, f, op, xs) = _mapreduce_init(f, op, xs; kws...)

# For an empty array the result is `init` (or Base's error), and `f` is never called.
_empty_kw_tangent(kws, Δ) =
  haskey(kws, :init) && Δ !== nothing ? merge(map(_ -> nothing, kws), (init = sum(Δ),)) : nothing

function _pullback(cx::AContext, ::Core.kwftype(typeof(mapreduce)), kws::NamedTuple,
                   ::typeof(mapreduce), f, op::Union{typeof(+), typeof(*)}, xs::AbstractArray)
  isempty(xs) && return mapreduce(f, op, xs; kws...),
                        Δ -> (nothing, _empty_kw_tangent(kws, Δ), nothing, nothing, nothing, zero.(xs))
  y, back = _pullback(cx, _mapreduce_kw, kws, f, op, xs)
  mapreduce_kw_pullback(Δ) = (b = back(Δ); b === nothing ? nothing : (nothing, b[2], nothing, b[3], nothing, b[5]))
  return y, mapreduce_kw_pullback
end

# `prod(f, xs; dims)` is `mapreduce(f, Base.mul_prod, xs; dims)`, which fills its output
# in place (#1801). Base passes `dims` on only when it is not `:`, so hooking `mapreduce`
# here, for keyword sets that contain `dims`, leaves `prod(f, xs; init)` and
# `prod(f, xs; dims=:)` on the path they already use.
function _pullback(cx::AContext, ::Core.kwftype(typeof(mapreduce)),
                   kws::Union{NamedTuple{(:dims,)}, NamedTuple{(:dims, :init)}, NamedTuple{(:init, :dims)}},
                   ::typeof(mapreduce), f, ::typeof(Base.mul_prod), xs::AbstractArray)
  isempty(xs) && return mapreduce(f, Base.mul_prod, xs; kws...),
                        Δ -> (nothing, _empty_kw_tangent(kws, Δ), nothing, nothing, nothing, zero.(xs))
  y, back = _pullback(cx, _mapreduce_kw, kws, f, *, xs)
  mul_prod_kw_pullback(Δ) = (b = back(Δ); b === nothing ? nothing : (nothing, b[2], nothing, b[3], nothing, b[5]))
  return y, mul_prod_kw_pullback
end

# The ChainRules rules for `foldl` and `accumulate` work out the cotangent of `init`, but
# cannot return it, as an `rrule` has no slot for keywords (ChainRules.jl#567, #1684).
# These run the same algorithm, keeping each step's pullback to call them in reverse order.

_vec_or_tuple(xs::AbstractArray) = vec(xs)
_vec_or_tuple(xs::Union{Tuple,Iterators.Drop}) = xs

_reshape_as(ys, xs::AbstractArray) = reshape(ys, axes(xs))
_reshape_as(ys, ::Tuple) = ys

_lazy_reverse(xs) = Iterators.reverse(xs)
_lazy_reverse(xs::Tuple) = reverse(xs)

_zip2(xs, ys) = zip(xs, ys)
_zip2(xs::Tuple, ys::Tuple) = map(tuple, xs, ys)

_nothing3(::Nothing) = (nothing, nothing, nothing)
_nothing3(Δs::Tuple) = Δs

function _scan_pullbacks(cx, op::F, init, xs) where {F}
  accumulate(_vec_or_tuple(xs); init = (init, nothing)) do (acc, _), x
    _pullback(cx, op, acc, x)
  end
end

# `Δacc` is the cotangent of the last result, `Δys` those of all of them (or `nothing`). Returns
# the cotangents of `op`, the initial value, and the entries of `xs`.
function _scan_back(steps, Δacc, Δys)
  isempty(steps) && return nothing, Δacc, nothing
  rsteps = _lazy_reverse(steps)
  rΔys = Δys === nothing ? map(_ -> nothing, rsteps) : _lazy_reverse(_vec_or_tuple(Δys))
  rΔs = accumulate(_zip2(rsteps, rΔys); init = (nothing, Δacc, nothing)) do (_, δacc, _), ((_, back), δy)
    _nothing3(back(accum(δacc, δy)))
  end
  Δop = unbuffer(mapfoldl(first, accum!!, rΔs; init = nothing))
  return Δop, last(rΔs)[2], map(last, _lazy_reverse(rΔs))
end

_scan_project(xs, ::Nothing) = nothing
_scan_project(xs, Δxs) = _project(xs, _reshape_as(Δxs, xs))

# Without `init` the first entry is the initial value. Its type may differ from that of the results,
# which `accumulate` of a vector doesn't allow for on Julia 1.10, unlike that of an iterator.
_drop_first(xs::AbstractArray) = Iterators.drop(vec(xs), 1)
_drop_first(xs::Tuple) = Base.tail(xs)
_rest(xs::AbstractArray) = @view vec(xs)[begin+1:end]
_rest(xs::Tuple) = Base.tail(xs)
_prepend(x, ys::Tuple) = (x, ys...)
_prepend(x, ys::AbstractVector) = vcat([x], ys)
_prepend(x, ::Nothing, ::AbstractArray) = [x]
_prepend(x, ::Nothing, ::Tuple) = (x,)
_prepend(x, ys, _) = _prepend(x, ys)

# The generic rules add the cotangents of a closure out of place, see `_use_sum_pullback`.
_use_scan_pullback(rule, f, args) = f <: Union{typeof(foldl),typeof(accumulate)} && rule !== nothing &&
  rule.method.module === ChainRules && !Base.issingletontype(args[1]) && !(args[2] <: AnyGPUArray) &&
  rule.method.sig <: Tuple{typeof(rrule),RuleConfig,f,Any,Union{AbstractArray,Tuple}}

_scan_pullback(cx, f, args...) = ∇scan(cx, f, args...)

function ∇scan(cx, ::typeof(foldl), op, xs)
  x1 = first(xs)
  steps = _scan_pullbacks(cx, op, x1, _drop_first(xs))
  function foldl_pullback(Δ)
    Δop, Δx1, Δxs = _scan_back(steps, unthunk_tangent(Δ), nothing)
    return (nothing, Δop, _scan_project(xs, _iter_cotangent(xs, _prepend(Δx1, Δxs, xs))))
  end
  foldl_pullback(::Nothing) = nothing
  return isempty(steps) ? x1 : first(last(steps)), foldl_pullback
end

function ∇scan(cx, ::typeof(accumulate), op, xs)
  steps = _scan_pullbacks(cx, op, first(xs), _drop_first(xs))
  function accumulate_pullback(Δ)
    Δys = unthunk_tangent(Δ)
    Δop, Δx1, Δxs = _scan_back(steps, nothing, _rest(Δys))
    return (nothing, Δop, _scan_project(xs, _iter_cotangent(xs, _prepend(accum(Δx1, first(Δys)), Δxs, xs))))
  end
  accumulate_pullback(::Nothing) = nothing
  return _reshape_as(_prepend(first(xs), map(first, steps)), xs), accumulate_pullback
end

function _pullback(cx::AContext, ::Core.kwftype(typeof(foldl)), kws::NamedTuple{(:init,)},
                   ::typeof(foldl), op::F, xs::Union{AbstractArray, Tuple}) where {F}
  steps = _scan_pullbacks(cx, op, kws.init, xs)
  function foldl_kw_pullback(Δ)
    Δop, Δinit, Δxs = _scan_back(steps, unthunk_tangent(Δ), nothing)
    return (nothing, (init = Δinit,), nothing, Δop, _scan_project(xs, Δxs))
  end
  foldl_kw_pullback(::Nothing) = nothing
  return isempty(steps) ? kws.init : first(last(steps)), foldl_kw_pullback
end

function _pullback(cx::AContext, ::Core.kwftype(typeof(accumulate)),
                   kws::Union{NamedTuple{(:init,)}, NamedTuple{(:dims,)}, NamedTuple{(:dims, :init)}, NamedTuple{(:init, :dims)}},
                   ::typeof(accumulate), op::F, xs::Union{AbstractArray, Tuple}) where {F}
  kw = haskey(kws, :init) ? (init = kws.init,) : NamedTuple()
  y, back = _accumulate_pullback(cx, op, xs, get(kws, :dims, nothing), kw)
  function accumulate_kw_pullback(Δ)
    Δop, Δxs, Δkw = back(unthunk_tangent(Δ))
    return (nothing, Δkw === nothing ? nothing : merge(map(_ -> nothing, kws), Δkw), nothing, Δop, Δxs)
  end
  accumulate_kw_pullback(::Nothing) = nothing
  return y, accumulate_kw_pullback
end

# Each method returns `y` and a pullback giving the cotangents of `op`, `xs` and `kw`.
_accumulate_pullback(cx, op, xs::Tuple, ::Nothing, kw::NamedTuple{(:init,)}) = _accumulate_scan(cx, op, xs, kw.init)

function _accumulate_pullback(cx, op::F, xs::AbstractArray, dims, kw) where {F}
  if dims === nothing || (dims == 1 && xs isa AbstractVector)
    isempty(kw) || return _accumulate_scan(cx, op, xs, kw.init)
    y, back = _pullback(cx, accumulate, op, xs)
    return y, Δ -> (b = back(Δ); b === nothing ? (nothing, nothing, nothing) : (b[2], b[3], nothing))
  elseif dims > ndims(xs) || isempty(xs)  # beyond `ndims`, Base copies `xs` and ignores `init`
    return accumulate(op, xs; dims, kw...), Δ -> (nothing, Δ, nothing)
  end
  perm = ntuple(i -> i == 1 ? dims : i <= dims ? i - 1 : i, ndims(xs))
  y, back = _pullback(cx, _accumulate_dims, op, xs, perm, kw)
  return y, Δ -> (b = back(Δ); b === nothing ? (nothing, nothing, nothing) : (b[2], b[3], b[5]))
end

function _accumulate_scan(cx, op::F, xs, init) where {F}
  steps = _scan_pullbacks(cx, op, init, xs)
  function accumulate_scan_back(Δ)
    Δop, Δinit, Δxs = _scan_back(steps, nothing, Δ)
    return Δop, _scan_project(xs, Δxs), (init = Δinit,)
  end
  return _reshape_as(map(first, steps), xs), accumulate_scan_back
end

# The ChainRules rule has no `dims`. This scans the columns, with `dims` moved first.
function _accumulate_dims(op, xs, perm, kw)
  xp = permutedims(xs, perm)
  ys = stack(map(col -> accumulate(op, col; kw...), eachcol(reshape(xp, size(xp, 1), :))))
  return permutedims(reshape(ys, size(xp)), invperm(perm))
end

@adjoint real(x::AbstractArray) = real(x), r̄ -> (real(r̄),)
@adjoint conj(x::AbstractArray) = conj(x), r̄ -> (conj(r̄),)
@adjoint imag(x::AbstractArray) = imag(x), ī -> (complex.(0, real.(ī)),)


# LinearAlgebra
# =============

@adjoint parent(x::LinearAlgebra.Adjoint) = parent(x), ȳ -> (LinearAlgebra.Adjoint(ȳ),)
@adjoint parent(x::LinearAlgebra.Transpose) = parent(x), ȳ -> (LinearAlgebra.Transpose(ȳ),)
@adjoint parent(x::LinearAlgebra.UpperTriangular) = parent(x), ȳ -> (LinearAlgebra.UpperTriangular(ȳ),)
@adjoint parent(x::LinearAlgebra.LowerTriangular) = parent(x), ȳ -> (LinearAlgebra.LowerTriangular(ȳ),)

function _kron(mat1::AbstractMatrix,mat2::AbstractMatrix)
    m1, n1 = size(mat1)
    mat1_rsh = reshape(mat1,(1,m1,1,n1))

    m2, n2 = size(mat2)
    mat2_rsh = reshape(mat2,(m2,1,n2,1))

    return reshape(mat1_rsh.*mat2_rsh, (m1*m2,n1*n2))
end
_kron(a::AbstractVector, b::AbstractVector) = vec(_kron(reshape(a, :, 1), reshape(b, :, 1)))
_kron(a::AbstractVector, b::AbstractMatrix) = _kron(reshape(a, :, 1), b)
_kron(a::AbstractMatrix, b::AbstractVector) = _kron(a, reshape(b, :, 1))

function _pullback(cx::AContext, ::typeof(kron), a::AbstractVecOrMat, b::AbstractVecOrMat)
  res, back = _pullback(cx, _kron, a, b)
  return res, back ∘ unthunk_tangent
end

@adjoint function inv(A::AbstractMatrix)
  Ainv = inv(A)
  return Ainv, function (Δ)
    ∇A = - Ainv' * Δ * Ainv'
    return (∇A, )
  end
end

# Defaults for atol and rtol copied directly from LinearAlgebra. See the following for
# derivation:
# Golub, Gene H., and Victor Pereyra. "The differentiation of pseudo-inverses and nonlinear
# least squares problems whose variables separate." SIAM Journal on numerical analysis 10.2
# (1973): 413-432.
@adjoint function pinv(
  A::AbstractMatrix{T};
  atol::Real = 0.0,
  rtol::Real = (eps(real(float(one(T))))*min(size(A)...))*iszero(atol),
) where {T}
  Y = pinv(A)
  return Y, Δ->(_pinv_back(A, Y, Δ),)
end

# Associated so that the intermediates are at most `min(size(A)...)` square,
# rather than `max(size(A)...)` square.
function _pinv_back(A, Y, Δ)
  if size(A, 1) >= size(A, 2)
    -(Y' * (Δ * Y')) + (Δ' - A * (Y * Δ')) * (Y * Y') + Y' * ((Y * Δ') * (I - Y * A))
  else
    Z = (Y' * Y) * Δ'
    -((Y' * Δ) * Y') + (((I - A * Y) * Δ') * Y) * Y' + (Z - (Z * Y) * A)
  end
end

# When `A` is guaranteed to be square, definitely use the simple expression for the adjoint.
@adjoint function \(
  A::Union{
    AbstractTriangular,
    LinearAlgebra.Adjoint{<:Any, <:AbstractTriangular},
    Transpose{<:Any, <:AbstractTriangular},
  },
  B::AbstractVecOrMat,
)
  Y = A \ B
  return Y, function(Ȳ)
    B̄ = A' \ Ȳ
    return (-B̄ * Y', B̄)
  end
end

# Only the diagonal of the dense gradient `-B̄ * Y'` is needed, which avoids an n×n matrix.
@adjoint function \(A::Diagonal, B::AbstractVecOrMat)
  Y = A \ B
  return Y, function(Ȳ)
    B̄ = A' \ Ȳ
    return (Diagonal(-vec(sum(B̄ .* conj.(Y); dims=2))), B̄)
  end
end

@adjoint function /(A::AbstractMatrix, B::AbstractTriangular)
  Y = A / B
  return Y, function(Ȳ)
    Ā = Ȳ / B'
    return (Ā, -Y' * Ā)
  end
end

@adjoint function /(A::AbstractMatrix, B::Diagonal)
  Y = A / B
  return Y, function(Ȳ)
    Ā = Ȳ / B'
    return (Ā, Diagonal(-vec(sum(conj.(Y) .* Ā; dims=1))))
  end
end

@adjoint function \(A::AbstractMatrix, B::AbstractVecOrMat)
  Z = A \ B
  return Z, Z̄ -> _ldiv_back(A, B, Z, Z̄)
end

function _ldiv_back(A, B, Z, Z̄)
  B̄ = A' \ Z̄
  if size(A, 1) == size(A, 2)
    return (-B̄ * Z', B̄)
  else
    a = -B̄ * Z'
    b = (B - A * Z) * B̄' / A'
    c = A' \ Z * (Z̄' - B̄' * A)
    return (a + b + c, B̄)
  end
end

# Dense CPU `A`: reuse the factorization that `A \ B` itself computes (`lu` if square and not
# triangular, pivoted `qr` otherwise), so the pullback does not refactorize `A`.
# Other types may solve differently, so they keep using the generic method.
@adjoint function \(A::Matrix{<:BlasFloat}, B::AbstractVecOrMat)
  F, Z = _ldiv_factorize(A, B)
  return Z, Z̄ -> _ldiv_back(F, A, B, Z, Z̄)
end

# Wrapped so that the pullback has a single type, whichever factorization is used.
struct _LdivFactor
  F::Union{Nothing,LU,QRPivoted}
end

function _ldiv_factorize(A, B)
  F = if size(A, 1) != size(A, 2)
    qr(A, ColumnNorm())
  elseif istril(A) || istriu(A)  # solved as triangular
    nothing
  else
    lu(A)
  end
  return _LdivFactor(F), F === nothing ? A \ B : F \ B
end

_ldiv_back(F::_LdivFactor, A, B, Z, Z̄) = _ldiv_back(F.F, A, B, Z, Z̄)

_ldiv_back(::Nothing, A, B, Z, Z̄) = _ldiv_back(A, B, Z, Z̄)

function _ldiv_back(F::LU, A, B, Z, Z̄)
  B̄ = F' \ Z̄
  return (-B̄ * Z', B̄)
end

# Same as the generic rectangular case, but reassociated so that no m×m matrix is formed:
# `(B - A * Z) * B̄' / A'` equals `(B - A * Z) * (A \ B̄)'`.
function _ldiv_back(F::QRPivoted, A, B, Z, Z̄)
  Fᴴ = qr(A', ColumnNorm())
  W = Fᴴ \ hcat(Z̄, Z)  # a single solve, since each one is costly when `A` is tall
  k = size(Z̄, 2)
  B̄ = reshape(W[:, 1:k], size(B))
  X = reshape(W[:, k+1:end], size(B))  # A' \ Z
  a = -B̄ * Z'
  b = (B - A * Z) * (F \ B̄)'
  c = X * (Z̄' - B̄' * A)
  return (a + b + c, B̄)
end

# Nested AD cannot differentiate the LAPACK calls on the cached factorization,
# so it goes through the generic formulas instead.
@adjoint function _ldiv_factorize(A, B)
  F, Z = _ldiv_factorize(A, B)
  return (F, Z), Δ -> _ldiv_back(A, B, Z, Δ[2])
end

@adjoint function _ldiv_back(F, A, B, Z, Z̄)
  y, back = _pullback(__context__, _ldiv_back, A, B, Z, Z̄)
  return y, Δ -> (nothing, Base.tail(back(Δ))...)
end

# LinAlg Matrix Types
# ===================

for (T, back) in (:LowerTriangular => LowerTriangular, :UpperTriangular => UpperTriangular,
                  :UnitLowerTriangular => :(Δ -> UnitLowerTriangular(Δ) - I),
                  :UnitUpperTriangular => :(Δ -> UnitUpperTriangular(Δ) - I))
  @eval @_adjoint_keepthunks LinearAlgebra.$T(A) = $T(A), Δ -> (wrapper_cotangent($back, Δ),)
end

# As the rules of ChainRules, but for the entries read from the wrapper
@_adjoint_keepthunks function LinearAlgebra.Diagonal(x::HostVector)
  y, back = chain_rrule(ZygoteRuleConfig(__context__), Diagonal, x)
  return y, Δ -> (wrapper_cotangent(Δ -> back(Δ)[2], Δ),)
end
for op in (:(Base.adjoint), :(Base.transpose))  # not ZygoteRules' `adjoint`
  @eval @_adjoint_keepthunks function $op(x::Union{HostVector,ArrayOrView{<:Number,2},StructuredMatrix})
    y, back = chain_rrule(ZygoteRuleConfig(__context__), $op, x)
    flip_back(Δ) = (dxs = back(Δ); dxs === nothing ? nothing : Base.tail(dxs))
    flip_back(Δ::EntryCotangent) = (flipped_entry($op, x, Δ),)
    return y, flip_back
  end
end

function _symmetric_back(Δ, uplo)
  L, U, D = LowerTriangular(Δ), UpperTriangular(Δ), Diagonal(Δ)
  return uplo == 'U' ? U .+ transpose(L) .- D : L .+ transpose(U) .- D
end
_symmetric_back(Δ::Diagonal, uplo) = Δ
_symmetric_back(Δ::UpperTriangular, uplo) = collect(uplo == 'U' ? Δ : transpose(Δ))
_symmetric_back(Δ::LowerTriangular, uplo) = collect(uplo == 'U' ? transpose(Δ) : Δ)
# Otherwise nested AD projects the cotangents of the triangles of a `Symmetric` to `Symmetric`s.
@adjoint _symmetric_back(Δ, uplo) = _symmetric_back(Δ, uplo), ΔΔ -> (Symmetric(ΔΔ, Symbol(uplo)), nothing)
@adjoint _symmetric_back(Δ::Diagonal, uplo) = Δ, ΔΔ -> (ΔΔ, nothing)

@_adjoint_keepthunks function Symmetric(A::AbstractMatrix, uplo=:U)
  S = Symmetric(A, uplo)
  return S, Δ -> (wrapper_cotangent(Δ -> _symmetric_back(Δ, S.uplo), Δ), nothing)
end

_extract_imag(x) = (x->complex(0, imag(x))).(x)
function _hermitian_back(Δ, uplo)
  isreal(Δ) && return _symmetric_back(Δ, uplo)
  L, U, rD = LowerTriangular(Δ), UpperTriangular(Δ), real.(Diagonal(Δ))
  return uplo == 'U' ? U .+ L' - rD : L .+ U' - rD
end
_hermitian_back(Δ::Diagonal, uplo) = real.(Δ)
function _hermitian_back(Δ::LinearAlgebra.AbstractTriangular, uplo)
  isreal(Δ) && return _symmetric_back(Δ, uplo)
  ŪL̄ = Δ .- Diagonal(_extract_imag(diag(Δ)))
  if istriu(Δ)
    return collect(uplo == 'U' ? ŪL̄ : ŪL̄')
  else
    return collect(uplo == 'U' ? ŪL̄' : ŪL̄)
  end
end

@adjoint _hermitian_back(Δ, uplo) = _hermitian_back(Δ, uplo), ΔΔ -> (Hermitian(ΔΔ, Symbol(uplo)), nothing)
@adjoint _hermitian_back(Δ::Diagonal, uplo) = _hermitian_back(Δ, uplo), ΔΔ -> (_hermitian_back(ΔΔ, uplo), nothing)

@_adjoint_keepthunks function LinearAlgebra.Hermitian(A::AbstractMatrix, uplo=:U)
  H = Hermitian(A, uplo)
  return H, Δ -> (wrapper_cotangent(Δ -> _hermitian_back(Δ, H.uplo), Δ), nothing)
end

@adjoint convert(::Type{R}, A::LinearAlgebra.HermOrSym{T,S}) where {T,S,R<:Array} = convert(R, A),
  Δ -> (nothing, convert(S, Δ),)
@adjoint Matrix(A::LinearAlgebra.HermOrSym{T,S}) where {T,S} = Matrix(A),
  Δ -> (convert(S, Δ),)

@adjoint function lyap(A::AbstractMatrix, C::AbstractMatrix)
  X = lyap(A, C)
  return X, function (X̄)
    C̄ = lyap(collect(A'), X̄)
    Ā = C̄*X' + C̄'*X
    return (Ā, C̄)
  end
end

# Matrix of pairwise difference quotients
Base.@propagate_inbounds function _pairdiffquot(f, i, j, x, fx, dfx, d²fx = nothing)
  i == j && return dfx[i]
  Δx = x[i] - x[j]
  T = real(eltype(x))
  if d²fx === nothing
    abs(Δx) ≤ sqrt(eps(T)) && return (dfx[i] + dfx[j]) / 2
  else
    abs(Δx) ≤ eps(T)^(1/3) && return dfx[i] - Δx / 2 * d²fx[i]
  end
  Δfx = fx[i] - fx[j]
  return Δfx / Δx
end

Base.@propagate_inbounds function _pairdiffquotmat(f, n, x, fx, dfx, d²fx = nothing)
  Δfij = (i, j)->_pairdiffquot(f, i, j, x, fx, dfx, d²fx)
  return Δfij.(Base.OneTo(n), Base.OneTo(n)')
end

# Hermitian/Symmetric matrix functions that can be written as power series
_realifydiag!(A::AbstractArray{<:Real}) = A
function _realifydiag!(A)
  n = LinearAlgebra.checksquare(A)
  for i in 1:n
      @inbounds A[i,i] = real(A[i,i])
  end
  return A
end
@adjoint _realifydiag!(A) = _realifydiag!(A), Δ -> (_realifydiag!(Δ),)

_hasrealdomain(::typeof(^), x) = all(x -> x ≥ 0, x)

_process_series_eigvals(f, λ) = _hasrealdomain(f, λ) ? λ : complex.(λ)

_process_series_matrix(f, fA, A, fλ) = fA
_process_series_matrix(f, fA, ::LinearAlgebra.HermOrSym{<:Real}, fλ) = Symmetric(fA)
_process_series_matrix(f, fA, ::Hermitian{<:Complex}, ::AbstractVector{<:Real}) =
  Hermitian(_realifydiag!(fA))
_process_series_matrix(::typeof(^), fA, ::Hermitian{<:Real}, fλ) = Hermitian(fA)
_process_series_matrix(::typeof(^), fA, ::Hermitian{<:Real}, ::AbstractVector{<:Complex}) = fA
_process_series_matrix(::typeof(^), fA, ::Hermitian{<:Complex}, ::AbstractVector{<:Complex}) = fA

# Compute function on eigvals, thunks for conjugates of 1st and 2nd derivatives,
# and function to pull back adjoints to args
function _pullback_series_func_scalar(f::typeof(^), λ, p)
  compλ = _process_series_eigvals(f, λ)
  r, powλ = isinteger(p) ? (Integer(p), λ) : (p, compλ)
  fλ = powλ .^ r
  return (fλ,
          ()->conj.(r .* powλ .^ (r - 1)),
          ()->conj.((r * (r - 1)) .* powλ .^ (r - 2)),
          f̄λ -> (dot(fλ .* log.(compλ), f̄λ),))
end

_apply_series_func(f, A, args...) = f(A, args...)

@adjoint function _apply_series_func(f, A, args...)
  hasargs = !isempty(args)
  n = LinearAlgebra.checksquare(A)
  λ, U = eigen(A)
  fλ, dfthunk, d²fthunk, argsback = _pullback_series_func_scalar(f, λ, args...)
  fΛ = Diagonal(fλ)
  fA = U * fΛ * U'
  Ω = _process_series_matrix(f, fA, A, fλ)
  return Ω, function (f̄A)
    f̄Λ = U' * f̄A * U
    ārgs = hasargs ? argsback(diag(f̄Λ)) : ()
    P = _pairdiffquotmat(f, n, λ, conj(fλ), dfthunk(), d²fthunk())
    Ā = U * (P .* f̄Λ) * U'
    return (nothing, Ā, ārgs...)
  end
end

_hermsympow(A::Symmetric, p::Integer) = LinearAlgebra.sympow(A, p)
_hermsympow(A::Hermitian, p::Integer) = A^p

@adjoint function _hermsympow(A::Hermitian, p::Integer)
  if p < 0
    B, back = _pullback(__context__, A -> Base.power_by_squaring(inv(A), -p), A)
  else
    B, back = _pullback(__context__, A -> Base.power_by_squaring(A, p), A)
  end
  Ω = Hermitian(_realifydiag!(B))
  return Ω, function (Ω̄)
    B̄ = _hermitian_back(Ω̄, 'U')
    Ā = last(back(B̄))
    return (Ā, nothing)
  end
end

_pullback(cx::AContext, ::typeof(^), A::LinearAlgebra.HermOrSym{<:Real}, p::Integer) =
  _pullback(cx, _hermsympow, A, p)
_pullback(cx::AContext, ::typeof(^), A::Symmetric{<:Complex}, p::Integer) =
  _pullback(cx, _hermsympow, A, p)
_pullback(cx::AContext, ::typeof(^), A::Hermitian{<:Complex}, p::Integer) =
  _pullback(cx, _hermsympow, A, p)

function _pullback(cx::AContext,
                   f::typeof(^),
                   A::LinearAlgebra.RealHermSymComplexHerm,
                   p::Real)
  return _pullback(cx, (A, p) -> _apply_series_func(f, A, p), A, p)
end

# ChainRules has this also but does not use FillArrays, so we have our own definition
# for improved performance. See https://github.com/JuliaDiff/ChainRules.jl/issues/46
Zygote.@adjoint function LinearAlgebra.tr(x::AbstractMatrix)
  # x is a square matrix checked by tr,
  # so we could just use Eye(size(x, 1))
  # to create a Diagonal
  tr(x), function (Δ::Number)
    (Diagonal(Fill(Δ, (size(x, 1), ))), )
  end
end

# Various sensitivities for `literal_getproperty`, depending on the 2nd argument.
@adjoint function literal_getproperty(C::Cholesky, ::Val{:uplo})
  return literal_getproperty(C, Val(:uplo)), function(Δ)
    return ((uplo=nothing, info=nothing, factors=nothing),)
  end
end
@adjoint function literal_getproperty(C::Cholesky, ::Val{:info})
  return literal_getproperty(C, Val(:info)), function(Δ)
    return ((uplo=nothing, info=nothing, factors=nothing),)
  end
end
@adjoint function literal_getproperty(C::Cholesky, ::Val{:factors})
  return literal_getproperty(C, Val(:factors)), function(Δ)
    return ((uplo=nothing, info=nothing, factors=Δ),)
  end
end
@adjoint function literal_getproperty(C::Cholesky, ::Val{:U})
  return literal_getproperty(C, Val(:U)), function(Δ)
    Δ_factors = C.uplo == 'U' ? UpperTriangular(Δ) : LowerTriangular(copy(Δ'))
    return ((uplo=nothing, info=nothing, factors=Δ_factors),)
  end
end
@adjoint function literal_getproperty(C::Cholesky, ::Val{:L})
  return literal_getproperty(C, Val(:L)), function(Δ)
    Δ_factors = C.uplo == 'L' ? LowerTriangular(Δ) : UpperTriangular(copy(Δ'))
    return ((uplo=nothing, info=nothing, factors=Δ_factors),)
  end
end

@adjoint function Matrix(S::UniformScaling, i::Integer, j::Integer)
  return Matrix(S, i, j), Δ -> ((λ=tr(Δ),), nothing, nothing)
end
@adjoint function Matrix(S::UniformScaling, ij::NTuple{2, Integer})
  return Matrix(S, ij), Δ -> ((λ=tr(Δ),), nothing)
end
@adjoint function Matrix{T}(S::UniformScaling, i::Integer, j::Integer) where {T}
  return Matrix{T}(S, i, j), Δ -> ((λ=tr(Δ),), nothing, nothing)
end
@adjoint function Matrix{T}(S::UniformScaling, ij::NTuple{2, Integer}) where {T}
  return Matrix{T}(S, ij), Δ -> ((λ=tr(Δ),), nothing)
end
@adjoint function +(A::AbstractMatrix, S::UniformScaling)
  return A + S, Δ->(Δ, (λ=tr(Δ),))
end
@adjoint function -(S::UniformScaling, A::AbstractMatrix)
  return S - A, Δ->((λ=tr(Δ),), -Δ)
end

@adjoint +(A::AbstractArray, B::AbstractArray) = A + B, Δ->(Δ, Δ)
@adjoint -(A::AbstractArray, B::AbstractArray) = A - B, Δ->(Δ, -Δ)
@adjoint -(A::AbstractArray) = -A, Δ->(-Δ,)

# Abstract FFT
# ===================

# AbstractFFTs functions do not work with FillArrays, which are needed
# for some functionality of Zygote. To make it work with FillArrays
# as well, overload the relevant functions
AbstractFFTs.fft(x::Fill, dims...) = AbstractFFTs.fft(collect(x), dims...)
AbstractFFTs.bfft(x::Fill, dims...) = AbstractFFTs.bfft(collect(x), dims...)
AbstractFFTs.ifft(x::Fill, dims...) = AbstractFFTs.ifft(collect(x), dims...)
AbstractFFTs.rfft(x::Fill, dims...) = AbstractFFTs.rfft(collect(x), dims...)
AbstractFFTs.irfft(x::Fill, d, dims...) = AbstractFFTs.irfft(collect(x), d, dims...)
AbstractFFTs.brfft(x::Fill, d, dims...) = AbstractFFTs.brfft(collect(x), d, dims...)

# The adjoint Jacobian of applying a plan to its input is the *adjoint* plan applied
# to the cotangent. The old `N * (P \ Δ)` formula assumed `P' == N * inv(P)`, which only
# holds for plans that are unitary up to the scaling `N`; it gave a gradient off by a
# constant factor for e.g. the orthonormal DCT or `rfft` (see #899).
#
# For `*`, AbstractFFTs already ships a correct (and `ProjectTo`-aware, hence type
# stable) `rrule`, so we let ChainRules handle it rather than defining an adjoint here.
# AbstractFFTs has no rule for `\`, so we provide one using the adjoint plan `P'`.
@adjoint function \(P::AbstractFFTs.Plan, xs)
  return P \ xs, Δ -> (nothing, ProjectTo(xs)(P' \ Δ))
end

# FillArray functionality
# =======================

@adjoint broadcasted(op, r::AbstractFill{<:Real}) = _broadcast_fill(__context__, op, r)

function _broadcast_fill(cx, op, r)
  y, _back = _pullback(cx, op, getindex_value(r))
  function back(Δ::AbstractFill)
    dx = _fill_dx(_back(getindex_value(Δ)))
    return (nothing, dx === nothing ? nothing : Fill(dx, size(r)))
  end
  back(Δ::AbstractArray) = (nothing, _fill_dxs(_fill_dx.(_back.(Δ)), getindex_value(r)))
  return Fill(y, size(r)), back
end

# The cotangent of the element of the `Fill`. The pullback of a function like `sign` returns
# `nothing` instead of a tuple, and that of one which ignores its argument `(nothing, nothing)`.
_fill_dx(::Nothing) = nothing
_fill_dx(dxs::Tuple) = last(dxs)

# The cotangents of the elements, from the pullback of each element of `Δ`. When their element type
# excludes `Nothing` (the usual case) they are the gradient as it is, which is known from the type
# alone, so nothing is checked or copied, and on a GPU no element is read. An element type of
# `Nothing` means that none of them has a gradient.
_fill_dxs(dxs::AbstractArray{Nothing}, z) = nothing
_fill_dxs(dxs::AbstractArray, z) = Nothing <: eltype(dxs) ? _fill_dxs_nothing(dxs, z) : dxs

# The element type is a union with `Nothing`, or can't be told.
function _fill_dxs_nothing(dxs, z)
  all(isnothing, dxs) && return nothing
  return map(dx -> something(dx, zero(z)), dxs)
end

# `sort` is a pure permutation of its input, so its pullback scatters the
# cotangent back through the sorting permutation. Computing it via `sortperm`
# (rather than differentiating the sort algorithm) keeps this GPU-friendly and
# adds support for the `dims` keyword, which ChainRules' 1-D `sort` rrule lacks.
# See #1499 (`sum(sort(x; dims=1))` on a CuArray previously errored).
@adjoint function sort(x::AbstractArray; kws...)
  p = sortperm(x; kws...)
  function sort_pullback(ȳ)
    x̄ = zero(ȳ)
    x̄[p] = ȳ
    return (x̄,)
  end
  return x[p], sort_pullback
end

# Sorted search
# =============

# `searchsorted*` return integer indices (or an index range) locating a value in a
# sorted array — piecewise-constant, integer-valued outputs whose derivative is zero.
# Their binary search computes a midpoint with the `>>>` (`lshr_int`) intrinsic, so
# without these the source transform recurses into a non-differentiable intrinsic and
# errors whenever the searched array is itself differentiable (e.g.
# `searchsortedlast.(eachcol(s), x)`). See #1156.
ChainRulesCore.@non_differentiable searchsortedfirst(::Any, ::Any)
ChainRulesCore.@non_differentiable searchsortedlast(::Any, ::Any)
ChainRulesCore.@non_differentiable searchsorted(::Any, ::Any)
