# Gradients of `x[inds...]` and `view(x, inds...)`, for arrays of numbers on the CPU or a GPU.
# Other arrays use the rules of ChainRules, which are slower: on a GPU, they copy the whole
# gradient to the host and back when `inds` has an array (#1776).

using GPUArraysCore: AbstractGPUArray, AnyGPUArray
using FillArrays: Fill

const HostArray{T} = Union{Array{T},Fill{T},SubArray{T,<:Any,<:Array},
  LinearAlgebra.Adjoint{T,<:Array},LinearAlgebra.Transpose{T,<:Array}}

"""
    IndexCotangent(x, project, dy, inds)

The function of a `Thunk` of the cotangent of `x`, given that of `x[inds...]`, `dy`, itself
maybe a thunk, which `project` standardises. It is not evaluated if `x` is constant, nor by
`accum!!`, which adds it to a buffer in place: indexing `x` in a loop would otherwise
make an array of the size of `x` at each step.
"""
struct IndexCotangent{X,P,D,I}
  x::X
  project::P
  dy::D
  inds::I  # from `to_indices`
end

const IndexThunk = Thunk{<:IndexCotangent}

# For one entry of an array on the host, as `x[i]` or `view(x, i)`. It evaluates to a `OneElement`.
const EntryThunk = Thunk{<:IndexCotangent{<:HostArray,<:Any,<:Any,<:Tuple{Vararg{Integer}}}}

const SingleIndexCotangent = Union{IndexThunk,ChainRules.OneElement}

# Keep the reads in `sum(i -> x[i] * x[i+1], ...)` sparse until the closure's
# cotangents are combined. Only group single reads so the type cannot grow in loops.
struct IndexSum{T<:Tuple{Vararg{SingleIndexCotangent}}}
  terms::T
end
const IndexSumThunk = Thunk{<:IndexSum}
const IndexedCotangent = Union{SingleIndexCotangent,IndexSumThunk}

(s::IndexSum)() = unbuffer(_own(s))

function (c::IndexCotangent)()
  dy = slice_cotangent(c)
  return dy isa AbstractZero ? dy : index_adjoint(c.x, dy, c.inds)
end

function slice_cotangent(c::IndexCotangent)
  dy = _numbers(wrap_chainrules_input(_unthunk(c.dy)))
  # `project` converts other elements with `map`
  return c.project(eltype(dy) <: float(eltype(c.x)) ? dy : _flat_gpu(dy))
end

# A tuple, or an array which had `nothing`s, as an array of numbers
_numbers(dy) = dy
_numbers(dy::AbstractArray{<:Number}) = dy
_numbers(dy::AbstractArray{<:AbstractZero}) = dy
_numbers(dy::Union{AbstractArray,ChainRulesCore.Tangent{<:Any,<:Tuple}}) = [d isa AbstractZero ? false : d for d in dy]

# Always a new array, or a `OneElement`
function index_adjoint(x, dy, inds)
  dx = fill!(similar(x, eltype(dy), axes(x)), zero(eltype(dy)))
  return ProjectTo(x)(addindex!(dx, dy, inds))
end

# Preserve the indices of offset axes, e.g. Fill(x, (-1:1,)).
index_coordinates(x) = CartesianIndices(map(Base.IdentityUnitRange, axes(x)))
index_adjoint(x::HostArray, dy, inds::Tuple{Vararg{Integer}}) =
  ProjectTo(x)(ChainRules.OneElement(only(dy), Tuple(index_coordinates(x)[inds...]), axes(x)))

# Rules may pass it to BLAS or an FFT, so are given an `Array` instead of a `OneElement`.
wrap_chainrules_input(t::EntryThunk) = wrap_chainrules_input(t.f())

function _use_index_pullback(rule, f, args)
  rule === nothing && return false
  return rule.method.module === ChainRules &&
    (rule.method.sig == Tuple{typeof(rrule), f, AbstractArray, Vararg} ||
     rule.method.sig == Tuple{typeof(rrule), typeof(view), AbstractArray, Integer, Vararg{Integer}}) &&
    args[1] <: Union{HostArray{<:Number},AnyGPUArray{<:Number}}
end

_index_pullback(_, f, args...) = ∇index(f, args...)

@inline function ∇index(f::F, x, inds::Vararg{Any,N}) where {F,N}
  y, plain_inds = index_primal(f, x, inds)
  project = ProjectTo(y)
  function index_back(Δ)
    dx = index_cotangent(x, project, index_input(Δ), plain_inds)
    return dx === nothing ? nothing : (nothing, dx, ntuple(Returns(nothing), Val(N))...)
  end
  return y, index_back
end

index_primal(f, x, inds) = f(x, inds...), to_indices(x, inds)

struct GPUIndices{A,I}
  axes::A
  inds::I
end

function index_primal(f, x::AnyGPUArray, inds)
  device_inds = device_indices(x, inds)
  return (@inbounds f(x, device_inds...)), GPUIndices(axes(x), scatter_indices(f, device_inds, inds))
end

# A vector may have been resized since the forward bounds check.
checked_indices(x, inds::Tuple) = inds
function checked_indices(x, saved::GPUIndices)
  axes(x) == saved.axes || throw(DimensionMismatch("array axes changed since the forward pass"))
  return saved.inds
end

# The scatter is unchecked. Save a private copy if the caller can still change
# the checked indices, either directly or through `parentindices` of a view.
function scatter_indices(f, device_inds, inds)
  map(device_inds) do i
    i isa AbstractGPUArray && (f === view || any(j -> j === i, inds)) ? copy(i) : i
  end
end
ChainRulesCore.@non_differentiable scatter_indices(::Any, ::Any, ::Any)

# Index arrays on the host are checked there, as doing it on the device waits for it, and
# copied to the device once for both passes.
function device_indices(x, inds)
  plain_inds = to_indices(x, inds)
  is_mask_of(x, inds...) || checkbounds(x, plain_inds...)
  return map(i -> device_index(x, i), plain_inds)
end
ChainRulesCore.@non_differentiable device_indices(::Any, ::Any)

is_mask_of(x, inds...) = false
is_mask_of(x, mask::AbstractArray{Bool}) = axes(mask) == axes(x)

device_index(x, i) = isbits(i) ? i : copyto!(similar(x, eltype(i), size(i)), convert(Array, i))
device_index(x, i::AbstractGPUArray) = i
device_index(x, i::AnyGPUArray) = copy(i)

index_input(Δ) = wrap_chainrules_input(Δ)
index_input(Δ::EntryThunk) = Δ

index_cotangent(x, project, dy, inds) = Thunk(IndexCotangent(x, project, bound_thunk(dy), inds))
index_cotangent(x, project, ::AbstractZero, inds) = nothing
# An entry of `x[inds...]` is one of `x`.
function index_cotangent(x::HostArray, ::ProjectTo{<:AbstractArray}, dy::EntryThunk, inds)
  c = dy.f
  I = @inbounds view(index_coordinates(x), map(recount, inds)...)
  return Thunk(IndexCotangent(x, c.project, c.dy, Tuple(I[c.inds...])))
end
# for arrays of `Bool`s
index_cotangent(x, ::ProjectTo{<:AbstractZero}, dy, inds) = nothing
index_cotangent(x, ::ProjectTo{<:AbstractZero}, ::AbstractZero, inds) = nothing

# In a loop, `x = x[2:end]` would nest the types of the thunks, and compile each anew.
bound_thunk(dy) = dy
bound_thunk(dy::Union{IndexThunk,IndexSumThunk}) = Thunk(deferred(Base.promote_op(dy.f), dy.f, defer_depth(dy) + 1))

defer_depth(t::IndexThunk) = defer_depth(t.f.dy)
defer_depth(t::IndexSumThunk) = maximum(defer_depth, t.f.terms)

# Nested AD evaluates it eagerly, like `defer`.
function _pullback(::AContext, ::typeof(index_cotangent), x, project, dy, inds)
  dx = _unthunk(index_cotangent(x, project, dy, inds))
  project_dy = ProjectTo(dy)
  function index_cotangent_pullback(Δ)
    ddx = _unthunk(Δ)
    (dx === nothing || ddx === nothing) && return nothing
    ddy = ddx[checked_indices(ddx, inds)...]
    return (nothing, nothing, nothing, wrap_chainrules_output(project_dy(ddy)), nothing)
  end
  return dx, index_cotangent_pullback
end

"""
    addindex!(dx, dy, inds)

`dx[inds...] .+= dy`, but adding up the elements of `dy` for an index that repeats.
"""
addindex!(dx, dy, inds) = ChainRules.∇getindex!(dx, dy, inds...)
addindex!(dx::Array, dy::Number, inds) = (dx[inds...] += dy; dx)
addindex!(dx::Array, dy::AbstractArray, inds::Tuple{Vararg{Integer}}) = (dx[inds...] += only(dy); dx)

function addindex!(dx::Array, dy::AbstractArray, inds)
  # Checked again, in case the forward pass was followed by a mutation of `inds`.
  inds = map(recount, inds)
  checkbounds(dx, inds...)
  length(dy) == prod(length, inds) || throw(DimensionMismatch("cannot add an array of size $(size(dy)) at these indices"))
  dy = IndexStyle(dy) isa IndexLinear ? dy : Array(dy)
  k = firstindex(dy) - 1
  for js in Iterators.product(Base.tail(inds)...)
    addcolumn!(dx, dy, k, first(inds), js)
    k += length(first(inds))
  end
  return dx
end

recount(i) = i
recount(i::Base.LogicalIndex) = typeof(i)(i.mask)

@inline function addcolumn!(dx, dy, k, is, js)
  for i in is
    k += 1
    @inbounds dx[i, js...] += dy[k]
  end
end
@inline function addcolumn!(dx, dy, k, is::AbstractUnitRange, js)
  @simd ivdep for l in 1:length(is)
    @inbounds dx[is[begin+l-1], js...] += dy[k+l]
  end
end
# Not `@simd`, as scattered stores are slower
@inline function addcolumn!(dx, dy, k, is::StepRange, js)
  for l in 1:length(is)
    @inbounds dx[is[begin+l-1], js...] += dy[k+l]
  end
end

function addindex!(dx::AbstractGPUArray, dy, inds)
  inds = checked_indices(dx, inds)
  if all(unique_index, inds)
    view(dx, inds...) .+= isbits(dy) ? dy : _gpu_like(dx, dy)
  elseif !isempty(dy)
    src = dy isa AbstractGPUArray{eltype(dx)} ? dy : (similar(dx, size(dy)) .= _gpu_like(dx, dy))
    scatter_add!(dx, src, inds...)
  end
  return dx
end

unique_index(i) = false
unique_index(i::Union{Integer,AbstractUnitRange,StepRange}) = true

"""
    scatter_add!(dx, dy, inds...)

`addindex!` for arrays on a GPU, where the additions for an index that repeats would race.
This copies `dx` to the host and back. With NNlib loaded, `NNlib.scatter!` adds on the device.
"""
scatter_add!(dx, dy, inds...) = ChainRules.∇getindex!(dx, dy, inds...)

# Whether the device can add to the elements of an array atomically
has_atomic_add(::AbstractGPUArray{T}) where {T} = T <: Union{Float32,Float64}
