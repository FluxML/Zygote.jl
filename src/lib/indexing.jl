# Gradients of `x[inds...]` and `view(x, inds...)`, for arrays of numbers on the CPU or a GPU.
# Other arrays use the rules of ChainRules, which are slower: on a GPU, they copy the whole
# gradient to the host and back when `inds` has an array (#1776).

using GPUArraysCore: AbstractGPUArray, AnyGPUArray
using FillArrays: Fill

const HostArray{T} = Union{Array{T},Fill{T},SubArray{T,<:Any,<:Array},
  LinearAlgebra.Adjoint{T,<:Array},LinearAlgebra.Transpose{T,<:Array}}

const StructuredMatrix = Union{Diagonal{<:Number,<:Vector},
  Symmetric{<:Number,<:Matrix},Hermitian{<:Number,<:Matrix},
  UpperTriangular{<:Number,<:Matrix},LowerTriangular{<:Number,<:Matrix}}
const HostRowVector = Union{LinearAlgebra.Adjoint{<:Number,<:Vector},LinearAlgebra.Transpose{<:Number,<:Vector}}
const ProjectedMatrix = Union{StructuredMatrix,HostRowVector}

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

# For one entry on the host, as `x[i]` or `view(x, i)`. It evaluates to a projected `OneElement`.
const EntryThunk{X<:Union{HostArray,StructuredMatrix}} =
  Thunk{<:IndexCotangent{<:X,<:Any,<:Any,<:Tuple{Vararg{Integer}}}}

"""
    ElementCotangent(x, project, dy, ind)

Like `IndexCotangent`, for one entry of an `Array` of anything but numbers, such as arrays or
structs, at the linear index `ind`. It evaluates to an array of `nothing`s but for that entry.
"""
struct ElementCotangent{X<:Array,P,D}
  x::X
  project::P
  dy::D
  ind::Int
end

const ElementThunk = Thunk{<:ElementCotangent}

const SingleIndexCotangent = Union{IndexThunk,ElementThunk,ChainRules.OneElement}

# Keep the reads in `sum(i -> x[i] * x[i+1], ...)` sparse until the closure's
# cotangents are combined. Only group single reads so the type cannot grow in loops.
struct IndexSum{T<:Tuple{Vararg{SingleIndexCotangent}}}
  terms::T
end
const IndexSumThunk = Thunk{<:IndexSum}
const IndexedCotangent = Union{SingleIndexCotangent,IndexSumThunk}

(s::IndexSum)() = wrap_chainrules_input(unbuffer(_own(s)))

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
index_adjoint(x::Union{HostArray,StructuredMatrix}, dy, inds::Tuple{Vararg{Integer}}) =
  ProjectTo(x)(ChainRules.OneElement(only(dy), Tuple(index_coordinates(x)[inds...]), axes(x)))

# Keep the parent's cotangent a OneElement through `adjoint` and `transpose`.
function index_adjoint(x::HostRowVector, dy, inds::Tuple{Vararg{Integer}})
  _, j = Tuple(CartesianIndices(x)[inds...])
  op = x isa LinearAlgebra.Adjoint ? Base.adjoint : transpose
  return op(ChainRules.OneElement(op(only(dy)), (j,), axes(parent(x))))
end

function index_projector(x)
  p = ProjectTo(x)
  return p isa ProjectTo{AbstractArray} ? identity : p
end

# Store just the diagonal, including when the read used a linear index.
index_storage(x, T) = zeros(T, size(x))
index_storage(x::Diagonal, T) = Diagonal(zeros(T, size(x, 1)))

function addindex!(dx::Diagonal, dy, inds::Tuple{Vararg{Integer}})
  i, j = Tuple(CartesianIndices(dx)[inds...])
  i == j && (dx.diag[i] += only(dy))
  return dx
end

# When the wrapper is constructed inside the loop, pass a single entry
# through its constructor to the parent array.
function parent_entry(t::EntryThunk)
  c = t.f
  dy = slice_cotangent(c)
  dy isa AbstractZero && return nothing
  i, j = Tuple(CartesianIndices(c.x)[c.inds...])
  return parent_entry(c.x, only(dy), i, j)
end

parent_entry(x::Diagonal, d, i, j) =
  ChainRules.OneElement(i == j ? d : zero(d), (i,), axes(x.diag))
function parent_entry(x::Union{UpperTriangular,LowerTriangular}, d, i, j)
  stored = x isa UpperTriangular ? i <= j : i >= j
  return ChainRules.OneElement(stored ? d : zero(d), (i, j), axes(x))
end
function parent_entry(x::Union{Symmetric,Hermitian}, d, i, j)
  reflected = x.uplo == 'U' ? i > j : i < j
  if reflected
    i, j = j, i
    x isa Hermitian && (d = conj(d))
  elseif x isa Hermitian && i == j
    d = oftype(d, real(d))
  end
  return ChainRules.OneElement(d, (i, j), axes(x))
end

# ChainRules' `Diagonal` pullback calls `diag`, copying the whole vector.
@static if isdefined(ChainRules, :_Diagonal_pullback)
  (::ZBack{typeof(ChainRules._Diagonal_pullback)})(t::EntryThunk{<:Diagonal}) = (nothing, parent_entry(t))
end

# Rules may pass it to BLAS or an FFT, so are given an `Array` instead of a `OneElement`.
wrap_chainrules_input(t::EntryThunk) = wrap_chainrules_input(t.f())

# A thunk gives the tangents of ChainRules, whose `ProjectTo` may be composed with it
(c::ElementCotangent)() = wrap_chainrules_input(element_adjoint(c))
unthunk_tangent(t::ElementThunk) = element_adjoint(t.f)

function element_adjoint(c::ElementCotangent)
  dy = element_cotangent(c)
  dy === nothing && return nothing
  dx = fill!(similar(c.x, Union{Nothing,typeof(dy)}), nothing)
  dx[c.ind] = dy
  return dx
end

element_cotangent(c::ElementCotangent) = _project_element(c.project, _unthunk(c.dy))
_project_element(project, dy) = wrap_chainrules_output(project(wrap_chainrules_input(dy)))
_project_element(::typeof(identity), dy) = dy

# `b.data[i] += dy`, in a new buffer if `b.data` can't hold it
addelement!!(b, ::Nothing, i) = b
function addelement!!(b, dy, i)
  dx = b.data
  v = accum(dx[i], dy)
  if v isa eltype(dx)
    dx[i] = v
    return b
  end
  wider = copyto!(similar(dx, Base.promote_typejoin(eltype(dx), typeof(v))), dx)
  wider[i] = v
  return AccumBuffer(wider)
end

_narrow(dx::Array{T}) where {T} = any(isnothing, dx) ? dx : convert(Array{Base.nonnothingtype(T)}, dx)

element_thunk(x, project, dy, ind) = Thunk(ElementCotangent(x, project, dy, ind))
element_thunk(x, project, ::Nothing, ind) = nothing
element_thunk(x, ::ProjectTo{<:AbstractZero}, dy, ind) = nothing
element_thunk(x, ::ProjectTo{<:AbstractZero}, ::Nothing, ind) = nothing

# Nested AD evaluates it eagerly, like `index_cotangent`.
function _pullback(::AContext, ::typeof(element_thunk), x, project, dy, ind)
  dx = _unthunk(element_thunk(x, project, dy, ind))
  function element_thunk_pullback(Δ)
    ddx = _unthunk(Δ)
    (dx === nothing || ddx === nothing) && return nothing
    return (nothing, nothing, nothing, ddx[ind], nothing)
  end
  return dx, element_thunk_pullback
end

_use_element_pullback(rule, f, args) = f === typeof(getindex) && rule !== nothing &&
  rule.method.module === ChainRules && rule.method.sig == Tuple{typeof(rrule), f, AbstractArray, Vararg} &&
  args[1] <: Array && length(args) > 1 && all(T -> T <: Integer, args[2:end])

_element_pullback(_, f, args...) = ∇element(args...)

function ∇element(x::Array, inds::Vararg{Integer,N}) where {N}
  y = x[inds...]
  project = ProjectTo(y)
  ind = LinearIndices(x)[inds...]
  function element_back(Δ)
    dx = element_thunk(x, project, Δ, ind)
    return dx === nothing ? nothing : (nothing, dx, ntuple(Returns(nothing), Val(N))...)
  end
  return y, element_back
end

function _use_index_pullback(rule, f, args)
  rule === nothing && return false
  return rule.method.module === ChainRules &&
    (rule.method.sig == Tuple{typeof(rrule), f, AbstractArray, Vararg} ||
     rule.method.sig == Tuple{typeof(rrule), typeof(view), AbstractArray, Integer, Vararg{Integer}}) &&
    (args[1] <: Union{HostArray{<:Number},AnyGPUArray{<:Number}} ||
     args[1] <: StructuredMatrix && all(T -> T <: Union{Integer,CartesianIndex}, args[2:end]))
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
