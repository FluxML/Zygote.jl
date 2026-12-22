module ZygoteNNlibExt

using Base: tail
using ForwardDiff: Dual
using GPUArraysCore: AbstractGPUArray
using NNlib: NNlib
using Zygote: Zygote, has_atomic_add

# Scatters columns that span the leading `:`s of `inds`, or numbers if it has none, so that
# there is one index per column. Complex and dual numbers are columns of their components.
function Zygote.scatter_add!(dx::AbstractGPUArray{T}, dy::AbstractGPUArray{T}, inds...) where {T<:Union{AbstractFloat,Complex,Dual}}
  R = component_type(T)
  n, sz, sz_idx, js = split_columns(sizeof(T) ÷ sizeof(R), size(dx), size(dy), inds...)
  idx = vec(linear_index(dx, sz, sz_idx, js...))
  dx_, dy_ = reinterpret(R, vec(dx)), reinterpret(R, vec(dy))
  if n == 1
    atomic_scatter!(dx_, dy_, idx)
  else
    atomic_scatter!(reshape(dx_, n, :), reshape(dy_, n, :), idx)
  end
  return dx
end

component_type(::Type{T}) where {T} = T
component_type(::Type{Complex{T}}) where {T} = component_type(T)
component_type(::Type{<:Dual{<:Any,T}}) where {T} = component_type(T)

# The length of the columns, and the sizes and indices left past them
function split_columns(n, sz, sz_idx, i::Base.Slice, js...)
  # A trailing `:` beyond ndims(dx) spans an implicit singleton dimension.
  return split_columns(n * length(i), isempty(sz) ? sz : tail(sz), tail(sz_idx), js...)
end
split_columns(n, sz, sz_idx, js...) = n, sz, sz_idx, js

linear_index(dx, sz, sz_idx, j::AbstractGPUArray{<:Integer}) = j
linear_index(dx, sz, sz_idx, js...) =
  prod(sz) <= typemax(Int32) ? _linear_index(Int32, dx, sz, sz_idx, js) : _linear_index(Int, dx, sz, sz_idx, js)

function _linear_index(::Type{I}, dx, sz, sz_idx, js) where {I}
  linear = LinearIndices(sz)
  return broadcast!((k...) -> @inbounds(linear[k...]) % I, similar(dx, I, sz_idx), orthogonal((), js...)...)
end

# `js` reshaped for a broadcast over them to have the shape of `x[js...]`
orthogonal(pad) = ()
orthogonal(pad, j::Integer, js...) = (j, orthogonal(pad, js...)...)
orthogonal(pad, j::AbstractArray, js...) =
  (reshape(j, pad..., size(j)...), orthogonal((pad..., map(one, size(j))...), js...)...)

function atomic_scatter!(dx, dy, idx)
  has_atomic_add(dx) && return NNlib.scatter!(+, dx, dy, idx; checkbounds = false)
  sums = fill!(similar(dx, Float32), 0)
  NNlib.scatter!(+, sums, Float32.(dy), idx; checkbounds = false)
  return dx .+= sums
end

end # module
