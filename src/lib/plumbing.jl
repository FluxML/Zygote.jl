# Zygote's own conversions between tangent formats, and the gradient bookkeeping around every
# pullback, are the identity on numbers and arrays of numbers. Reverse over reverse differentiates
# them like any other function of the pullback, which costs compile time for nothing.

_pullback(::AContext, ::typeof(z2d), dx::Numeric, p) = z2d(dx, p), d -> (nothing, d, nothing)

_pullback(::AContext, ::typeof(unthunk_tangent), x::Numeric) = x, d -> (nothing, d)
_pullback(::AContext, ::typeof(wrap_chainrules_output), x::Numeric) = x, d -> (nothing, d)
_pullback(::AContext, ::typeof(wrap_chainrules_input), x::Numeric) = x, d -> (nothing, d)

# Of the arrays, only those of floats of the same type and rank are projected to themselves.
function _pullback(::AContext, ::typeof(_project), x::Array{T,N}, dx::Array{T,N}) where {T<:AbstractFloat,N}
  return _project(x, dx), d -> (nothing, nothing, d)
end

_pullback(::AContext, ::typeof(accum_param), ::Context{false}, _, Δ) = Δ, d -> (nothing, nothing, nothing, d)

function _pullback(::AContext, ::typeof(gradindex), x::NTuple{N,Any}, i::Int) where N
  return x[i], d -> (nothing, ntuple(j -> j == i ? d : nothing, Val(N)), nothing)
end
