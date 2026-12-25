using Base: RefValue

"""
    ByRef(ref)

What a rule gets for the cotangent of a mutable object. That is one `Ref` in the context, to which
each use of the object adds, so copies of its content are partial sums, which would count the same
use more than once if added up (#1111). A `ByRef` reads like its content, a `NamedTuple`, and what
a rule passes on remains tied to the `Ref`.

A rule may also pass it on to another object than the one it is for, such as the original of a copy.
It is then a term to add to the `Ref` of that one. Which case it is shows only when they are added,
so until then sums are kept as a list, `refs`, and a `NamedTuple` from other rules, `rest`.
Each call of a pullback gets the `Ref` in a new `Ref`: from two calls it stands for two uses of the
same object, while twice from one call, as for `p + p`, it counts twice.
"""
struct ByRef <: Ref{Any}
  refs::Vector{RefValue{RefValue{Any}}}
  rest::Any
end
ByRef(r::RefValue{Any}) = ByRef([Ref(r)], nothing)
@non_differentiable ByRef(::RefValue)

_refs(x::ByRef) = getfield(x, :refs)
_rest(x::ByRef) = getfield(x, :rest)

function _sum_refs(refs, rest)
  dx = nothing
  for r in refs
    dx = accum(dx, r[][])
  end
  return accum(dx, rest)
end

Base.getindex(x::ByRef) = _sum_refs(_refs(x), _rest(x))
Base.getindex(x::ByRef, k::Union{Symbol,Integer,Tuple{Vararg{Symbol}}}) = x[][k]
Base.getproperty(x::ByRef, name::Symbol) = getproperty(x[], name)
Base.propertynames(x::ByRef) = propertynames(x[])
for f in (:keys, :values, :pairs, :length, :isempty)
  @eval Base.$f(x::ByRef) = $f(x[])
end
Base.haskey(x::ByRef, k) = haskey(x[], k)
Base.get(x::ByRef, k, default) = get(x[], k, default)
Base.iterate(x::ByRef, state...) = iterate(x[], state...)
Base.IteratorSize(::Type{ByRef}) = Base.HasLength()
Base.map(f, x::ByRef) = map(f, x[])
Base.merge(x::ByRef, ys::NamedTuple...) = merge(x[], ys...)
Base.merge(x::NamedTuple, y::ByRef) = merge(x, y[])
Base.show(io::IO, x::ByRef) = with_content(dx -> print(io, ByRef, "(", dx, ")"), x)
Base.:(==)(x::ByRef, y::NamedTuple) = x[] == y
Base.:(==)(x::NamedTuple, y::ByRef) = x == y[]

function accum(ref::RefValue, x::ByRef)
  dx = _sum_refs(filter(r -> r[] !== ref, _refs(x)), _rest(x))
  dx === nothing || (ref[] = accum(ref[], dx))
  return ref
end
accum(x::ByRef, ref::RefValue) = accum(ref, x)
function accum(x::ByRef, y::ByRef)
  refs = filter(r -> !any(s -> s[] === r[] && s !== r, _refs(x)), _refs(y))
  return ByRef(vcat(_refs(x), refs), accum(_rest(x), _rest(y)))
end
accum(x::ByRef, y::NamedTuple) = ByRef(_refs(x), accum(_rest(x), y))
accum(x::NamedTuple, y::ByRef) = accum(y, x)

ZygoteRules.unthunk_tangent(r::RefValue) = unthunk_tangent(r[])
function ZygoteRules.unthunk_tangent(r::RefValue{Any})
  r[] === nothing || (r[] = with_content(unthunk_tangent, r))
  return ByRef(r)
end
function ZygoteRules.unthunk_tangent(x::ByRef)
  foreach(r -> unthunk_tangent(r[]), _refs(x))
  return ByRef(_refs(x), unthunk_tangent(_rest(x)))
end

# `f(r[])`, with `r` empty meanwhile in case the object refers to itself
with_content(f, r::Ref) = f(r[])
function with_content(f, r::RefValue{Any})
  dx = r[]
  r[] = nothing
  y = f(dx)
  r[] = dx
  return y
end
function with_content(f, x::ByRef)
  dx = x[]
  refs = map(getindex, _refs(x))
  contents = map(getindex, refs)
  foreach(r -> r[] = nothing, refs)
  y = f(dx)
  foreach((r, c) -> r[] = c, refs, contents)
  return y
end

function _holds_ref(T::Type)
  T <: Union{Nothing,Number,AbstractThunk,AbstractArray{<:Number}} && return false
  T <: AbstractArray && return _holds_ref(eltype(T))
  T <: Union{Tuple,NamedTuple} && isconcretetype(T) && return any(_holds_ref, fieldtypes(T))
  return true
end

"""
    unref(dx)

Replaces the `Ref`s of mutable objects in a gradient by their content, at the end of the backward pass.
"""
unref(dx) = dx
unref(r::Union{RefValue,ByRef}) = with_content(unref, r)
@generated unref(dx::Union{Tuple,NamedTuple,AbstractArray}) = _holds_ref(dx) ? :(map(unref, dx)) : :dx
@generated unref(d::Dict) = _holds_ref(valtype(d)) ? :(_unref_dict(d)) : :d
_unref_dict(d::Dict{K}) where {K} = Dict{K,Any}(k => unref(v) for (k, v) in d)
unref(d::IdDict) = IdDict([k => unref(v) for (k, v) in d])

"""
    replace_cotangent(x̄, dx)

`dx`, a cotangent that takes the place of `x̄`, with the content of any `Ref`s that `x̄` holds
replaced, as the pullbacks of the objects they are for read them there.
"""
replace_cotangent(x̄, dx) = dx
function replace_cotangent(x̄::ByRef, dx::Union{Nothing,NamedTuple})
  zero = map(Returns(nothing), x̄[])
  refs = unique(getindex, _refs(x̄))
  foreach(r -> r[][] = zero, refs)
  first(refs)[][] = merge(zero, something(dx, (;)))
  return ByRef(refs, nothing)
end
replace_cotangent(x̄::Tuple, dx::Tuple) = length(x̄) == length(dx) ? map(replace_cotangent, x̄, dx) : dx
replace_cotangent(x̄::NamedTuple{K}, dx::NamedTuple{K}) where {K} = map(replace_cotangent, x̄, dx)
replace_cotangent(x̄::AbstractArray{<:Number}, dx::AbstractArray) = dx
replace_cotangent(x̄::AbstractArray, dx::AbstractArray) =
  axes(x̄) == axes(dx) ? map(replace_cotangent, x̄, dx) : dx

# ChainRules gets a `Tangent` with the fields of the object, whose type is not known here,
# and the `ByRef` in a last one.
abstract type MutableObject end
const RefTangent = Tangent{MutableObject,<:NamedTuple}

ref_tangent(dx::Ref) = Tangent{MutableObject}(; var"#ref" = dx)
ref_tangent(dx::Ref, content) = content
ref_tangent(dx::Ref, content::Tangent{Any,<:NamedTuple}) =
  Tangent{MutableObject}(; ChainRulesCore.backing(content)..., var"#ref" = dx)

wrap_chainrules_input(dx::Ref) = wrap_chainrules_input(dx[])
wrap_chainrules_input(dx::RefValue{Any}) = wrap_chainrules_input(unthunk_tangent(dx))
wrap_chainrules_input(dx::ByRef) =
  dx[] === nothing ? ref_tangent(dx) : ref_tangent(dx, with_content(wrap_chainrules_input, dx))
wrap_chainrules_output(t::RefTangent) = last(ChainRulesCore.backing(t))
ref_content(t::RefTangent) = wrap_chainrules_input(wrap_chainrules_output(t)[])

Base.getproperty(t::RefTangent, name::Symbol) = getproperty(ref_content(t), name)
Base.map(f, t::RefTangent) = map(f, ref_content(t))
ChainRulesCore.canonicalize(t::RefTangent) = wrap_chainrules_input(wrap_chainrules_output(t))
ChainRulesCore.ProjectTo(::ByRef) = identity
(::ProjectTo{<:Tangent{<:Ref}})(t::RefTangent) = t

Base.:+(t::RefTangent, s::RefTangent) = _add_to_ref(t, s)
Base.:+(t::RefTangent, s::Tangent) = _add_to_ref(t, s)
Base.:+(s::Tangent, t::RefTangent) = _add_to_ref(t, s)
# The result has the type of `t`, as it may have to go in an array of them.
function _add_to_ref(t::T, s) where {T}
  t̄ = wrap_chainrules_output(t)
  dx = accum(t̄, wrap_chainrules_output(s))
  t̄ isa ByRef && dx isa RefValue && (dx = ByRef(dx))
  return T(merge(ChainRulesCore.backing(t), (; var"#ref" = dx)))
end
