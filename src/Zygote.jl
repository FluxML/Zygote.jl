module Zygote

using LinearAlgebra, Statistics
using LinearAlgebra: copytri!, AbstractTriangular

import ZygoteRules
import ZygoteRules: @adjoint, @adjoint!, AContext, adjoint, _pullback, pullback,
  literal_getproperty, literal_getfield, unthunk_tangent

using ZygoteRules: ZygoteRules
ZygoteRules.gradtuple0(::Tuple{Vararg{Nothing}}) = nothing
ZygoteRules.gradtuple1(::Tuple{Vararg{Nothing}}) = nothing
ZygoteRules.gradtuple2(::Tuple{Vararg{Nothing}}) = nothing
ZygoteRules.gradtuple3(::Tuple{Vararg{Nothing}}) = nothing

using ChainRulesCore
using ChainRules: ChainRules, AbstractThunk, rrule, unthunk, canonicalize
using IRTools
using MacroTools
using MacroTools: @forward

import Distributed: pmap, CachingPool, workers

export withgradient, gradient, withjacobian, jacobian, hessian, diaghessian, pullback, pushforward, @code_adjoint
export rrule_via_ad
@static if VERSION >= v"1.11.0-DEV.469"
  eval(Meta.parse("public jvp, vjp, hvp"))
end

const Numeric{T<:Number} = Union{T, AbstractArray{<:T}}

include("deprecated.jl")
export Params

include("tools/buffer.jl")
include("tools/builtins.jl")

include("forward/Forward.jl")
using .Forward

include("compiler/reverse.jl")
include("compiler/emit.jl")
include("compiler/chainrules.jl")
include("compiler/interface.jl")
include("compiler/show.jl")

include("lib/grad.jl")
include("lib/indexing.jl")
include("lib/lib.jl")
include("lib/plumbing.jl")
include("lib/literal_getproperty.jl")
include("lib/number.jl")
include("lib/base.jl")
include("lib/array.jl")
include("lib/iterate.jl")
include("lib/buffer.jl")
include("lib/broadcast.jl")
include("lib/broadcast_fusion.jl")
include("lib/forward.jl")
include("lib/utils.jl")
include("lib/range.jl")
include("lib/logexpfunctions.jl")

# we need to define this late, so that the genfuncs see lib.jl
# Move using statements out of this file to help with sysimage building
using IRTools: varargs!, inlineable!, pis!, slots!
using IRTools.Inner: argnames!, update!
include("compiler/interface2.jl")

include("profiler/Profile.jl")

using InteractiveUtils

# Clear Zygote's internal caches and force the pullback-generating `@generated`
# functions to be re-run. This is needed to pick up `ChainRulesCore.rrule`s (or
# `@adjoint`s) defined *after* a gradient has already been taken for the relevant
# signature, since the cached generated code does not always get invalidated
# (see https://github.com/FluxML/Zygote.jl/issues/1599).
function refresh()
  clear_decompositions!()
  include(joinpath(@__DIR__, "compiler", "interface2.jl"))
  return
end

macro profile(ex)
  @capture(ex, f_(x__)) || error("@profile f(args...)")
  quote
    _, back = _pullback($(esc(f)), $(esc.(x)...))
    Profile.juno(Profile.profile(back))
  end
end

include("precompile.jl")

end
