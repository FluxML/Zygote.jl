ignore_sig(T) = all(T -> T <: Type, T.parameters)

# A function of types alone, such as `fieldcount(T)`, returns a constant. Not so with implicit
# parameters, which it could read from globals.
constant_call(ctx, f, args) = ctx <: Context{false} && Base.issingletontype(f) &&
                              !isempty(args) && all(T -> T <: Type, args)

function edge!(m::IRTools.Meta, edge)
  m.code.edges === nothing && (m.code.edges = Any[])
  if m.code.edges isa Core.SimpleVector
    m.code.edges = Core.svec(m.code.edges..., edge)
  else
    push!(m.code.edges, edge)
  end
  return
end

# Qualified names are absent from the original method's global references. Both passes
# depend on them, since a binding change can also change the pullback record layout.
function codeinfo(meta, ir, bindings)
  ci = update!(meta.code, ir)
  @static if isdefined(Base, :lookup_binding_partition)
    for ref in bindings
      edge!(meta, convert(Core.Binding, ref))
    end
  end
  return ci
end

# The generators and what they call are not specialized on the signature they generate code for, or
# they would be compiled again for each one.

function _generate_pullback(@nospecialize(ctx), world, @nospecialize(f), @nospecialize(args...))
  # Try using ChainRulesCore
  if is_kwfunc(f, args...)
    # if it is_kw then `args[1]` are the keyword args, `args[2]` is actual function
    cr_T = Tuple{ZygoteRuleConfig{ctx}, args[2:end]...}
    chain_rrule_f = :chain_rrule_kw
  else
    cr_T = Tuple{ZygoteRuleConfig{ctx}, f, args...}
    chain_rrule_f = :chain_rrule
  end

  hascr, cr_edges, rule = has_chain_rrule(cr_T, world)
  if hascr
    if cr_T.parameters[2] === typeof(sum) && _use_sum_pullback(rule, f, args)
      impl = _sum_pullback
    elseif (f === typeof(getindex) || f === typeof(view)) && _use_index_pullback(rule, f, args)
      impl = _index_pullback
    elseif _use_element_pullback(rule, f, args)
      impl = _element_pullback
    elseif _use_scan_pullback(rule, f, args)
      impl = _scan_pullback
    else
      return :($chain_rrule_f(ZygoteRuleConfig(ctx), f, args...))
    end
    # Bypass only generic rules. A later custom rule must invalidate this choice.
    m = IRTools.meta(Tuple{typeof(impl), ctx, f, args...}; world)
    foreach(e -> edge!(m, e), cr_edges)
    return m.code
  end

  # No ChainRule, going to have to work it out.
  T = Tuple{f,args...}
  ignore_sig(T) && return :(f(args...), Pullback{$T}(()))
  constant_call(ctx, f, args) && return :(f(args...), Returns(nothing))

  g = try
    _generate_pullback_via_decomposition(T, world, :forward)
  catch e
    return :(throw($(CompileError(T,e))))
  end
  g === nothing && return :(f(args...), Pullback{$T}((f,)))
  meta, forw, bindings = g
  typed_branches(forw) && typed_record!(forw, T)
  ci = forward_codeinfo(meta, forw, bindings)
  # be ready to swap to using chainrule if one is declared;
  # after `update!`, which overwrites `ci.edges`
  foreach(e -> edge!(meta, e), cr_edges)
  return ci
end

function forward_codeinfo(meta, forw, bindings)
  argnames!(meta, Symbol("#self#"), :ctx, :f, :args)
  forw = varargs!(meta, forw, 3)
  # IRTools.verify(forw)
  forw = slots!(pis!(inlineable!(forw)))
  return codeinfo(meta, forw, bindings)
end

function _generate_pullback_record(world, @nospecialize(f), @nospecialize(args...))
  T = Tuple{f,args...}
  g = try
    _generate_pullback_via_decomposition(T, world, :forward)
  catch e
    return :(throw($(CompileError(T,e))))
  end
  g === nothing && return :(error("No code to differentiate for ", $T))
  return forward_codeinfo(g...)
end

function _generate_callable_pullback(@nospecialize(j), world, @nospecialize(Δ))
  T = j.parameters[1]
  ignore_sig(T) && return :nothing
  # `methodinstance` is the pullback object here, see below
  needs_typed_pullback(j) && return :(typed_pullback(methodinstance)(Δ))
  g = try
    _generate_pullback_via_decomposition(T, world, :backward)
  catch e
    return :(throw($(CompileError(T,e))))
  end
  if g === nothing
    Δ == Nothing && return :nothing
    # In this expression-return path the generated `(j::Pullback)(Δ)` body is built
    # from `_callable_pullback_generator`'s stub, whose arguments are named
    # `(:methodinstance, :Δ)` — so the pullback object is `methodinstance` here, not
    # `j`. Referencing `j` (the *generator's* argument name) leaks an undefined global
    # and dies with `UndefVarError: j` instead of this message. Use `methodinstance`,
    # matching how the sibling `_generate_pullback` refers to its stub's `f`/`args`.
    return :(error("Non-differentiable function $(repr(methodinstance.t[1]))"))
  end
  meta, back, bindings = g
  argnames!(meta, Symbol("#self#"), :Δ)
  # IRTools.verify(back)
  back = slots!(inlineable!(back))
  return codeinfo(meta, back, bindings)
end

# on Julia 1.10, generated functions need to keep track of the world age

function _forward_generator(world::UInt, source, ret)
  if ret isa Core.CodeInfo
    if isdefined(Base, :__has_internal_change) && Base.__has_internal_change(v"1.12-alpha", :codeinfonargs)
      ret.nargs = 4
      ret.isva = true
    end
    return ret
  end

  stub = Core.GeneratedFunctionStub(identity, Core.svec(:methodinstance, :ctx, :f, :args), Core.svec())
  stub(world, source, ret)
end

function _pullback_generator(world::UInt, source, @nospecialize(self), @nospecialize(ctx), @nospecialize(f), @nospecialize(args))
  T = Tuple{self,ctx,f,args...}
  return @something cached_code(T, world) cache_code!(T, world,
    _forward_generator(world, source, _generate_pullback(ctx, world, f, args...)))
end

@eval Base.@constprop :none function _pullback(ctx::AContext, f, args...)
  $(Expr(:meta, :generated, _pullback_generator))
  $(Expr(:meta, :generated_only))
end

function _pullback_record_generator(world::UInt, source, @nospecialize(self), @nospecialize(ctx), @nospecialize(f), @nospecialize(args))
  T = Tuple{self,ctx,f,args...}
  return @something cached_code(T, world) cache_code!(T, world,
    _forward_generator(world, source, _generate_pullback_record(world, f, args...)))
end

@eval function _pullback_record(ctx::AContext, f, args...)
  $(Expr(:meta, :generated, _pullback_record_generator))
  $(Expr(:meta, :generated_only))
end

function _callable_pullback_generator(world::UInt, source, @nospecialize(self), @nospecialize(Δ))
  T = Tuple{self,Δ}
  return @something cached_code(T, world) cache_code!(T, world,
    _backward_generator(world, source, _generate_callable_pullback(self, world, Δ)))
end

function _backward_generator(world::UInt, source, ret)
  if ret isa Core.CodeInfo
    if isdefined(Base, :__has_internal_change) && Base.__has_internal_change(v"1.12-alpha", :codeinfonargs)
      ret.nargs = 2
      ret.isva = false
    end
    return ret
  end

  stub = Core.GeneratedFunctionStub(identity, Core.svec(:methodinstance, :Δ), Core.svec())
  stub(world, source, ret)
end

@eval function (j::Pullback)(Δ)
  $(Expr(:meta, :generated, _callable_pullback_generator))
  $(Expr(:meta, :generated_only))
end

@eval function _zfusable(cx::AContext, bc::ZBroadcasted)
  $(Expr(:meta, :generated, _zfusable_generator))
  $(Expr(:meta, :generated_only))
end
