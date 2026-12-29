using IRTools: IRTools, IR, Variable, Pipe, xcall, var, prewalk, postwalk,
  blocks, argument!, arguments, branches,
  insertafter!, finish, expand!, prune!, substitute!, substitute,
  block, block!, branch!, Branch, return!, stmt, meta


# TODO: Temporary, to be removed when ChainRulesCore rrules are required to
# support thunks as an input and all instances of _adjoint_keepthunks in
# Zygote have been replaces by rrules:
macro _adjoint_keepthunks(ex)
  ZygoteRules.gradm(ex, false, true)
end
macro _adjoint_keepthunks!(ex)
  ZygoteRules.gradm(ex, true, true)
end


@inline tuple_va(N, xs) = xs
@inline tuple_va(N, x, xs...) = (x, tuple_va(N, xs...)...)
@inline tuple_va(::Val{N}, ::Nothing) where N = ntuple(_ -> nothing, Val(N))

iscall(x, m::Module, n::Symbol) = isexpr(x, :call) && x.args[1] == GlobalRef(m, n)

gradindex(x, i) = x[i]
gradindex(::Nothing, i) = nothing
xgetindex(x, i...) = xcall(Base, :getindex, x, i...)
xgradindex(x, i) = xcall(Zygote, :gradindex, x, i)

normalise!(ir) = ir |> IRTools.merge_returns!

function instrument_new!(ir, v, ex)
  isexpr(ex, :new) ? (ir[v] = xcall(Zygote, :__new__, ex.args...)) :
  isexpr(ex, :splatnew) ? (ir[v] = xcall(Zygote, :__splatnew__, ex.args...)) :
  ex
end

# Hack to work around fragile constant prop through overloaded functions
unwrapquote(x) = x
unwrapquote(x::QuoteNode) = x.value

is_getproperty(ex) = iscall(ex, Base, :getproperty) && length(ex.args) == 3

# `Some(value)` if the global `mod.name` is constant in `world`, else `nothing`. Generators run in
# their own definition world, not the `world` they generate code for, so with world-partitioned
# bindings (Julia 1.12+) a plain `isconst` misses globals defined after Zygote was loaded (#1680).
@static if isdefined(Base, :lookup_binding_partition)
  function const_global(world::UInt, mod::Module, name::Symbol)
    bpart = Base.lookup_binding_partition(world, GlobalRef(mod, name))
    while Base.is_some_binding_imported(Base.binding_kind(bpart))
      bpart = Base.lookup_binding_partition(world, Base.partition_restriction(bpart)::Core.Binding)
    end
    Base.is_defined_const_binding(Base.binding_kind(bpart)) || return nothing
    return Some(Base.partition_restriction(bpart))
  end
else
  const_global(world::UInt, mod::Module, name::Symbol) =
    isconst(mod, name) ? Some(getfield(mod, name)) : nothing
end

# Lowering turns a qualified name `M.f` into `getproperty(M, :f)`. Its gradient isn't inferred (#1817),
# and it hides the likes of `Base.getindex` from the passes below, so refer to the global itself.
# Before Julia 1.12, only names of nested modules get here.
function resolve_globals!(ir, world, bindings)
  refs = Dict{Variable,GlobalRef}()
  definition(x) = x isa Variable && haskey(ir, x) ? ir[x].expr : x
  for (v, st) in ir
    ex = st.expr
    isexpr(ex, :call) && length(ex.args) == 3 && ex.args[3] isa QuoteNode &&
      definition(ex.args[1]) == GlobalRef(Base, :getproperty) || continue
    obj, name = definition(ex.args[2]), ex.args[3].value
    mod = obj isa GlobalRef ? something(const_global(world, obj.mod, obj.name), Some(nothing)) : obj
    mod isa Module && name isa Symbol || continue
    ref = GlobalRef(mod, name)
    obj isa GlobalRef && !(obj in bindings) && push!(bindings, obj)
    ref in bindings || push!(bindings, ref)
    ir[v] = ref
    # Expose callees like Base.getindex without moving reads of mutable bindings.
    val = const_global(world, mod, name)
    val !== nothing && Base.issingletontype(typeof(something(val))) && (refs[v] = ref)
  end
  isempty(refs) || IRTools.prewalk!(x -> x isa Variable ? get(refs, x, x) : x, ir)
  return ir
end

# Preserve custom literal_getproperty adjoints for runtime field names too. Other keys,
# such as strings, may not be valid type parameters.
dynamic_getproperty(x, p::Union{Symbol,Int}) = literal_getproperty(x, Val(p))
dynamic_getproperty(x, p) = getproperty(x, p)

function instrument_getproperty!(ir, v, ex)
  if is_getproperty(ex)
    obj, prop = ex.args[2], unwrapquote(ex.args[3])
    if prop isa Union{Symbol,Int}
      ir[v] = xcall(Zygote, :literal_getproperty, obj, Val(prop))
    else
      ir[v] = xcall(Zygote, :dynamic_getproperty, obj, ex.args[3])
    end
  else
    ex
  end
end

is_literal_getfield(ex) =
  (iscall(ex, Core, :getfield) || iscall(ex, Base, :getfield)) &&
  length(ex.args) == 3 && ex.args[3] isa Union{QuoteNode,Integer}

# Here, only instrumenting getfield with literals is fine, since users should never have to
# define custom adjoints for literal_getfield
function instrument_getfield!(ir, v, ex)
  if is_literal_getfield(ex)
    ir[v] = xcall(Zygote, :literal_getfield, ex.args[2], Val(unwrapquote(ex.args[3])))
  else
    ex
  end
end

is_literal_getindex(ex) =
  iscall(ex, Base, :getindex) && length(ex.args) == 3 && ex.args[3] isa Union{Integer,QuoteNode}

# TODO: is this always correct for user defined getindex methods?
function instrument_getindex!(ir, v, ex)
  if is_literal_getindex(ex)
    ir[v] = xcall(Zygote, :literal_getindex, ex.args[2], Val(unwrapquote(ex.args[3])))
  else
    ex
  end
end

is_literal_iterate(ex) =
  iscall(ex, Base, :indexed_iterate) && length(ex.args) >= 3 && ex.args[3] isa Union{Integer,QuoteNode}

function instrument_iterate!(ir, v, ex)
  if is_literal_iterate(ex)
    ir[v] = xcall(Zygote, :literal_indexed_iterate, ex.args[2],
                  Val(unwrapquote(ex.args[3])), ex.args[4:end]...)
  else
    ex
  end
end

function instrument_literals!(ir, v, ex)
  ex = instrument_getproperty!(ir, v, ex)
  ex = instrument_getfield!(ir, v, ex)
  ex = instrument_getindex!(ir, v, ex)
  ex = instrument_iterate!(ir, v, ex)
end

function istrackable(x, world)
  x isa GlobalRef && x.mod ∉ (Base, Core) || return false
  val = const_global(world, x.mod, x.name)
  val === nothing && return true
  x = something(val)
  !(x isa Type || sizeof(x) == 0)
end

function instrument_global!(ir, v, ex, world)
  if istrackable(ex, world)
    ir[v] = xcall(Zygote, :unwrap, QuoteNode(ex), ex)
  else
    ir[v] = prewalk(ex) do x
      istrackable(x, world) || return x
      insert!(ir, v, xcall(Zygote, :unwrap, QuoteNode(x), x))
    end
  end
end

function instrument(ir::IR; world = Base.get_world_counter(), bindings = GlobalRef[])
  pr = Pipe(resolve_globals!(ir, world, bindings))
  for (v, st) in pr
    ex = st.expr
    if isexpr(ex, :foreigncall, :isdefined)
      continue
    elseif isexpr(ex, :(=))
      @assert ex.args[1] isa GlobalRef
      pr[v] = xcall(Zygote, :global_set, QuoteNode(ex.args[1]), ex.args[2])
    elseif isexpr(ex, :boundscheck)
      # Expr(:boundscheck) now appears in common Julia code paths, so we need to handle it.
      # For correctness sake, fix to true like https://github.com/dfdx/Umlaut.jl/issues/34.
      pr[v] = true
    else
      ex = instrument_new!(pr, v, ex)
      ex = instrument_literals!(pr, v, ex)
      ex = instrument_global!(pr, v, ex, world)
    end
  end
  ir = finish(pr)
  # GlobalRefs can turn up in branch arguments
  for b in blocks(ir), br in branches(b), i in 1:length(arguments(br))
    (ref = arguments(br)[i]) isa GlobalRef || continue
    arguments(br)[i] = push!(b, xcall(Zygote, :unwrap, QuoteNode(ref), ref))
  end
  return ir
end

is_broadcasted(ex) = iscall(ex, Base, :broadcasted)
is_materialize(ex) = iscall(ex, Base, :materialize) && length(ex.args) == 2

# A nested dot-broadcast lowers to `materialize(broadcasted(f, broadcasted(g, x), y))`. Rewrite
# each such tree of two or more `broadcasted` calls, whose results are each used once, by the next,
# into `zbroadcasted` calls and `zmaterialize(_, Val(spec))`, which may differentiate it as a whole
# (#1695). `spec` mirrors the tree, recording which leaves are the same variable, or literals.
function instrument_broadcasts!(ir::IR)
  nodes = Dict{Variable,Expr}()
  uses = Dict{Variable,Int}()
  use!(x) = (x isa Variable && (uses[x] = get(uses, x, 0) + 1); x)
  for (v, st) in ir
    is_broadcasted(st.expr) && (nodes[v] = st.expr)
    prewalk(use!, st.expr)
  end
  isempty(nodes) && return ir
  for b in blocks(ir), br in branches(b)
    use!(br.condition)
    foreach(use!, arguments(br))
  end
  child(x) = x isa Variable && haskey(nodes, x) && uses[x] == 1
  children(v) = filter(child, nodes[v].args[3:end])
  nnodes(v) = 1 + sum(nnodes, children(v); init = 0)
  spec(x) = child(x) ? (:node, map(spec, nodes[x].args[3:end])...) :
            x isa Variable ? (:var, x.id) :
            x isa Union{Number,Char} && isbits(x) ? (:lit, x) : (:other,)
  function rewrite!(v)
    foreach(rewrite!, children(v))
    ir[v] = xcall(Zygote, :zbroadcasted, nodes[v].args[2:end]...)
  end
  roots = [v => st.expr.args[2] for (v, st) in ir
           if is_materialize(st.expr) && child(st.expr.args[2]) && nnodes(st.expr.args[2]) >= 2]
  for (v, r) in roots
    s = spec(r)
    rewrite!(r)
    ir[v] = xcall(Zygote, :zmaterialize, r, Val(s))
  end
  return ir
end

const BranchNumber = UInt8

# Ids of the predecessors of every block, in increasing order. Same relation as
# `IRTools.predecessors` (fall-through included), but `predecessors` rescans the whole IR per block.
function predecessor_ids(ir::IR)
  nblocks = length(ir.blocks)
  preds = [Int[] for _ in 1:nblocks]
  for (id, bb) in enumerate(ir.blocks)
    for br in bb.branches
      br.block > 0 && addpred!(preds[br.block], id)
    end
    id < nblocks && all(IRTools.isconditional, bb.branches) && addpred!(preds[id+1], id)
  end
  return preds
end

addpred!(ps, id) = (isempty(ps) || last(ps) != id) && push!(ps, id)

function record_branches!(ir::IR)
  brs = Dict{Int,Variable}()
  preds = predecessor_ids(ir)
  for bb in blocks(ir)
    length(preds[bb.id]) > 1 || continue
    brs[bb.id] = argument!(bb, BranchNumber(0), BranchNumber)
    i = length(arguments(bb))
    n = 0
    # `argument!` makes a fall-through from the previous block explicit, which is a predecessor too
    for aa in preds[bb.id], br in branches(block(ir, aa))
      br.block == bb.id && (arguments(br)[i] = BranchNumber(n += 1))
    end
  end
  return ir, brs
end

ignored_f(f) = f in (GlobalRef(Base, :not_int),
                     GlobalRef(Core.Intrinsics, :not_int),
                     GlobalRef(Core, :(===)),
                     GlobalRef(Core, :apply_type),
                     GlobalRef(Core, :TypeVar),
                     GlobalRef(Core, :UnionAll),
                     GlobalRef(Core, :typeof),
                     GlobalRef(Core, :_typeof_captured_variable),
                     GlobalRef(Core, :throw),
                     GlobalRef(Base, :kwerr),
                     GlobalRef(Base, :diff_names),
                     GlobalRef(Core, :kwfunc),
                     GlobalRef(Core, :isdefined))

function ignored(ir, ex)
  isexpr(ex, :call) || return false
  f = ex.args[1]
  f isa Variable && haskey(ir, f) && (f = ir[f].expr)
  return ignored_f(f)
end

function primal(ir::IR)
  pr = Pipe(ir)
  pbs = Dict{Variable,Variable}()
  argument!(pr, at = 1)
  cx = argument!(pr, Context, at = 2)
  for (v, st) in pr
    ex = st.expr
    if isexpr(ex, :call) && !ignored(ir, ex)
      yJ = insert!(pr, v, stmt(xcall(Zygote, :_pullback, cx, ex.args...),
                               line = ir[v].line))
      pr[v] = xgetindex(yJ, 1)
      J = insertafter!(pr, v, stmt(xgetindex(yJ, 2),
                                   line = ir[v].line))
      pbs[v] = substitute(pr, J)
    end
  end
  pr = finish(pr)
  pr, brs = record_branches!(pr)
  return pr, brs, pbs
end

struct Primal
  ir::IR
  pr::IR
  varargs::Union{Int,Nothing}
  branches::Dict{Int,Variable}
  pullbacks::Dict{Variable,Variable}
end

function Primal(ir::IR; varargs = nothing, world = Base.get_world_counter(), bindings = GlobalRef[])
  ir = instrument_broadcasts!(instrument(normalise!(ir); world, bindings))
  pr, brs, pbs = primal(ir)
  Primal(expand!(ir), pr, varargs, brs, pbs)
end

# Backwards Pass

struct Alpha
  id::Int
end

Base.show(io::IO, x::Alpha) = print(io, "@", x.id)

alpha(x) = x
alpha(x::Variable) = Alpha(x.id)
IRTools.Variable(a::Alpha) = Variable(a.id)

sig(b::IRTools.Block) = unique([arg for br in branches(b) for arg in br.args if arg isa Variable])
sig(pr::Primal) = Dict(b.id => sig(b) for b in blocks(pr.ir))

function adjointcfg(pr::Primal)
  ir = empty(pr.ir)
  return!(ir, nothing)
  allpreds = predecessor_ids(pr.ir)
  for b in blocks(pr.ir)[2:end]
    block!(ir)
    preds = allpreds[b.id]
    rb = block(ir, b.id)
    for i = 1:length(preds)
      cond = i == length(preds) ? nothing :
        push!(rb, xcall(Base, :(!==), alpha(pr.branches[b.id]), BranchNumber(i)))
      branch!(rb, preds[i], unless = cond)
    end
    if isempty(preds) || (!isempty(branches(b)) && branches(b)[end] == IRTools.unreachable)
      # If `b` is unreachable, then no context produced by the primal should end up branching to `rb`
      push!(rb, xcall(Base, :error, "unreachable")) # `throw` is necessary for inference not to hit the `unreachable`
      branch!(rb, 0)
    end
  end
  sigs = sig(pr)
  for b in blocks(ir)[1:end-1], i = 1:length(sigs[b.id])
    argument!(b)
  end
  argument!(blocks(ir)[end])
  return ir, sigs
end

branchfor(ir, (from,to)) =
  get(filter(br -> br.block == to, branches(block(ir, from))), 1, nothing)

xaccum(ir) = nothing
xaccum(ir, x) = x
xaccum(ir, xs...) = push!(ir, xcall(Zygote, :accum!!, xs...))

function passthrough_expr(ex::Expr)
    # Metadata we want to preserve
    isexpr(ex, GlobalRef, :call, :isdefined, :inbounds, :meta, :loopinfo, :enter, :leave, :catch) && return true
    # ccalls and more that are safe to preserve/required for proper operation:
    # - jl_set_task_threadpoolid: added in 1.9 for @spawn
    isexpr(ex, :foreigncall) && unwrapquote(ex.args[1]) in (:jl_set_task_threadpoolid,) && return true
    return false
end

function adjoint(pr::Primal)
  ir, sigs = adjointcfg(pr)
  catch_blocks = falses(length(blocks(pr.ir)))
  for b in reverse(blocks(pr.ir))
    rb = block(ir, b.id)
    grads = Dict()
    # Partial sums, which `accum!!` may have left in an `AccumBuffer`
    buffered = Set{Any}(arguments(rb))
    grad(x, x̄) = push!(get!(Vector{Any}, grads, x), x̄)
    function grad(x)
      x̄s = get(grads, x, [])
      x̄ = xaccum(rb, x̄s...)
      length(x̄s) > 1 && push!(buffered, x̄)
      return x̄
    end
    unbuffer(x̄) = x̄ in buffered ? push!(rb, xcall(Zygote, :unbuffer, x̄)) : x̄
    # Backprop through (successor) branch arguments
    for i = 1:length(sigs[b.id])
      grad(sigs[b.id][i], arguments(rb)[i])
    end

    # Backprop through statements
    for v in reverse(keys(b))
      ex = b[v].expr

      if isexpr(ex, :catch)
        catch_blocks[first(ex.args)] = true
      end

      if haskey(pr.pullbacks, v)
        g = push!(rb, stmt(Expr(:call, alpha(pr.pullbacks[v]), unbuffer(grad(v))),
                           line = b[v].line))
        for (i, x) in enumerate(ex.args)
          x isa Variable || continue
          grad(x, push!(rb, stmt(xgradindex(g, i),
                                 line = b[v].line)))
        end
      elseif ex isa Core.PiNode
        grads[ex.val] = grads[v]
      elseif isexpr(ex) && !passthrough_expr(ex)
        push!(rb, stmt(xcall(Base, :error, """
                             Can't differentiate $(ex.head) expression $ex.
                             You might want to check the Zygote limitations documentation.
                             https://fluxml.ai/Zygote.jl/latest/limitations
                             """),
                       line = b[v].line))
      else # A literal value
        continue
      end
    end

    if b.id > 1 # Backprop through (predecessor) branch arguments
      gs = grad.(arguments(b))
      for (k, br) in enumerate(branches(rb))
        br.block == 0 && continue
        br′ = branchfor(pr.ir, br.block=>b.id)
        br′ === nothing && continue
        ins = br′.args
        ās = [[gs[j] for j = 1:length(ins) if ins[j] == sigs[br.block][i]] for i = 1:length(br.args)]
        # A branch's sums are computed only when it is taken, as those of another may not
        # add up (e.g. arrays of different sizes, #1746), in a block appended for it.
        if length(branches(rb)) > 1 && any(ā -> length(ā) > 1, ās)
          # `slots!` passes the arguments of every branch before taking one, which can overwrite
          # those of `rb` when it loops to itself, so they are read before.
          ās = [[x in arguments(rb) ? push!(rb, xcall(Base, :identity, x)) : x for x in ā] for ā in ās]
          eb = block!(ir)
          branch!(eb, br.block, [xaccum(eb, ā...) for ā in ās]...)
          branches(rb)[k] = Branch(br, block = eb.id, args = [])
        else
          # GPUArrays invalidates a broadcast into `br.args`
          for (i, ā) in enumerate(ās)
            br.args[i] = xaccum(rb, ā...)
          end
        end
      end
    else # Backprop function arguments
      gs = [unbuffer(grad(arg)) for arg = arguments(pr.ir)]
      Δ = push!(rb, pr.varargs === nothing ?
                      xcall(Zygote, :tuple, gs...) :
                      xcall(Zygote, :tuple_va, Val(pr.varargs), gs...))
      branches(rb)[1].args[1] = Δ
    end
  end

  for (id, is_catch) in enumerate(catch_blocks)
    is_catch || continue

    b = block(pr.ir, id)
    rb = block(ir, id)
    lines = [st.line for (_, st) in b if st.line > 0]
    err_message = if isempty(lines)
      "Can't differentiate function execution in catch block"
    else
      li = pr.ir.lines[first(lines)]
      "Can't differentiate function execution in catch block at $(li.file):$(li.line)."
    end
    pushfirst!(rb, stmt(xcall(Base, :error, err_message)))
  end

  return ir
end

# The reverse pass starts in the adjoint of the primal's last block `n`, followed by those of
# the others, in reverse, and the blocks appended for summing cotangents on one branch.
reverse_order(adj::IR, n) = [n:-1:1; n+1:length(blocks(adj))]

struct Adjoint
  primal::IR
  adjoint::IR
end

function Adjoint(ir::IR; varargs = nothing, normalise = true,
                 world = Base.get_world_counter(), bindings = GlobalRef[])
  pr = Primal(ir; varargs, world, bindings)
  adj = adjoint(pr) |> prune!
  if normalise
    permute!(adj, reverse_order(adj, length(blocks(pr.ir))))
    adj = IRTools.domorder!(adj) |> IRTools.renumber
  end
  Adjoint(pr.pr, adj)
end
