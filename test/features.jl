using Zygote, Test, LinearAlgebra
import Random
using ChainRulesCore: @non_differentiable, NoTangent
import ChainRulesCore
using Zygote: Params, gradient, forwarddiff
using FillArrays: Fill
using Zygote.IRTools: IR, argument!, xcall, return!

@testset "gradient checkpointing" begin

    @testset "checkpointed does not change pullback value" begin
        for setup in [
                (f=identity, args = (1.0,), dy=1.0),
                (f=max, args = (1.0,2, 3), dy=1.0),
                (f=sum, args = (cos, [1.0, 2.0],), dy=1.0),
                (f=*, args = (randn(2,2),randn(2,2)), dy=randn(2,2)),
            ]
            y_ref, pb_ref = Zygote.pullback(setup.f, setup.args...)
            y_cp, pb_cp = Zygote.pullback(Zygote.checkpointed, setup.f, setup.args...)
            @test y_cp == y_ref
            @test pb_cp(setup.dy) == (nothing, pb_ref(setup.dy)...)
        end
    end

    @testset "checkpointed random draws" begin
        x = collect(1.0:16.0)
        loss(x) = sum(abs2, x .* (rand(length(x)) .> 0.5))

        Random.seed!(1)
        y, back = pullback(loss, x)
        dx = only(back(1.0))
        between, after = rand(), rand()

        Random.seed!(1)
        y_cp, back_cp = pullback(Zygote.checkpointed, loss, x)
        @test y_cp == y
        @test rand() == between
        @test last(back_cp(1.0)) == dx
        @test last(back_cp(1.0)) == dx
        @test rand() == after
    end

    @testset "checkpointed differentiates its forward pass (#1796)" begin
        # as `NNlib.within_gradient`, which Flux layers in automatic mode go by
        in_gradient(x) = false
        ChainRulesCore.rrule(::typeof(in_gradient), x) = true, _ -> (NoTangent(), NoTangent())

        seen = Bool[]
        function g(x)
            w = in_gradient(x)
            ChainRulesCore.ignore_derivatives(() -> push!(seen, w))
            return sum(x)
        end
        gradient(x -> Zygote.checkpointed(g, x), [1.0])
        @test seen == [true, true]

        # a dropout in automatic mode: the value and the gradient are those of the same function
        drop(x) = in_gradient(x) ? x .* (rand(length(x)) .> 0.5) .* 2 : x
        x = collect(1.0:8.0)
        Random.seed!(1)
        r = withgradient(x -> sum(abs2, drop(x)), x)
        Random.seed!(1)
        r_cp = withgradient(x -> sum(abs2, Zygote.checkpointed(drop, x)), x)
        @test r.val != sum(abs2, x)
        @test r_cp.val == r.val
        @test r_cp.grad == r.grad

        # outside of a gradient it is the call itself
        @test Zygote.checkpointed(drop, x) == x
    end

    @testset "checkpointed keeps nothing from its forward pass" begin
        mutable struct CheckpointBox
            a
        end
        blk(x) = (b = CheckpointBox(x .* 2); r = Ref(b.a .+ 1); sum(r[]))
        ctx = Zygote.Context()
        y, back = Zygote._pullback(ctx, Zygote.checkpointed, blk, [1.0, 2.0])
        @test ctx.cache === nothing
        @test y == 8.0
        @test ChainRulesCore.unthunk(back(1.0)[end]) == [2.0, 2.0]
        @test gradient(x -> Zygote.checkpointed(blk, x), [1.0, 2.0]) == ([2.0, 2.0],)
    end

    @testset "higher-order checkpointed random draws" begin
        cubic(x) = Zygote.checkpointed(y -> rand() * y^3, x)
        Random.seed!(1)
        expected = 12 * rand()
        Random.seed!(1)
        @test only(gradient(x -> only(gradient(cubic, x)), 2.0)) ≈ expected
    end

    mutable struct CountCalls
        f
        ncalls
    end
    CountCalls(f=identity) = CountCalls(f, 0)
    function (o::CountCalls)(x...)
        o.ncalls += 1
        o.f(x...)
    end

    f = CountCalls()
    g = CountCalls()
    h = CountCalls()

    y, pb = Zygote.pullback(h ∘ g ∘ f, 4.0)
    @test y === 4.0
    @test f.ncalls === g.ncalls === h.ncalls === 1
    @test pb(1.0) === (1.0,)
    @test f.ncalls === g.ncalls === h.ncalls === 1

    f = CountCalls()
    g = CountCalls()
    h = CountCalls()
    y,pb = Zygote.pullback(Zygote.checkpointed, h∘g∘f, 4.0)
    @test f.ncalls === g.ncalls === h.ncalls === 1
    @test pb(1.0) === (nothing, 1.0,)
    @test f.ncalls === g.ncalls === h.ncalls === 2
    @test pb(1.0) === (nothing, 1.0,)
    @test f.ncalls === g.ncalls === h.ncalls === 3

    f = CountCalls()
    g = CountCalls()
    h = CountCalls()
    function only_some_checkpointed(x)
        x2 = f(x)
        Zygote.checkpointed(h∘g, x2)
    end
    y,pb = Zygote.pullback(only_some_checkpointed, 4.0)
    @test f.ncalls === g.ncalls === h.ncalls === 1
    @test pb(1.0) === (1.0,)
    @test g.ncalls === h.ncalls === 2
    @test f.ncalls === 1

    @testset "nested checkpointing" begin
        f1 = CountCalls(sin)
        f2 = CountCalls(cos)
        f3 = CountCalls(max)
        function nested_checkpoints(x)
            Zygote.checkpointed() do
                a = f1(x)
                Zygote.checkpointed() do
                    b = f2(a)
                    Zygote.checkpointed() do
                        f3(a,b)
                    end
                end
            end
        end
        function nested_nocheckpoints(x)
            a = f1.f(x)
            b = f2.f(a)
            f3.f(a,b)
        end
        x = randn()
        y,pb = Zygote.pullback(nested_checkpoints, x)
        @test f1.ncalls == f2.ncalls == f3.ncalls
        dy = randn()
        pb(dy)
        @test f1.ncalls == 2
        @test f2.ncalls == 3
        @test f3.ncalls == 4
        y_ref, pb_ref = Zygote.pullback(nested_nocheckpoints, x)
        @test y_ref === y
        @test pb_ref(dy) == pb(dy)
    end
end

@testset "misc" begin
  add(a, b) = a+b
  _relu(x) = x > 0 ? x : 0
  f(a, b...) = +(a, b...)

  y, back = pullback(identity, 1)
  dx = back(2)
  @test y == 1
  @test dx == (2,)

  mul(a, b) = a*b
  y, back = pullback(mul, 2, 3)
  dx = back(4)
  @test y == 6
  @test dx == (12, 8)

  @test gradient(mul, 2, 3) == (3, 2)
  @test withgradient(mul, 2, 3) == (val = 6, grad = (3, 2))

  bool = true
  b(x) = bool ? 2x : x

  y, back = pullback(b, 3)
  dx = back(4)
  @test y == 6
  @test dx == (8,)

  fglobal = x -> 5x
  gglobal = x -> fglobal(x)

  @test gradient(gglobal, 2) == (5,)

  global bool = false

  y, back = pullback(b, 3)
  dx = back(4)
  @test y == 3
  @test getindex.(dx) == (4,)

  y, back = pullback(x -> sum(x.*x), [1, 2, 3])
  dxs = back(1)
  @test y == 14
  @test dxs == ([2,4,6],)

  function pow(x, n)
    r = 1
    while n > 0
      n -= 1
      r *= x
    end
    return r
  end

  @test gradient(pow, 2, 3) == (12,nothing)

  function pow_mut(x, n)
    r = Ref(one(x))
    while n > 0
      n -= 1
      r[] = r[] * x
    end
    return r[]
  end

  @test gradient(pow_mut, 2, 3) == (12,nothing)

  @test gradient(x -> 1, 2) == (nothing,)

  @test gradient(t -> t[1]*t[2], (2, 3)) == ((3, 2),)

  @test gradient(x -> x.re, 2+3im) === (1.0 + 0.0im,)  # one NamedTuple
  @test gradient(x -> x.re*x.im, 2+3im) == (3.0 + 2.0im,)  # two, different fields
  @test gradient(x -> x.re*x.im + x.re, 2+3im) == (4.0 + 2.0im,)  # three, with accumulation

  @test gradient(x -> abs2(x * x.re), 4+5im) == (456.0 + 160.0im,)   # gradient participates
  @test gradient(x -> abs2(x * real(x)), 4+5im) == (456.0 + 160.0im,)   # function not getproperty
  @test gradient(x -> abs2(x * getfield(x, :re)), 4+5im) == (456.0 + 160.0im,)

  struct Bar{T}
    a::T
    b::T
  end

  function mul_struct(a, b)
    c = Bar(a, b)
    c.a * c.b
  end

  @test gradient(mul_struct, 2, 3) == (3, 2)

  function mul_tuple(a, b)
    c = (a, b)
    c[1] * c[2]
  end

  @test gradient(mul_tuple, 2, 3) == (3, 2)

  function mul_lambda(x, y)
    g = z -> x * z
    g(y)
  end

  @test gradient(mul_lambda, 2, 3) == (3, 2)

  @test gradient((a, b...) -> *(a, b...), 2, 3) == (3, 2)

  @test gradient((x, a...) -> x, 1) == (1,)
  @test gradient((x, a...) -> x, 1, 1) == (1,nothing)
  @test gradient((x, a...) -> x == a, 1) == (nothing,)
  @test gradient((x, a...) -> x == a, 1, 2) == (nothing,nothing)

  kwmul(; a = 1, b) = a*b

  mul_kw(a, b) = kwmul(a = a, b = b)

  @test gradient(mul_kw, 2, 3) == (3, 2)

  function myprod(xs)
    s = 1
    for x in xs
      s *= x
    end
    return s
  end

  @test gradient(myprod, [1,2,3])[1] == [6,3,2]

  function mul_vec(a, b)
    xs = [a, b]
    xs[1] * xs[2]
  end

  @test gradient(mul_vec, 2, 3) == (3, 2)

  @test gradient(2) do x
    d = Dict()
    d[:x] = x
    x * d[:x]
  end == (4,)

  f(args...;a=nothing,kwargs...) = g(a,args...;kwargs...)
  g(args...;x=1,idx=Colon(),kwargs...) = x[idx]
  @test gradient(x->sum(f(;x=x,idx=1:1)),ones(2))[1] == [1., 0.]

  pow_rec(x, n) = n == 0 ? 1 : x*pow_rec(x, n-1)

  @test gradient(pow_rec, 2, 3) == (12, nothing)

  f(x) = throw(DimensionMismatch("fubar"))

  @test_throws DimensionMismatch gradient(f, 1)

  # NOTE: implicit-params tests (structs/closures with `Params`) live in test/deprecated.jl

  @test gradient(2) do x
    H = [1 x; 3 4]
    sum(H)
  end[1] == 1

  @test gradient(2) do x
    if x < 0
      throw("foo")
    end
    return x*5
  end[1] == 5

  @test gradient(x -> one(eltype(x)), rand(10))[1] === nothing

  # Three-way control flow merge
  @test gradient(1) do x
    if x > 0
      x *= 2
    elseif x < 0
      x *= 3
    end
    x
  end[1] == 2

  # Gradient of closure
  grad_closure(x) = 2x

  Zygote.@adjoint (f::typeof(grad_closure))(x) = f(x), Δ -> (1, 2)

  @test gradient((f, x) -> f(x), grad_closure, 5) == (1, 2)

  invokable(x) = 2x
  invokable(x::Integer) = 3x
  @test gradient(x -> invoke(invokable, Tuple{Any}, x), 5) == (2,)

  y, back = Zygote.pullback(x->tuple(x...), [1, 2, 3])
  @test back((1, 1, 1)) == ([1, 1, 1],)  # the cotangent of an array is an array (#1717)
end

@testset "nested AD" begin
  # For nested AD, until we support errors
  function grad(f, args...)
    y, back = pullback(f, args...)
    return back(1)
  end

  D(f, x) = grad(f, x)[1]

  @test D(x -> D(sin, x), 0.5) == -sin(0.5)
  @test D(x -> x*D(y -> x+y, 1), 1) == 1
  @test D(x -> x*D(y -> x*y, 1), 4) == 8

  @test sin''(1.0) ==  -sin(1.0)
  @test sin'''(1.0) ==  -cos(1.0)
end

@testset "compiler error" begin
  # Test for some compiler errors on complex CFGs
  function f(x)
    while true
      true && return
      foo(x) && break
    end
  end

  @test Zygote.@code_adjoint(f(1)) isa Zygote.Adjoint

  @test_throws ErrorException Zygote.gradient(1) do x
    push!([], x)
    return x
  end

  @test gradient(1) do x
    stk = []
    Zygote._push!(stk, x)
    stk = Zygote.Stack(stk)
    pop!(stk)
  end == (1,)

  @test gradient(x -> [x][1].a, Bar(1, 1)) == ((a=1, b=nothing),)

  @test gradient((a, b) -> Zygote.hook(-, a)*b, 2, 3) == (-3, 2)

  @test gradient(5) do x
    forwarddiff(x -> x^2, x)
  end == (10,)
end

@testset "Gradient chunking" begin
  for chunk_threshold in 1:10:100
    x = [1:100;]
    @test gradient(x) do x
      Zygote.forwarddiff(x -> x' * x, x; chunk_threshold = chunk_threshold)
    end == (2 * x,)
  end
end


@test gradient(1) do x
  if true
  elseif true
    nothing
  end
  x + x
end == (2,)

global_param = 3
global_r = 1

@testset "Global Params" begin
  cx = Zygote.Context()
  y, back = Zygote._pullback(cx, x -> x*global_param, 2)
  @test y == 6
  @test back(1) == (nothing, 3)
  ref = first(keys(Zygote.cache(cx)))
  @test ref isa GlobalRef
  @test_broken ref.mod == Main # TODO module is now "features###"
  @test ref.name == :global_param
  @test Zygote.cache(cx)[ref] == 2

  function pow_global(x, n)
    global global_r
    while n > 0
      global_r *= x
      n -= 1
    end
    return global_r
  end

  @test gradient(pow_global, 2, 3) == (12, nothing) broken=VERSION>=v"1.12"
end


@testset "pow" begin
  function pow_try(x)
    try
      2x
    catch e
      println("error")
    end
  end

  @test gradient(pow_try, 1) == (2,)

  function pow_simd(x, n)
    r = 1
    @simd for i = 1:n
      r *= x
    end
    return r
  end

  @test gradient(pow_simd, 2, 3) == (12,nothing)
end

@testset "tuple getindex" begin
  @test gradient(x -> size(x)[2], ones(2,2,2)) == (nothing,)
  @test gradient(x -> sum(size(x)[1:2]), ones(2,2,2)) == (nothing,)
  @test gradient(x -> sum(size(x)[1:2:3]), ones(2,2,2,2)) == (nothing,)
  @test gradient(x -> sum(size(x)[[1,2,1]]), ones(2,2,2)) == (nothing,)

  @test gradient((x,y,z) -> sum((x,y,z)[1:2]), 7, 8.8, 9.9) == (1.0, 1.0, nothing)
  @test gradient((x,y,z) -> sum((x,y,z)[[1,2,1]]), 1,2,3) == (2, 1, nothing)

  @test gradient(xs -> sum(x -> x[2], xs), [(1,2,3), (4,5,6)]) == ([(nothing, 1.0, nothing), (nothing, 1.0, nothing)],)
  @test gradient(xs -> sum(x -> prod(x[2:3]), xs), [(1,2,3), (4,5,6)]) == ([(nothing, 3.0, 2.0), (nothing, 6.0, 5.0)],)
  @test gradient(xs -> sum(first, xs), fill((4,3),2)) == ([(1.0, nothing), (1.0, nothing)],)
  @test gradient(xs -> sum(x -> abs2(x[1]), xs), fill((4,3),2)) == ([(8.0, nothing), (8.0, nothing)],)
end

@testset "@timed" begin
  if VERSION >= v"1.11"
    @test_broken gradient(x -> first(@timed x), 0) == (1,)
  else
    @test gradient(x -> first(@timed x), 0) == (1,)
  end
end

mutable struct MyMutable
  value::Float64
end

function foo!(m::MyMutable, x)
  m.value = x
end

function baz(args)
  m = MyMutable(0.)
  foo!(m, args...)
  m.value
end

let
  value, back = Zygote.pullback(baz, (1.0,))
  @test back(1.) == ((1.0,),)
end

mutable struct MWEGetter{G, U}
  idxs::G
  u::U
end

u = ones(3)
idxs = [1, 2]
mwe1574 = MWEGetter(idxs, u)

function fn1574(mwe)
  map(i -> mwe.u[i], mwe.idxs)
end

@testset "mutable struct, including Ref" begin
  # Zygote's representation is Base.RefValue{Any}((value = 7.0,)), but the
  # map to ChainRules types and back normalises to (value = 7.0,) same as struct:
  @test gradient(x -> x.value^2 + x.value, MyMutable(3)) === ((value = 7.0,),)

  # Same for Ref. This doesn't seem to affect `pow_mut` test in this file.
  @test gradient(x -> x.x^2 + x.x, Ref(3)) === ((x = 7.0,),)
  @test gradient(x -> real(x.x^2 + im * x.x), Ref(4)) === ((x = 8.0,),)

  # Field access of contents:
  @test gradient(x -> abs2(x.x) + 7 * x.x.re, Ref(1+im)) == ((x = 9.0 + 2.0im,),)
  @test gradient(x -> abs2(x[1].x) + 7 * x[1].x.re, [Ref(1+im)]) == ([(x = 9.0 + 2.0im,)],)
  @test gradient(x -> abs2(x[1].x) + 7 * real(x[1].x), [Ref(1+im)]) == ([(x = 9.0 + 2.0im,)],)

  @test gradient(x -> abs2(x[].x) + 7 * real(x[].x), Ref(Ref(1+im))) == ((x = (x = 9.0 + 2.0im,),),) # gave `nothing` from 0.6.0 to 0.6.41

  # Array of mutables:
  @test gradient(x -> sum(getindex.(x).^2), Ref.(1:3))[1] == [(;x=2i) for i in 1:3]
  @test gradient(x -> sum(abs2∘getindex, x), Ref.(1:3))[1] == [(;x=2i) for i in 1:3]

  @test gradient(x -> (getindex.(x).^2)[1], Ref.(1:3))[1][1] == (x=2.0,)  # rest are (x = 0.0,), but nothing would be OK too
  @test gradient(x -> (prod.(getindex.(x)))[1], Ref.(eachcol([1 2; 3 4])))[1][1] == (x = [3.0, 1.0],)

  # Broadcasting over Ref is handled specially. Tested elsewhere too.
  @test gradient(x -> sum(sum, x .* [1,2,3]), Ref([4,5])) == ((x = [6.0, 6.0],),)
  @test gradient(x -> sum(sum, Ref(x) .* [1,2,3]), [4,5]) == ([6.0, 6.0],)

  # Broadcasting/ Mapping over Mutables with differring graphs for fields
  @test gradient(x -> sum(fn1574(x)), mwe1574)[1] == (; idxs = [nothing, nothing], u = [1.0, 1.0, 0.0])
end

@testset "mutable accum_param bugs" begin
  mutable struct Mut{T}; x::T; end
  struct Imm{T}; x::T; end

  # Indexing a tuple containing a mutable struct gave `nothing`
  x1 = (Mut(3.0),)
  x2 = (Imm(3.0),)
  x3 = (Ref(3.0),)
  @test gradient(x -> x[1].x^2, x1)[1] == ((x = 6.0,),)  # fails on v0.6.0 v0.6.41
  @test gradient(x -> x[1].x^2, x2)[1] == ((x = 6.0,),)
  @test gradient(x -> x[1].x^2, x3)[1] == ((x = 6.0,),)  # fails on v0.6.0 v0.6.41
  i1 = 1
  @test gradient(x -> x[i1].x^2, x1)[1] == ((x = 6.0,),)  # fails on v0.6.0 v0.6.41
  @test gradient(x -> x[i1].x^2, x2)[1] == ((x = 6.0,),)
  @test gradient(x -> x[i1].x^2, x3)[1] == ((x = 6.0,),)  # fails on v0.6.0 v0.6.41

  @test gradient(x -> x[1][1].x^2, [x1])[1] == [((x = 6.0,),)]  # fails on v0.6.0 v0.6.41
  @test gradient(x -> x[1][1].x^2, [x2])[1] == [((x = 6.0,),)]
  @test gradient(x -> x[1][1].x^2, [x3])[1] == [((x = 6.0,),)]  # fails on v0.6.0 v0.6.41

  # When `getfield` returns a mutable struct, it gave `nothing`:
  x4 = Imm(Mut(4.0))
  x5 = Mut(Mut(4.0))
  x6 = Imm(Imm(4.0))
  @test gradient(x -> x.x.x^3, x4)[1] == (x = (x = 48.0,),)  # fails on v0.6.0 v0.6.41
  @test gradient(x -> x.x.x^3, x5)[1] == (x = (x = 48.0,),)  # fails on v0.6.0
  @test gradient(x -> x.x.x^3, x6)[1] == (x = (x = 48.0,),)  # fails on v0.6.41

  @test gradient(x -> x[2].x.x^3, [x4, x4])[1] == [nothing, (x = (x = 48.0,),)]  # fails on v0.6.0 v0.6.41
  @test gradient(x -> x[2].x.x^3, [x4, x5])[1] == [nothing, (x = (x = 48.0,),)]  # fails on v0.6.0
  @test gradient(x -> x[2].x.x^3, [x4, x6])[1] == [nothing, (x = (x = 48.0,),)]  # fails on v0.6.41

  # Check when using implicit parameters, Params cases used to pass:
  y1 = [3.0]
  y2 = (Mut(y1),)
  y3 = (Imm(y1),)
  @test_skip gradient(x -> sum(x[1].x)^2, y2)[1] == ((x = [6.0],),)  # fails on v0.6.0 v0.6.41... and with https://github.com/FluxML/Zygote.jl/pull/1453
  @test gradient(x -> sum(x[1].x)^2, y3)[1] == ((x = [6.0],),)

  @test gradient(x -> sum(x[1].x .+ x[1].x)^3, y2)[1] == ((x = [216.0],),)  # fails on v0.6.0 v0.6.41
  @test gradient(x -> sum(x[1].x .+ x[1].x)^3, y3)[1] == ((x = [216.0],),)

  i1 = 1
  @test gradient(x -> sum(x[i1].x .+ x[1].x)^3, y2)[1] == ((x = [216.0],),)  # fails on v0.6.0 v0.6.41
  @test gradient(x -> sum(x[i1].x .+ x[1].x)^3, y3)[1] == ((x = [216.0],),)
end

@testset "mutable object used more than once (#1111)" begin
  mutable struct MutX; x; end
  struct ImmA; a; end
  f(v) = v.a.x^2 + 7v.a.x

  g = gradient(f, ImmA(MutX(3.0)))
  @test g === ((a = (x = 13.0,),),)
  @test gradient(v -> f(v) + 5v.a.x, ImmA(MutX(3.0))) == ((a = (x = 18.0,),),)
  @test gradient(f, (a = MutX(3.0),)) == ((a = (x = 13.0,),),)
  @test gradient(v -> f(v.a), ImmA(ImmA(MutX(3.0)))) == ((a = (a = (x = 13.0,),),),)
  @test gradient(v -> f(v.a.x), ImmA(MutX(ImmA(MutX(3.0))))) == ((a = (x = (a = (x = 13.0,),),),),)
  @test gradient(v -> f(ImmA(v[1])), [Ref(3.0), Ref(1.0)]) == ([(x = 13.0,), nothing],)
  @test gradient(v -> f(ImmA(v.a[1])), ImmA([MutX(3.0)])) == ((a = [(x = 13.0,)],),)
  d = gradient(v -> f(ImmA(v.a[:k])), ImmA(Dict(:k => MutX(3.0))))[1].a
  @test d == Dict(:k => (x = 13.0,))
  @test gradient(d -> sum([v.x^2 for (k, v) in d]), Dict(:k => MutX(3.0))) == (Dict(:k => (x = 6.0,)),)
  @test pullback(f, ImmA(MutX(3.0)))[2](1.0) == g

  # Every occurrence of an object has its whole gradient
  p = MutX(3.0)
  @test gradient(v -> v.a.x^2 + 7v.b.x, (a = p, b = p)) == ((a = (x = 13.0,), b = (x = 13.0,)),)

  # An object made or changed by the function
  @test gradient(x -> f(ImmA(MutX(x))), 3.0) == (13.0,)
  @test gradient(x -> f((a = [Ref(x)][1],)), 3.0) == (13.0,)
  @test gradient(3.0) do x
    v = ImmA(MutX(x))
    v.a.x = v.a.x^2
    f(v)
  end == (6 * (2 * 9.0 + 7),)

  # Closures are immutable structs too, also in the rules of ChainRules
  @test gradient(p -> sum(map(i -> i * p.x, 1:3)), p) == ((x = 6.0,),)
  @test gradient(p -> sum(i -> i * p.x, 1:3), p) == ((x = 6.0,),)

  # Rules that pass the cotangent of the object on
  @test gradient(v -> v[1:1][1].x^2 + 7v[1:1][1].x + v[1].x, [MutX(3.0)]) == ([(x = 14.0,)],)
  @test gradient(v -> (w = v[[1, 1]]; w[1].x^2 + 7w[2].x), [Ref(3.0)]) == ([(x = 13.0,)],)
  @test gradient(x -> deepcopy(MutX(x)).x^2, 3.0) == (6.0,)
  @test gradient(v -> deepcopy(v).a.x^2 + v.a.x, ImmA(MutX(3.0))) == ((a = (x = 7.0,),),)
  @test gradient(x -> Zygote.hook(identity, MutX(x)).x^2, 3.0) == (6.0,)
  @test gradient(x -> Zygote.hook(identity, ImmA([MutX(x)])).a[1].x^2, 3.0) == (6.0,)
  @test gradient(x -> Zygote.hook(identity, MutX(ImmA(MutX(x)))).x.a.x^2, 3.0) == (6.0,)
  @test gradient(x -> Zygote.hook(d -> (x = 2d.x,), MutX(x)).x^2, 3.0) == (12.0,)
  @test gradient(x -> Zygote.hook(Returns(nothing), ImmA(MutX(x))).a.x^2 + x, 3.0) == (1.0,)

  # A pullback with its own context, as in the docs
  recompute(f, x) = f(x)
  Zygote.@adjoint recompute(f, x) = f(x), ȳ -> Zygote._pullback(f, x)[2](ȳ)
  @test gradient(v -> recompute(f, v) + v.a.x, ImmA(MutX(3.0))) == ((a = (x = 14.0,),),)
  @test gradient(x -> recompute(p -> p.x^2, MutX(x)), 3.0) == (6.0,)

  # An object which refers to itself
  c = MutX(nothing)
  c.x = (c, 2.0)
  @test gradient(c -> c.x[1].x[2]^2, c) == ((x = (nothing, 4.0),),)

  @test gradient(x -> gradient(f, ImmA(MutX(x)))[1].a.x^2, 3.0) == (52.0,)
end

@testset "adjoints of functions that return a mutable object" begin
  mutable struct MutXY; x; y; end
  readwith(f, x) = MutXY(x, 2x)
  Zygote.@adjoint readwith(f, x) = MutXY(x, 2x), Δ -> (nothing, f(Δ))
  dx(f) = gradient(x -> (p = readwith(f, x); p.x^2 + p.y), 3.0)[1]
  # The cotangent reads like a `NamedTuple`
  @test dx(Δ -> Δ.x + 2Δ.y) == 8.0
  @test dx(Δ -> ((; x, y) = Δ; x + 2y)) == 8.0
  @test dx(Δ -> ((x, y) = Δ; x + 2y)) == 8.0
  @test dx(Δ -> Δ[:x] + 2Δ[2] + length(Δ)) == 10.0
  @test dx(Δ -> haskey(Δ, :x) && !haskey(Δ, :z) && keys(Δ) == propertynames(Δ) == (:x, :y) ? get(Δ, :z, 1.0) : 0.0) == 1.0
  @test dx(Δ -> sum(map(d -> 2d, Δ))) == 14.0
  @test dx(Δ -> sum(values(Δ)) + last(last(pairs(Δ)))) == 8.0
  @test dx(Δ -> sum(merge((; Δ..., y = 0.0), (z = 1.0,)))) == 7.0
  @test dx(Δ -> Δ === nothing ? 0.0 : Zygote.accum(Δ, (x = 1.0, y = nothing)).x) == 7.0
  @test dx(Δ -> Δ == (x = 6.0, y = 1.0) ? 1.0 : 0.0) == 1.0
  # ... and like a `Ref` of one, as before 0.7.6
  @test dx(Δ -> Δ isa Ref ? Δ[].x : 0.0) == 6.0

  nested(x) = (a = [MutXY(x, MutXY(x, x))],)
  Zygote.@adjoint nested(x) = nested(x), Δ -> (Δ.a[1].x + Δ.a[1].y.x,)
  @test gradient(x -> (q = nested(x); q.a[1].x^2 + 2q.a[1].y.x + q.a[1].x), 3.0) == (9.0,)

  mutable struct MutNew; x; MutNew(args...) = new(args...); end
  @test gradient(x -> (p = MutNew(x); p.x^2 + p.x), 3.0) == (7.0,)
end

@testset "NamedTuples" begin
  @test gradient(x -> x.a, (a=1, b=2)) == ((a = 1, b = nothing),)
  @test gradient(x -> x[1].a, [(a=1, b=2)]) == ([(a = 1, b = nothing)],)
  @test gradient(x -> x[1].a, [(a=1, b=2), (a=3, b=4)]) == ([(a = 1, b = nothing), nothing],)

  # Mix with Ref
  @test gradient(x -> x[].a, Ref((a=1, b=2))) == ((x = (a = 1, b = nothing),),)
  @test gradient(x -> x[1][].a, [Ref((a=1, b=2)), Ref((a=3, b=4))]) == ([(x = (a = 1, b = nothing),), nothing],)
  @test gradient(x -> x[1].a, [(a=1, b=2), "three"]) == ([(a = 1, b = nothing), nothing],)

  @testset "indexing kwargs" begin
    inner_lit_index(; kwargs...) = kwargs[:x]
    outer_lit_index(; kwargs...) = inner_lit_index(; x=kwargs[:x])

    inner_dyn_index(k; kwargs...) = kwargs[k]
    outer_dyn_index(k; kwargs...) = inner_dyn_index(k; x=kwargs[k])

    @test gradient(x -> outer_lit_index(; x), 0.0) == (1.0,)
    @test gradient((x, k) -> outer_dyn_index(k; x), 0.0, :x) == (1.0, nothing)
  end
end

function type_test()
   Complex{<:Real}
end

@test pullback(type_test)[1] == Complex{<:Real}

@testset "Pairs" begin
  @test (x->10*pairs((a=x, b=2))[1])'(100) === 10.0
  @test (x->10*pairs((a=x, b=2))[2])'(100) === nothing
  foo(;kw...) = 1
  @test gradient(() -> foo(a=1,b=2.0)) === ()

  @test (x->10*(x => 2)[1])'(100) === 10.0
  @test (x->10*(x => 2)[2])'(100) === nothing

  @test gradient(x-> (:x => x)[2], 17) == (1,)

  d = Dict(:x=>1.0, :y=>3.0);
  @test gradient(d -> Dict(:x => d[:x])[:x], d) == (Dict(:x => 1),)
end

@testset "kwarg splatting, pass in object" begin
  g(; kwargs...) = kwargs[:x] * kwargs[:z]
  h(somedata) = g(; somedata...)
  @test gradient(h, (; x=3.0, y=4.0, z=2.3)) == ((x = 2.3, y = nothing, z = 3.0),)
  @test gradient(h, Dict(:x=>3.0, :y=>4.0, :z=>2.3)) == ((y = nothing, z = 3.0, x = 2.3),)

  # for when no kwargs have grads backpropogated
  no_kwarg_grad(x; kwargs...) = x[kwargs[:i]]
  @test gradient(x -> no_kwarg_grad(x; i=1), [1]) == ([1],)
end

@testset "Iterators" begin
  # enumerate
  @test gradient(1:5) do xs
    sum([x^i for (i,x) in enumerate(xs)])
  end == ([1, 4, 27, 256, 3125],)

  @test gradient([1,10,100]) do xs
    sum([xs[i]^i for (i,x) in enumerate(xs)])
  end == ([1, 2 * 10^1, 3 * 100^2],)

  @test gradient([1,10,100]) do xs
    sum((xs[i]^i for (i,x) in enumerate(xs))) # same without collect
  end == ([1, 2 * 10^1, 3 * 100^2],)

  # zip
  # On Julia 1.4 and earlier, [x/y for (x,y) in zip(10:14, 1:10)] is a DimensionMismatch,
  # while on 1.5 - 1.7 it stops early.

  @test gradient(10:14, 1:10) do xs, ys
    sum([x/y for (x,y) in zip(xs, ys)])
  end[2] ≈ vcat(.-(10:14) ./ (1:5).^2, zeros(5))

  @test_broken gradient(10:14, 1:10) do xs, ys
    sum(x/y for (x,y) in zip(xs, ys))   # same without collect
    # Here @adjoint function Iterators.Zip(xs) gets dy = (is = (nothing, nothing),)
  end[2] ≈ vcat(.-(10:14) ./ (1:5).^2, zeros(5))

  bk_z = pullback((xs,ys) -> sum([abs2(x*y) for (x,y) in zip(xs,ys)]), [1,2], [3im,4im])[2]
  @test bk_z(1.0)[1] isa AbstractVector{<:Real}  # projection

  # Iterators.Filter
  @test gradient(2:9) do xs
    sum([x^2 for x in xs if iseven(x)])
  end == ([4, 0, 8, 0, 12, 0, 16, 0],)

  @test gradient(2:9) do xs
    sum(x^2 for x in xs if iseven(x)) # same without collect
  end == ([4, 0, 8, 0, 12, 0, 16, 0],)

  # Iterators.Product
  @test gradient(1:10, 3:7) do xs, ys
    sum([x^2+y for x in xs, y in ys])
  end == (10:10:100, fill(10, 5))

  @test_broken gradient(1:10, 3:7) do xs, ys
    sum(x^2+y for x in xs, y in ys)  # same without collect
    # Here @adjoint function Iterators.product(xs...) gets dy = (iterators = (nothing, nothing),)
  end == (10:10:100, fill(10, 5))

  # Repeat that test without sum(iterator) -- also receives dy = (iterators = (nothing, nothing),)
  function prod_acc(xs, ys)
    out = 0
    # for (x,y) in Iterators.product(xs, ys)
    #   out += x^2+y
    for xy in Iterators.product(xs, ys)
      out += xy[1]^2 + xy[2]
    end
    out
  end
  @test prod_acc(1:10, 3:7) == sum(x^2+y for x in 1:10, y in 3:7)
  gradient(prod_acc, 1:10, 3:7) == (nothing, nothing) # sadly
  @test_broken gradient(prod_acc, 1:10, 3:7) == (10:10:100, fill(10, 5))

  @test gradient(rand(2,3)) do A
    sum([A[i,j] for i in 1:1, j in 1:2])
  end == ([1 1 0; 0 0 0],)

  @test gradient(ones(3,5), 1:7) do xs, ys
    sum([x+y for x in xs, y in ys])
  end == (fill(7, 3,5), fill(15, 7))

  bk_p = pullback((xs,ys) -> sum([x/y for x in xs, y in ys]), Diagonal([3,4,5]), [6,7]')[2]
  @test bk_p(1.0)[1] isa Diagonal  # projection
  @test bk_p(1.0)[2] isa Adjoint

  # Iterators.Product with enumerate
  @test gradient([2 3; 4 5]) do xs
    sum([x^i+y for (i,x) in enumerate(xs), y in xs])
  end == ([8 112; 36 2004],)
end

# https://github.com/JuliaDiff/ChainRules.jl/issues/257
@testset "Keyword Argument Passing" begin
  struct Type1{VJP}
    x::VJP
  end

  struct Type2{compile}
    Type2(compile=false) = new{compile}()
  end

  function loss_adjoint(θ)
    sum(f(sensealg=Type1(Type2(true))))
  end

  i = 1
  x = Any[nothing,nothing]
  g(x,i,sensealg) = x[i] = sensealg
  @non_differentiable g(::Any, ::Any, ::Any)
  function f(;sensealg=nothing)
    g(x,i,sensealg)
    return rand(100)
  end

  loss_adjoint([1.0])
  i = 2
  Zygote.gradient(loss_adjoint,[1.0])
  @test x[1] == x[2]
end

@testset "splats" begin
  @test gradient(x -> max(x...), [1,2,3])[1] == [0,0,1]
  @test gradient(x -> min(x...), (1,2,3))[1] === (1.0, 0.0, 0.0)

  @test gradient(x -> max(x...), [1 2; 3 4])[1] == [0 0; 0 1]
  @test gradient(x -> max(x...), [1,2,3]')[1] == [0 0 1]

  # https://github.com/FluxML/Zygote.jl/issues/599
  @test gradient(w -> sum([w...]), [1,1])[1] isa AbstractVector

  # https://github.com/FluxML/Zygote.jl/issues/1417
  # splatting an array into vcat gives it a Tuple cotangent, which the vcat rrule
  # then projects directly via `ProjectTo{AbstractArray}`
  function loss1417(theta)
    x1 = vcat([theta], 5)
    x2 = vcat(x1...)
    return x2[1]
  end
  @test gradient(loss1417, 1.0) == (1.0,)
  @test gradient(x -> sum(vcat(x...)), [1.0, 2.0, 3.0])[1] == [1.0, 1.0, 1.0]

  # https://github.com/FluxML/Zygote.jl/issues/866
  f866(x) = reshape(x, fill(2, 2)...)
  @test gradient(x->sum(f866(x)), rand(4))[1] == [1,1,1,1]

  # https://github.com/FluxML/Zygote.jl/issues/1567
  # reshape of a non-differentiable array gets a `nothing`/`AbstractZero` cotangent
  @test gradient(w -> sum(w * reshape(rand(Bool, 12), 3, 4)), rand(2, 3))[1] |> size == (2, 3)
  @test gradient(w -> sum(w * reshape(trues(6), 2, 3)), rand(4, 2))[1] |> size == (4, 2)

  # https://github.com/FluxML/Zygote.jl/issues/731
  f731(x) = sum([x' * x, x...])
  @test gradient(f731, ones(3))[1] ≈ fill(3.0, 3)

  # https://github.com/FluxML/Zygote.jl/issues/1198
  # Loop-carried variables that permute every iteration (a swap or rotation)
  # used to drop the gradient (silent `nothing`): the adjoint loop swaps two
  # block arguments per iteration, which was mis-lowered as a non-parallel copy.
  function swap1198(x)
    a, b = x, 2x
    for _ in 1:3
      a, b = b, a
    end
    return a
  end
  @test gradient(swap1198, 1.0) == (2.0,)  # 3 swaps of (x, 2x) -> returns 2x

  function rotate1198(x)
    v0, v1, v2 = x, 2x, 3x
    for _ in 1:4
      v0, v1, v2 = v1, v2, v0
    end
    return v0
  end
  @test gradient(rotate1198, 1.0) == (2.0,)  # 4 rotations -> v0 holds 2x
end

# https://github.com/FluxML/Zygote.jl/issues/1687
@testset "splatting a vector of arrays into vcat/hcat" begin
  for cat in (vcat, hcat)
    vecs = [randn(3) for _ in 1:4]
    mats = cat === vcat ? [randn(k, 2) for k in 1:4] : [randn(2, k) for k in 1:4]
    for vs in (vecs, mats, view(mats, 2:4), [view(v, 1:2) for v in vecs])
      @test gradient(vs -> sum(abs2, cat(vs...)), vs)[1] ≈ 2 .* vs
      @test gradient(vs -> sum(abs2, cat(vs...)), vs)[1] ≈ gradient(vs -> sum(abs2, reduce(cat, vs)), vs)[1]
    end

    # cotangent slices go to the right arguments
    vs = cat === vcat ? [randn(k, 2) for k in 1:4] : [randn(2, k) for k in 1:4]
    w = randn(size(cat(vs...)))
    dvs = gradient(vs -> sum(w .* cat(vs...)), vs)[1]
    @test cat(dvs...) == w
    @test size.(dvs) == size.(vs)
    @test gradient(vs -> sum(w .* cat(vs...)), Any[vs...])[1] == dvs  # generic path

    # also when the vector of arrays is computed, or used more than once
    ps = [1.0, 2.0, 3.0]
    @test gradient(ps -> sum(abs2, cat(map(p -> p .* vecs[1], ps)...)), ps)[1] ≈ [2p * sum(abs2, vecs[1]) for p in ps]
    expected = 2 .* vecs
    expected[1] .+= 1
    @test gradient(vs -> sum(abs2, cat(vs...)) + sum(vs[1]), vecs)[1] ≈ expected
    @test Zygote.hessian(ps -> sum(abs2, cat(map(p -> p .* vecs[1], ps)...)), ps) ≈ Diagonal(fill(2sum(abs2, vecs[1]), 3))

    # splats mixed with other arguments are unchanged
    extra = cat === vcat ? 1.0 : randn(3)
    @test gradient(vs -> sum(abs2, cat(extra, vs..., extra)), vecs)[1] ≈ 2 .* vecs
    @test gradient(vs -> sum(abs2, cat(vs[1], vs[2:end]...)), vecs)[1] ≈ 2 .* vecs

    # empty, heterogeneous and non-array containers fall back to the generic splat
    @test gradient(vs -> length(cat(vs...)), Vector{Vector{Float64}}())[1] === nothing
    @test Zygote.pullback(vs -> cat(vs...), Vector{Vector{Float64}}())[1] == cat(Vector{Float64}[]...)
    anys = Any[randn(3), randn(3)]
    @test gradient(vs -> sum(abs2, cat(vs...)), anys)[1] ≈ 2 .* anys
    @test all(map(≈, gradient(vs -> sum(abs2, cat(vs...)), Tuple(vecs))[1], 2 .* Tuple(vecs)))
    xs = randn(4)
    @test gradient(xs -> sum(abs2, cat(xs...)), xs)[1] ≈ 2 .* xs
  end

  # a vector mixed with matrices keeps vector cotangents
  mixed = Union{Vector{Float64}, Matrix{Float64}}[randn(2), randn(3, 1)]
  @test size.(gradient(vs -> sum(abs2, vcat(vs...)), mixed)[1]) == size.(mixed)
  mixed = Union{Vector{Float64}, Matrix{Float64}}[randn(2), randn(2, 2)]
  @test size.(gradient(vs -> sum(abs2, hcat(vs...)), mixed)[1]) == size.(mixed)

  # the pullback must not depend on the number of arguments, which made the first gradient
  # take seconds for a hundred arguments
  for cat in (vcat, hcat)
    pb(n) = typeof(Zygote._pullback(Zygote.Context(), Core._apply_iterate, iterate, cat, [rand(3) for _ in 1:n])[2])
    @test pb(3) == pb(4)

    vs = [rand(10) for _ in 1:200]
    f(vs) = gradient(vs -> sum(abs2, cat(vs...)), vs)
    f(vs)
    @test @allocated(f(vs)) < 300_000  # ~80 kB, versus ~3 MB for the generic splat

    # the cotangent of `sum` is a thunk, which ChainRules' `reduce(vcat/hcat)` pullbacks index
    # without unthunking (quadratic, JuliaDiff/ChainRules.jl#860)
    vs = [rand(10) for _ in 1:1600]
    g(vs) = gradient(vs -> sum(cat(vs...)), vs)
    g(vs)
    @test @allocated(g(vs)) < 20_000_000  # ~0.6 MB, versus ~200 MB when the thunk reaches the rule
  end
end

# https://github.com/FluxML/Zygote.jl/issues/1716
@testset "splatting a vector of numbers into vcat/hcat" begin
  for cat in (vcat, hcat), n in (3, 50)
    xs = randn(n)
    w = randn(size(cat(xs...)))
    @test gradient(xs -> sum(abs2, cat(xs...)), xs)[1] ≈ 2 .* xs
    @test gradient(xs -> sum(w .* cat(xs...)), xs)[1] ≈ vec(w)
    @test gradient(xs -> sum(abs2, cat(xs...)) + sum(xs), xs)[1] ≈ 2 .* xs .+ 1
    @test gradient(xs -> sum(abs2, cat(xs...)), view(xs, 2:n))[1] ≈ 2 .* xs[2:n]
    @test gradient(xs -> sum(abs2, cat(xs...)), 1:n)[1] ≈ 2 .* (1:n)
    @test gradient(xs -> sum(abs2, cat(xs...)), Real[xs...])[1] ≈ 2 .* xs
    @test gradient(xs -> real(sum(abs2, cat(xs...))), xs .+ im .* xs)[1] ≈ 2 .* (xs .+ im .* xs)
    @test Zygote.hessian(xs -> sum(abs2, cat(xs...)), xs) ≈ 2 * I(n)
    @test Zygote.jacobian(xs -> vec(cat(xs...)), xs)[1] ≈ I(n)
    @test cat(Zygote.pullback(xs -> cat(xs...), xs)[1]...) == cat(xs...)
  end

  # the pullback must not depend on the number of elements, which made the first gradient take
  # seconds for a hundred of them
  for cat in (vcat, hcat)
    pb(n) = typeof(Zygote._pullback(Zygote.Context(), Core._apply_iterate, iterate, cat, rand(n))[2])
    @test pb(3) == pb(4)
  end
end

# https://github.com/FluxML/Zygote.jl/issues/1717
@testset "cotangent of a splatted array" begin
  # it has the shape of the array, to be accumulated with the cotangents of the other uses
  for cat in (vcat, hcat)
    vs = [randn(3) for _ in 1:10]
    expected = 2 .* vs
    expected[1] .+= 2 .* vs[1]
    expected[end] .+= 2 .* vs[end]
    @test gradient(vs -> sum(abs2, cat(vs[1], vs..., vs[end])), vs)[1] ≈ expected
    @test gradient(vs -> sum(abs2, cat(vs[1], vs...)) + sum(vs[end]), vs)[1] ≈ 2 .* vs .+ [i == 1 ? 2vs[1] : i == 10 ? ones(3) : zeros(3) for i in 1:10]
    @test gradient(vs -> sum(abs2, cat(vs[1], vs..., vs[end])), Any[vs...])[1] ≈ expected

    xs = randn(50)
    expected = 2 .* xs
    expected[1] += 2xs[1]
    expected[end] += 2xs[end]
    @test gradient(xs -> sum(abs2, cat(xs[1], xs..., xs[end])), xs)[1] ≈ expected
    da, dxs, db = gradient((a, xs, b) -> sum(abs2, cat(a, xs..., b)), 1.0, xs, 2.0)
    @test (da, db) == (2.0, 4.0)
    @test dxs ≈ 2 .* xs
  end

  M = randn(3, 4)
  expected = 2 .* M
  expected[1] += 2M[1]
  @test gradient(M -> sum(abs2, vcat(M[1], M...)), M)[1] ≈ expected
  @test gradient(x -> x[] * +(x...), fill(2.0))[1] == fill(4.0)
  @test gradient(xs -> length(vcat(1.0, xs...)), Float64[])[1] === nothing

  # a tuple keeps a tuple cotangent, however long
  @test gradient(t -> t[1] * +(t...), (1.0, 2.0, 3.0))[1] === (7.0, 1.0, 1.0)
  t = Tuple(1.0:40.0)
  @test gradient(t -> t[1] * +(t...), t)[1] == (821.0, ntuple(_ -> 1.0, 39)...)
  @test gradient((a, t, b) -> a * +(t...) * b, 2.0, t, 3.0) == (3 * 820.0, ntuple(_ -> 6.0, 40), 2 * 820.0)

  # the cotangents of the elements go back to the right places
  @test Zygote.unapply((2, 1), Any[1, 2, 3]) == ((1, 2), (3,))
  @test Zygote.unapply((nothing, 2), (1, 2, 3)) == (1, (2, 3))
  @test Zygote.unapply((Zygote.SplatArray((Base.OneTo(2), Base.OneTo(2)), 4), nothing), Any[1, 2, 3, 4, 5]) == ([1 3; 2 4], 5)
  @test Zygote.unapply((Zygote.SplatArray((Base.OneTo(2),), 2), (nothing, nothing)), Tuple(1:50)) == ([1, 2], (3, 4))

  # the cotangents of numbers are the gradient as they are, with no copy, when all of them are used
  let dxs = Float32[1, 2, 3]
    @test Zygote._splat_cotangent(dxs, Float32) === dxs
    @test Zygote._splat_cotangent(dxs, Nothing) === dxs
    @test Zygote.unapply((Zygote.SplatArray((Base.OneTo(3),), 3, Float32),), Tuple(dxs))[1] == dxs
  end

  # https://github.com/FluxML/Zygote.jl/issues/1765 : elements that aren't used get zeros
  f1765(a, b, c) = a .* b
  p = [1.0, 2.0, 3.0]
  @test gradient(q -> f1765(q...), p)[1] isa Vector{Float64}
  @test gradient(q -> f1765(q...), p)[1] == [2.0, 1.0, 0.0] == gradient(q -> f1765(q[1], q[2], q[3]), p)[1]
  @test gradient(q -> Tuple(q)[2], p)[1] == [0.0, 1.0, 0.0]
  @test gradient(q -> f1765(sin.(q)...), p)[1] ≈ [cos(1)sin(2), sin(1)cos(2), 0.0]
  @test gradient(q -> f1765((q .+ 0)...), p)[1] == [2.0, 1.0, 0.0]
  @test gradient(q -> f1765(q...), reshape(p, 1, 3))[1] == [2.0 1.0 0.0]
  @test gradient(q -> f1765(q...), Float32[1, 2, 3])[1] == Float32[2, 1, 0]
  @test gradient(q -> f1765(q...), [1, 2, 3])[1] == [2, 1, 0]
  @test gradient(q -> 1.0 * length(tuple(q...)), p)[1] === nothing
  # a splatted slice whose cotangents are all thunks, through the pullback of `getindex`
  @test gradient(q -> f1765(q[1:2]..., 1.0), p)[1] == [2.0, 1.0, 0.0]
  @test p .- 0.1 .* gradient(q -> f1765(q...), p)[1] ≈ [0.8, 1.9, 3.0]
  # arrays of arrays keep `nothing` for an unused element
  vs = [[1.0], [2.0], [3.0]]
  @test gradient(vs -> sum(f1765(vs...)), vs)[1] == [[2.0], [1.0], nothing]
end

@testset "accumulation" begin
  # from https://github.com/FluxML/Zygote.jl/issues/905
  function net(x1)
    x2  = x1
    x3  = x1 + x2
    x4  = x1 + x2 + x3
    x5  = x1 + x2 + x3 + x4
    x6  = x1 + x2 + x3 + x4 + x5
    x7  = x1 + x2 + x3 + x4 + x5 + x6
    x8  = x1 + x2 + x3 + x4 + x5 + x6 + x7
    x9  = x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8
    x10 = x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9
  end
  loss(x) = sum(abs2, net(x))
  @test gradient(loss, ones(10,10))[1] == fill(131072, 10, 10)
  @test 150_000_000 > @allocated gradient(loss, ones(1000,1000))

  # https://github.com/FluxML/Zygote.jl/issues/1233
  function defensiveupdate(d, a)
    nd = deepcopy(d)
    nd[1] = d[1] * a
    return nd
  end
  d = Dict(i => ones(1) for i in 1:2)
  @test gradient(d) do d
    nd = defensiveupdate(d, 5)
    return sum(nd[1]) + sum(nd[2])
  end[1] == Dict(1 => Fill(5, 1), 2 => Fill(1, 1))

  # https://github.com/FluxML/Zygote.jl/issues/1113
  # deepcopy of a dict constructed *inside* the differentiated function used to
  # silently drop the gradient (the dict gradient is keyed by object identity).
  @test gradient(x -> deepcopy(Dict(:a => x))[:a], 2.0) == (1.0,)
  @test gradient(x -> (dc = deepcopy(Dict(:a => x, :b => 2x)); dc[:a] + 3 * dc[:b]), 2.0) == (7.0,)
end

@testset "in-place accumulation (#365)" begin
  function loopsum(x)
    s = zero(eltype(x))
    for i in eachindex(x)
      s += x[i]^2
    end
    s
  end
  x = rand(7)
  @test gradient(loopsum, x)[1] ≈ 2x
  @test gradient(loopsum, x)[1] isa Vector{Float64}
  @test gradient(loopsum, Float32[1, 2])[1] isa Vector{Float32}
  @test gradient(x -> [x[i]^2 for i in eachindex(x)] |> sum, x)[1] ≈ 2x
  @test gradient(x -> sum(map(i -> x[i] * x[end], 1:3)), [1.0, 2, 3, 4])[1] ≈ [4, 4, 4, 6]
  @test gradient(x -> sum((i -> x[i]).(1:length(x))), x)[1] ≈ ones(7)

  # each `x[i]` used to copy the whole cotangent of `x`
  y = rand(10_000)
  gradient(loopsum, y)
  @test @allocated(gradient(loopsum, y)) < 50_000_000
  f_map(x) = sum(map(i -> x[i]^2, eachindex(x)))
  gradient(f_map, y)
  @test @allocated(gradient(f_map, y)) < 50_000_000

  # the buffer's element type is widened when needed
  z = [1.0 + 2im, 3.0 - im, 2im, 1 + 0im]
  f_complex(z) = (s = 0.0; for i in 1:2; s += real(z[i]); end; for i in 3:4; s += abs2(z[i]); end; s)
  @test gradient(f_complex, z)[1] ≈ [1, 1, 2z[3], 2z[4]]
  @test gradient(x -> sum(x) + (s = 0.0; for i in 1:3; s += x[i] / 2; end; s), [1, 2, 3])[1] ≈ [1.5, 1.5, 1.5]

  # cotangents which are referenced elsewhere are not mutated
  f_alias(x) = (a = x .* 1; b = a + a; s = 0.0; for i in eachindex(a); s += a[i] * i; end; sum(b) + s)
  @test gradient(f_alias, x)[1] ≈ 2 .+ (1:7)
  f_loop(x) = (s = x; for i in 1:3; s = s + x; end; s)
  Δ = ones(7)
  @test pullback(f_loop, x)[2](Δ)[1] ≈ fill(4, 7)
  @test Δ == ones(7)
  f_branch(x) = (s = 0.0; for i in eachindex(x); s += isodd(i) ? x[i] : 2x[i]; end; s)
  @test gradient(f_branch, x)[1] ≈ [isodd(i) ? 1 : 2 for i in 1:7]

  # closures, struct fields, slices, implicit parameters
  f_closure(x) = (g = i -> x[i]^2; s = 0.0; for i in eachindex(x); s += g(i); end; s)
  @test gradient(f_closure, x)[1] ≈ 2x
  m = (W = [1.0 2; 3 4], b = [1.0, 2])
  @test gradient(m -> (s = 0.0; for i in eachindex(m.W); s += m.W[i] * m.b[1]; end; s), m)[1] == (W = fill(1.0, 2, 2), b = [10.0, 0])
  X = [1.0 2 3; 4 5 6]
  @test gradient(X -> (s = 0.0; for j in axes(X, 2); s += sum(X[:, j]) * X[1, j]; end; s), X)[1] == [6 9 12; 1 2 3]
  W = rand(5)
  gs = @test_deprecated gradient(() -> loopsum(W) + sum(W), Params([W]))
  @test gs[W] ≈ 2W .+ 1
  @test Zygote.hessian(loopsum, x) ≈ 2I
end

@testset "tricky broadcasting" begin
  @test gradient(x -> sum(x .+ ones(2,2)), (1,2)) == ((2,2),)
  @test gradient(x -> sum(x .+ ones(2,2)), (1,)) == ((4,),)
  @test gradient(x -> sum(x .+ ones(2,1)), (1,2)) == ((1,1),)

  # https://github.com/FluxML/Zygote.jl/issues/975
  gt = gradient((x,p) -> prod(x .^ p), [3,4], (1,2))
  gv = gradient((x,p) -> prod(x .^ p), [3,4], [1,2])
  @test gt[1] == gv[1]
  @test collect(gt[2]) ≈ gv[2]

  # https://github.com/FluxML/Zygote.jl/issues/1755 : a tuple written inline, or inside another
  # broadcast, goes through ChainRules' lazy rules
  x, t, tv = [1.0, 2.0], (0.5, 0.25), [0.5, 0.25]
  @test gradient(x -> sum(x .* (3.0, 4.0)), x) == ([3.0, 4.0],)
  @test gradient(x -> sum(abs2, x .- (3.0, 4.0)), x) == ([-4.0, -4.0],)
  @test gradient(x -> sum((1.0, 2.0) .* x), x) == ([1.0, 2.0],)
  @test gradient(x -> sum(abs2, x .* (3.0, 4.0) .+ 1), x) == ([24.0, 72.0],)
  @test gradient(x -> sum(exp.(x .+ t)), x)[1] ≈ exp.(x .+ tv)
  @test gradient(x -> sum((x .- t) ./ [2.0, 4.0]), x)[1] ≈ [0.5, 0.25]
  @test gradient(x -> sum(tanh.(x .* t)), x)[1] ≈ tv .* (1 .- tanh.(x .* tv) .^ 2)
  # the inner broadcast is smaller than the outer one
  @test gradient(x -> sum(sin.(x .* t) .* [1 2 3]), x)[1] ≈ 6 .* tv .* cos.(x .* tv)
  gx, gt = gradient((x, t) -> sum(exp.(x .+ t) ./ (2.0, 4.0)), x, t)
  @test gx ≈ exp.(x .+ tv) ./ [2.0, 4.0]
  @test gt isa Tuple && collect(gt) ≈ gx

  # closure captures y -- can't use ForwardDiff
  @test gradient((x,y) -> sum((z->z^2+y[1]).(x)), [1,2,3], [4,5]) == ([2, 4, 6], [3, 0])
  @test gradient((x,y) -> sum((z->z^2+y[1]), x), [1,2,3], [4,5]) == ([2, 4, 6], [3, 0])
  @test gradient((x,y) -> sum(map((z->z^2+y[1]), x)), [1,2,3], [4,5]) == ([2, 4, 6], [3, 0])
  @test gradient((x,y) -> mapreduce((z->z^2+y[1]), +, x), [1,2,3], [4,5]) == ([2, 4, 6], [3, 0])

  # type unstable
  @test gradient(xs -> sum((x -> x<2 ? false : x^2).(xs)), [1,2,3])[1][2:3] == [4, 6]
  @test gradient(xs -> sum((x -> x<2 ? false : x^2), xs), [1,2,3])[1][2:3] == [4, 6]
  @test gradient(xs -> sum(map((x -> x<2 ? false : x^2), xs)), [1,2,3])[1][2:3] == [4, 6]
  @test gradient(xs -> mapreduce((x -> x<2 ? false : x^2), +, xs), [1,2,3])[1][2:3] == [4, 6]

  # with Ref, Val, Symbol
  @test gradient(x -> sum(x .+ Ref(x[1])), [1,2,3]) == ([4,1,1],)
  @test gradient(x -> sum(x .+ (x[1],)), [1,2,3]) == ([4,1,1],)
  @test gradient(x -> sum((first∘tuple).(x, :ignore)), [1,2,3]) == ([1,1,1],)
  @test gradient(x -> sum((first∘tuple).(x, Symbol)), [1,2,3]) == ([1,1,1],)
  _f(x,::Val{y}=Val(2)) where {y} = x/y
  @test gradient(x -> sum(_f.(x, Val(2))), [1,2,3]) == ([0.5, 0.5, 0.5],)
  @test gradient(x -> sum(_f.(x)), [1,2,3]) == ([0.5, 0.5, 0.5],)
  @test gradient(x -> sum(map(_f, x)), [1,2,3]) == ([0.5, 0.5, 0.5],)

  # with Bool
  @test gradient(x -> sum(1 .- (x .> 0)), randn(5)) == (nothing,)
  @test gradient(x -> sum((y->1-y).(x .> 0)), randn(5)) == (nothing,)
  @test gradient(x -> sum(x .- (x .> 0)), randn(5)) == ([1,1,1,1,1],)

  @test gradient(x -> sum(x ./ [1,2,4]), [1,2,pi]) == ([1.0, 0.5, 0.25],)
  @test gradient(x -> sum(map(/, x, [1,2,4])), [1,2,pi]) == ([1.0, 0.5, 0.25],)

  # negative powers
  @test gradient((x,p) -> sum(x .^ p), [1.0,2.0,4.0], [1,-1,2])[1] ≈ [1.0, -0.25, 8.0]
  @test gradient((x,p) -> sum(x .^ p), [1.0,2.0,4.0], -1)[1] ≈ [-1.0, -0.25, -0.0625]
  @test gradient((x,p) -> sum(z -> z^p, x), [1.0,2.0,4.0], -1)[1] ≈ [-1.0, -0.25, -0.0625]
  @test gradient((x,p) -> mapreduce(z -> z^p, +, x), [1.0,2.0,4.0], -1)[1] ≈ [-1.0, -0.25, -0.0625]

  # second order
  @test gradient(x -> sum(gradient(y -> sum(y.^2), x)[1]), [1, 2])[1] ≈ [2, 2]
  @test gradient(x -> sum(gradient(y -> sum(sin.(y)), x)[1]), [1, 2])[1] ≈ [-0.8414709848078965, -0.9092974268256817]
  @test gradient(x -> sum(abs, gradient(y -> sum(log.(2 .* exp.(y)) .^ 2), x)[1]), [1, 2])[1] ≈ [2,2]

  # getproperty, Tangents, etc
  @test gradient(xs -> sum((x->x.im^2).(xs)), [1+2im,3])[1] == [4im, 0]
  @test gradient(xs -> sum((x->x.im^2), xs), [1+2im,3])[1] == [4im, 0]
  @test gradient(xs -> sum(map(x->x.im^2, xs)), [1+2im,3])[1] == [4im, 0]
  @test gradient(xs -> mapreduce(x->x.im^2, +, xs), [1+2im,3])[1] == [4im, 0]
end

@testset "broadcast fallbacks" begin
  # https://github.com/FluxML/Zygote.jl/issues/1359
  struct MyFloat64 <: Number
    n::Float64
  end

  Base.exp(f::MyFloat64) = MyFloat64(exp(f.n))
  Base.conj(f::MyFloat64) = MyFloat64(conj(f.n))
  Base.:*(x::MyFloat64, y::MyFloat64) = MyFloat64(x.n * y.n)

  x = MyFloat64[1., 2., 3.]
  result, pb = @inferred Zygote.pullback(Base.broadcasted, Base.Broadcast.DefaultArrayStyle{1}(), exp, x)
  @inferred pb(MyFloat64[1., 1., 1.])
end

@testset "inferred gradients of broadcasts with several arguments" begin  # 1825
  f(x, y) = x * y + 1
  x, y, z, m = [1f0, 2f0], [3f0, 4f0], ComplexF32[1im, 2], [true, false]
  @test @inferred(gradient((x, y) -> sum(f.(x, y)), x, y)) == (y, x)
  @test @inferred(gradient((x, y) -> sum(f.(x, y)), x, 3f0)) == ([3, 3], 3)
  @test @inferred(gradient((x, y) -> sum(muladd.(x, y, 0f0)), x, y)) == (y, x)
  @test @inferred(gradient((x, z) -> sum(abs2, f.(x, z)), x, z)) == ([2, 20], [2 + 2im, 20])
  # A `Bool` argument has no gradient, and shouldn't make the others' a `Union` with `Nothing`.
  @test @inferred(gradient((m, x) -> sum(ifelse.(m, x, 0f0)), m, x)) == (nothing, [1, 0])
end

@testset "lazy cotangents of scalar broadcast operands" begin
  # https://github.com/FluxML/Zygote.jl/issues/1694
  x = [0.5, -2.0, 3.0]
  h = let c = 1.0; (x, s) -> x * s + c; end
  for (f, ds) in [((x, s) -> x .+ s, 3.0), ((x, s) -> s .- x, 3.0), ((x, s) -> x .- s, -3.0),
                  ((x, s) -> x .* s .* x, sum(abs2, x)), ((x, s) -> s ./ x, sum(inv, x)),
                  ((x, s) -> max.(x, s), 1.0),
                  # third and later arguments, and the generic path (#1720)
                  ((x, s) -> clamp.(x, -1.0, s), 2.0), ((x, s) -> muladd.(x, 2.0, s), 3.0),
                  ((x, s) -> ifelse.(x .> 0, x, s), 1.0), ((x, s) -> h.(x, s), sum(x))]
    _, back = Zygote._pullback(Zygote.Context(), f, x, 0.25)
    dxs = back(ones(3))
    @test dxs[3] isa Zygote.AbstractThunk
    @test Zygote.unthunk(dxs[3]) ≈ ds
    @test gradient((x, s) -> sum(f(x, s)), x, 0.25)[2] ≈ ds
  end

  # nested AD evaluates them eagerly
  @test gradient(a -> gradient(b -> sum(b .* a .+ 1), 2.0)[1], 3.0) == (1.0,)
  @test gradient(a -> sum(gradient(b -> sum(abs2, b .+ a), x)[1]), 0.5) == (6.0,)
end

@testset "lazy cotangents of array broadcast operands" begin
  # https://github.com/FluxML/Zygote.jl/issues/1722
  pending(dx::Zygote.Thunk{<:Zygote.Deferred}) = dx.f.f !== nothing
  pending(dx::Zygote.Thunk{<:Zygote.DeferredSlot}) = dx.f.d.f !== nothing
  ŷ, t = [0.2, 0.6, 0.9], [0.0, 1.0, 1.0]
  dbce = log.(1 .- ŷ) .- log.(ŷ)

  # Data cotangents stay deferred through repeated broadcasts (#1815).
  for (f, dt) in [((ŷ, t) -> sum(abs2.(ŷ .- t)), 2 .* (t .- ŷ)),
                  ((ŷ, t) -> sum(ŷ ./ (t .+ 1)), .-ŷ ./ (t .+ 1) .^ 2),
                  ((ŷ, t) -> sum(ŷ .* max.(t, 0.5)), ŷ .* (t .> 0.5)),
                  ((ŷ, t) -> sum(@. -t * log(ŷ) - (1 - t) * log(1 - ŷ)), dbce),
                  ((ŷ, t) -> sum(@. -Zygote.xlogy(t, ŷ) - Zygote.xlogy(1 - t, 1 - ŷ)), dbce),
                  ((ŷ, t) -> sum(@. ŷ * t + sin(t) * cos(t)), ŷ .+ cos.(2 .* t))]
    dxs = Zygote._pullback(Zygote.Context(), f, ŷ, t)[2](1.0)
    @test pending(dxs[3])
    @test Zygote.unthunk(dxs[3]) ≈ dt
    @test Zygote.unthunk(dxs[3]) === Zygote.unthunk(dxs[3])
    @test gradient(f, ŷ, t)[2] ≈ dt
  end

  # a reduction is computed at once, as its thunk would keep the larger cotangent alive
  b = [1.0 2.0]
  dxs = Zygote._pullback(Zygote.Context(), (ŷ, b) -> sum(ŷ .* b), ŷ, b)[2](1.0)
  @test !pending(dxs[3])
  @test Zygote.unthunk(dxs[3]) ≈ fill(sum(ŷ), 1, 2)

  # nested AD evaluates them eagerly
  @test gradient(w -> sum(gradient(ŷ -> sum(abs2.(ŷ .- t) .* w), ŷ)[1]), ones(3))[1] ≈ 2 .* (ŷ .- t)

  # not a thunk of `nothing`, which would reach `@adjoint` pullbacks in nested AD (#1779)
  x, mask = [0.5, -2.0, 3.0], [true, false, true]
  @test Zygote._pullback(Zygote.Context(), (x, m) -> sum(x .* m), x, mask)[2](1.0)[3] === nothing
  for f in [y -> sum(abs2, y .* mask), y -> sum(abs2, y .* (y .> 0)), y -> sum(abs2, real.(y .* mask))]
    @test gradient(x -> sum(abs2, gradient(f, x)[1]), x)[1] ≈ 8 .* mask .* x
  end
end

@testset "nested broadcast trees" begin
  # https://github.com/FluxML/Zygote.jl/issues/1695
  calls(ir, f) = count(((_, st),) -> Zygote.iscall(st.expr, Zygote, f), ir)
  zir(f, args...) = Zygote.instrument_broadcasts!(Zygote.instrument(IR(typeof(f), map(typeof, args)...)))
  gelu(x) = @. 0.5 * x * (1 + tanh(0.79788456 * (x + 0.044715 * x^3)))
  ir = zir(gelu, rand(3))
  @test calls(ir, :zmaterialize) == 1 && calls(ir, :zbroadcasted) == 7
  @test calls(zir(x -> tanh.(x), rand(3)), :zmaterialize) == 0
  @test calls(zir(x -> (y = tanh.(x); y .* x), rand(3)), :zmaterialize) == 0

  # a node used outside the tree, or twice, stays as it is
  ir = IR(); x = argument!(ir)
  a = push!(ir, xcall(Base, :broadcasted, tanh, x))
  b = push!(ir, xcall(Base, :broadcasted, +, a, x))
  return!(ir, push!(ir, xcall(Base, :sum, b)))
  @test calls(Zygote.instrument_broadcasts!(ir), :zbroadcasted) == 0
  ir = IR(); x = argument!(ir)
  a = push!(ir, xcall(Base, :broadcasted, tanh, x))
  b = push!(ir, xcall(Base, :broadcasted, +, a, a))
  return!(ir, push!(ir, xcall(Base, :materialize, b)))
  @test calls(Zygote.instrument_broadcasts!(ir), :zmaterialize) == 0

  # without GPU arrays, each node keeps its own rule, also in nested AD
  x = [0.5, -0.3]
  @test Zygote.hessian(x -> sum(@. tanh(x) * x), x) ≈ Zygote.hessian(x -> (t = tanh.(x); sum(t .* x)), x)
  @test gradient(x -> sum(gradient(x -> sum(@. tanh(x) * x), x)[1]), x)[1] ≈
        gradient(x -> sum(gradient(x -> (t = tanh.(x); sum(t .* x)), x)[1]), x)[1]
  W, v = randn(3, 3), randn(3)
  gs = @test_deprecated gradient(() -> sum(@. tanh(W * 2 + v)), Params([W, v]))
  gr = @test_deprecated gradient(() -> (t = W .* 2; t = t .+ v; sum(tanh.(t))), Params([W, v]))
  @test gs[W] ≈ gr[W]
  @test gs[v] ≈ gr[v]
end

@testset "Dict" begin
  # issue #717
  @test gradient(x -> (() -> x[:y])(), Dict(:y => 0.4)) == (Dict(:y => 1.0),)

  ntd = (; data = Dict("x" => rand(2)))
  @test gradient(x -> sum(x.data["x"]), ntd)[1] == (; data = Dict("x" => ones(2)))

  # issue #760
  function f760(x)
    d = Dict()
    for i in 1:4
        push!(d, i=>i^x)
    end
    sum(values(d))
  end
  @test gradient(f760, 3)[1] ≈ 123.93054835019153
end

@testset "withgradient" begin
  @test withgradient([1,2,4]) do x
    z = 1 ./ x
    sum(z), z
  end == (val = (1.75, [1.0, 0.5, 0.25]), grad = ([-1.0, -0.25, -0.0625],))

  @test withgradient(3.0, 4.0) do x, y
    (div = x/y, mul = x*y)
  end == (val = (div = 0.75, mul = 12.0), grad = (0.25, -0.1875))

  f3(x) = sum(sin, x), sum(cos, x), sum(tan, x)
  g1 = gradient(first∘f3, [1,2,3.0])
  y2, g2 = withgradient(first∘f3, [1,2,3.0])
  y3, g3 = withgradient(f3, [1,2,3.0])
  @test g1[1] ≈ g2[1] ≈ g3[1]
end

@testset "isdefined" begin
  # `@isdefined` on a conditionally-defined local (a slot in the lowered IR) used to
  # be mishandled: IRTools' SSA conversion substitutes the slot's value into the
  # `isdefined` node, which both segfaults Julia 1.12 codegen (FluxML/Zygote.jl#1662)
  # and reports "defined" even on the undefined path. Both branches must work.
  function maybe(x)
    local y
    x > 0 && (y = 3x)
    @isdefined(y) ? y * 2 : 42 * x
  end
  @test gradient(maybe, 2.0)[1] == 6.0    # y defined  -> d(6x)/dx
  @test gradient(maybe, -1.0)[1] == 42.0  # y undefined -> d(42x)/dx
end

@testset "logging macros" begin
  # A logging macro expands to branch-heavy, side-effecting code with `isdefined`
  # assertions. Differentiating a function containing one used to segfault on Julia
  # 1.12 (FluxML/Zygote.jl#1662). Logging should be transparent to AD.
  Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
    warn_branch(x) = x > 0 ? x * 2 : (@warn "neg"; x)
    @test gradient(warn_branch, 1.0f0)[1] == 2.0f0   # branch not taken (issue MWE)
    @test gradient(warn_branch, -1.0f0)[1] == 1.0f0  # branch taken: warn executed

    info_branch(x) = x > 0 ? x * 2 : (@info "neg"; x)
    @test gradient(info_branch, -1.0f0)[1] == 1.0f0

    @test gradient(x -> (@warn "always"; x^2), 3.0f0)[1] == 6.0f0
    # a logging keyword argument that depends on the differentiated variable
    @test gradient(x -> (@info "msg" foo=x; x^2), 2.0f0)[1] == 4.0f0
  end
end
