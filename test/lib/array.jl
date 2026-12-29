using SparseArrays: sparse
using JLArrays: JLArray
using FillArrays: Fill
# issue 897

test_rrule(ZygoteRuleConfig(), x->sum(sin, Diagonal(x)), ones(2); rrule_f=rrule_via_ad, check_inferred=false)
test_rrule(ZygoteRuleConfig(), x->sum(sin, Diagonal(x)), rand(3); rrule_f=rrule_via_ad, check_inferred=false)

@testset "adjoints of Iterators.product" begin
    y, back = _pullback(Iterators.product, 1:5, 1:3, 1:2)
    @test back(collect(y)) == (nothing, [6.0, 12.0, 18.0, 24.0, 30.0], [10.0, 20.0, 30.0], [15.0, 30.0])
    @test back([(nothing, j, k) for i in 1:5, j in 1:3, k in 1:2]) == (nothing, nothing, [10.0, 20.0, 30.0], [15.0, 30.0])
    @test back([(i, nothing, k) for i in 1:5, j in 1:3, k in 1:2]) == (nothing, [6.0, 12.0, 18.0, 24.0, 30.0], nothing, [15.0, 30.0])
    @test back([(i, j, nothing) for i in 1:5, j in 1:3, k in 1:2]) == (nothing, [6.0, 12.0, 18.0, 24.0, 30.0], [10.0, 20.0, 30.0], nothing)

    # This was wrong before https://github.com/FluxML/Zygote.jl/pull/1170
    @test gradient(x -> sum([y[2] * y[3] for y in Iterators.product(x, x, x, x)]), [1,2,3,4])[1] ≈ [320, 320, 320, 320]
    @test gradient(x -> sum(y[2] * y[3] for y in Iterators.product(x, x, x, x)), [1,2,3,4])[1] ≈ [320, 320, 320, 320]

    # Numbers failed before https://github.com/FluxML/Zygote.jl/pull/1489
    for p in (1.0, fill(1.0), [1.0])
        @test gradient(p -> sum([x*q for q in p, x in 1:3]), p) == (6p,)
        @test gradient(p -> sum(x*q for (q, x) in Iterators.product(p, 1:3)), p) == (6p,)
    end

    # inference would also fail before #1489
    y, back = _pullback(Iterators.product, 1:5, fill(1))
    @test @inferred back(collect(y)) == (nothing, [1.0, 2.0, 3.0, 4.0, 5.0], fill(5.0))
end

@testset "adjoints of Iterators.zip" begin
    y, back = _pullback(Iterators.zip, 1:5, 1:3, 1:2)
    @test back(collect(y)) == (nothing, [1.0, 2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0])
    @test back([(nothing, j, k) for (i,j,k) in zip(1:5, 1:3, 1:2)]) == (nothing, nothing, [1.0, 2.0, 0.0], [1.0, 2.0])
    @test back([(i, nothing, k) for (i,j,k) in zip(1:5, 1:3, 1:2)]) == (nothing, [1.0, 2.0, 0.0, 0.0, 0.0], nothing, [1.0, 2.0])
    @test back([(i, j, nothing) for (i,j,k) in zip(1:5, 1:3, 1:2)]) == (nothing, [1.0, 2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0], nothing)


    @test gradient(x -> sum([y[2] * y[3] for y in Iterators.zip(x, x, x, x)]), [1,2,3,4])[1] ≈ [2, 4, 6, 8]
    @test gradient(x -> sum(y[2] * y[3] for y in Iterators.zip(x, x, x, x)), [1,2,3,4])[1] ≈ [2, 4, 6, 8]

    for p in (1.0, fill(1.0), [1.0])
        @test gradient(p_ -> sum(map(prod, Iterators.zip(p_, p))), p) == (p,)
        @test gradient(p_ -> sum(x*q for (q, x) in Iterators.zip(p_, p)), p) == (p,)
    end

    y, back = _pullback(Iterators.zip, 1:5, fill(1))
    @test @inferred back(collect(y)) == (nothing, [1.0, 0.0, 0.0, 0.0, 0.0], fill(1.0))

    # Named tuples have no axes, and their gradient is a named tuple (#1161)
    ztest(a, b, c) = sum(map(sum, zip((; a, b, c), (; a, b, c))))
    @test gradient(ztest, 1.0, 2.0, 3.0) == (2.0, 2.0, 2.0)
    @test gradient((a, b) -> sum([x * y for (x, y) in zip((; a, b), [3.0, 4.0])]), 1.0, 2.0) == (3.0, 4.0)
    @test gradient(nt -> sum(map(prod, zip(nt, [3.0, 4.0]))), (a=1.0, b=2.0)) == ((a=3.0, b=4.0),)
    y, back = _pullback(Iterators.zip, (a=1.0, b=2.0, c=3.0), [5.0, 6.0])
    @test back(collect(y)) == (nothing, (a=1.0, b=2.0, c=nothing), [5.0, 6.0])
    # A closure that is not a singleton goes through ∇map, which needs the same restore
    @test gradient(nt -> (c = Ref(0.0); sum([x * (c[] += 1) for x in nt])), (a=1.0, b=2.0, c=3.0)) == ((a=1.0, b=2.0, c=3.0),)
    # With vector seeds, a singleton and a capturing comprehension give cotangents of the same type
    two(t) = (c = 2.0; ([x^2 for x in t], [x * c for x in t]))
    @test _pullback(two, (a=1.0, b=2.0, c=3.0))[2]((ones(3), ones(3))) == (nothing, (a=4.0, b=6.0, c=8.0))
    @test _pullback(two, (1.0, 2.0, 3.0))[2]((ones(3), ones(3))) == (nothing, (4.0, 6.0, 8.0))
end

@testset "adjoints of Iterators.take" begin
    y, back = _pullback(Iterators.take, 1:5, 3)
    @test back(collect(y)) == (nothing, [1.0, 2.0, 3.0, 0.0, 0.0], nothing)
    @test back([nothing for i in 1:3]) === nothing

    @test gradient(x -> sum([2y for y in Iterators.take(x, 4)]), [1,2,3,4])[1] ≈ [2, 2, 2, 2]
    @test gradient(x -> sum(2y for y in Iterators.take(x, 4)), [1,2,3,4])[1] ≈ [2, 2, 2, 2]

    for p in (1.0, fill(1.0), [1.0])
        @test gradient(p_ -> sum(map(prod, Iterators.take(p_, 1))), p) == (p,)
        @test gradient(p_ -> sum(x for x in Iterators.take(p_, 1)), p) == (p,)
    end

    @test gradient(nt -> sum(collect(Iterators.take(nt, 2))), (a=1.0, b=2.0, c=3.0)) == ((a=1.0, b=1.0, c=nothing),)

    y, back = _pullback(Iterators.take, ones(2, 2), 3)
    @test @inferred back(collect(y)) == (nothing, [1.0 1.0; 1.0 0.0], nothing)
end

@testset "collect" begin
    @testset "nested generators (#1808)" begin
        x = [1.0, 2.0, 3.0]
        f(x, a) = sum(map(t -> a * abs2(t), (x[i] for i in eachindex(x))))
        @test gradient(f, x, 2.0) == (4x, 14.0)
        @test gradient(x -> sum([abs2(t) for t in (x[i] for i in 1:3)]), x) == (2x,)

        y, back = pullback(xs -> map(abs2, (t for t in xs)), Tuple(x))
        @test y == x .^ 2
        @test back(ones(3)) == (Tuple(2x),)
        @test back(nothing) == (nothing,)
        @test gradient(x -> sum(map(abs2, (t for t in x'))), x) == (2x,)

        # A generator and the function mapped over it run alternately.
        function interleaved(x)
            n = Ref(0)
            scale(t) = (n[] += 1; n[] * t)
            sum(map(scale, (scale(t) for t in x)))
        end
        @test gradient(interleaved, x) == ([2.0, 12.0, 30.0],)

        squares(x) = (t^2 for t in x)
        @testset "$name" for (name, f, dx) in [
            ("filter", x -> sum([t for t in squares(x) if t > 1]), [0, 4, 6]),
            ("map", x -> sum(map(*, squares(x), x)), 3 .* x .^ 2),
            ("enumerate", x -> sum([i * t for (i, t) in enumerate(squares(x))]), [2, 8, 18]),
            ("take", x -> sum(collect(Iterators.take(squares(x), 2))), [2, 4, 0]),
            ("product", x -> sum([a * b for a in squares(x), b in (2t for t in x)]), 24x .+ 28),
            ("splat", x -> foldl(*, (x[1], squares(x)...)), [108, 36, 24]),
        ]
            @test gradient(f, x) == (dx,)
        end
    end

    @testset "iterators that `map` treats differently" begin
        d, nt = Dict(:a => 1.0, :b => 2.0), (a=1.0, b=2.0)
        scaled(x, itr) = sum([x * t for t in itr])
        for itr in (Set([1.0, 2.0]), values(d), (d[k] for k in keys(d)), (t for t in Set([1.0, 2.0])),
                    (last(p) for p in pairs(nt)), (last(p) for p in IdDict(d)), (c - '`' for c in "ab"),
                    [1.0 2.0], [1.0, 2.0]', (t for t in 3.0), sparse([1.0, 0.0, 2.0]))
            @test gradient(scaled, 2.0, itr)[1] == 3.0
        end
        @test gradient(x -> sum([2t^2 for t in x']), [1.0, 2.0, 3.0]) == ([4.0, 8.0, 12.0],)
        @test gradient(d -> sum([d[k]^2 for k in keys(d)]), d) == (Dict(:a => 2.0, :b => 4.0),)
        @test gradient(nt -> sum([last(p)^2 for p in pairs(nt)]), nt) == ((a=2.0, b=4.0),)
    end

    @testset "Dict" begin
        d = Dict(1 => 5, 2 => 6)
        k = 2
        i = findfirst(p -> p[1] == k, collect(d))
        g = gradient(d -> collect(d)[i][2], d)[1]
        @test g isa Dict{Int64, <:Union{Nothing, Int64}}
        @test g[k] == 1

        g = gradient(d -> sum(v^2 for (_,v) in collect(d)), d)[1]
        @test g isa Dict{Int,Int}
        @test g == Dict(1 => 10, 2 => 12)
    end

    @testset "NamedTuple" begin
        t = (a=1, b=2)
        g = gradient(d -> sum(x^2 for x in collect(d)), t)[1]
        @test g === (a = 2.0, b = 4.0)
    end

    @testset "Tuple" begin
        t = (1, 2)
        g = gradient(d -> sum(x^2 for x in collect(d)), t)[1]
        @test g === (2.0, 4.0)
    end

    @testset "Iterators.ProductIterator" begin
        p = Iterators.product(1:3, 1:2)
        g = gradient(p -> sum(prod, collect(p)), p)[1]
        @test g == (iterators=(3ones(3), 6ones(2)),)

        @test gradient(x -> sum(broadcast(prod, Iterators.product(x,x))), ones(4)) == (2*4ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.product(x .^ 2, x))), ones(4)) == (3*4ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.product(x, x .^ 2))), ones(4)) == (3*4ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.product(x .^ 2, x .^ 2))), ones(4)) == (4*4ones(4),)
    end

    @testset "Iterators.Zip" begin
        z = Iterators.zip(1:3, 1:2)
        g = gradient(z -> sum(prod, collect(z)), z)[1]
        @test g == (is=([1.0, 2.0, 0.0], [1.0, 2.0]),)

        @test gradient(x -> sum(broadcast(prod, Iterators.zip(x,x))), ones(4)) == (2ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.zip(x.^2,x))), ones(4)) == (3ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.zip(x,x.^2))), ones(4)) == (3ones(4),)
        @test gradient(x -> sum(broadcast(prod, Iterators.zip(x.^2,x.^2))), ones(4)) == (4ones(4),)
    end


    @testset "Iterators.Take" begin
        z = Iterators.take(1:3, 2)
        g = gradient(z -> sum(collect(z)), z)[1]
        @test g == (xs=[1.0, 1.0, 0.0], n=nothing)

        @test gradient(x -> sum(broadcast(prod, Iterators.take(x,2))), ones(4)) == ([1.0,1.0,0.0,0.0],)
        @test gradient(x -> sum(broadcast(prod, Iterators.take(x.^2,2))), ones(4)) == (2*[1.0,1.0,0.0,0.0],)
    end
end

@testset "conditional generators over zip and enumerate (#1798)" begin
    x = [1.0, -2.0, 3.0]
    w = [0.5, 0.25, 2.0]

    gx, gw = gradient((x, w) -> sum(a * b for (a, b) in zip(x, w) if a > 0), x, w)
    @test gx isa Vector{Float64}
    @test gx == [0.5, 0.0, 2.0]
    @test gw isa Vector{Float64}
    @test gw == [1.0, 0.0, 3.0]

    ge = gradient(x -> sum(v for (i, v) in enumerate(x) if i != 2), x)[1]
    @test ge isa Vector{Float64}
    @test ge == [1.0, 0.0, 1.0]

    gp = gradient(x -> collect(zip(x, w))[2][1], x)[1]
    @test gp isa Vector{Float64}
    @test gp == [0.0, 1.0, 0.0]

    # the gradient can be used in arithmetic, e.g. a descent step
    @test w .- 0.1 .* gw ≈ [0.4, 0.25, 1.7]

    # integer inputs get a float gradient, like other numeric arrays
    @test gradient(x -> sum(a * b for (a, b) in zip(x, w) if a > 0), [1, -2, 3])[1] == [0.5, 0.0, 2.0]

    # arrays of arrays keep `nothing` for the unused elements
    vs = [[1.0, 2.0], [3.0, 4.0]]
    gv = gradient(vs -> sum(sum(v) for (i, v) in enumerate(vs) if i == 1), vs)[1]
    @test gv[1] == [1.0, 1.0]
    @test gv[2] === nothing

    # an argument none of whose elements is used still gets `nothing`
    @test gradient((x, w) -> sum(a for (a, b) in zip(x, w)), x, w)[2] === nothing
end

# https://github.com/FluxML/Zygote.jl/issues/1809
@testset "for loops over enumerate" begin
  function index_times_square(x)
    s = 0.0
    for (i, v) in enumerate(x)
      s += i * v^2
    end
    s
  end
  function square(x)
    s = 0.0
    for (_, v) in enumerate(x)
      s += v^2
    end
    s
  end
  x = [2.0, 3.0, 4.0]
  @test gradient(index_times_square, x)[1] == [4.0, 12.0, 24.0]
  @test gradient(square, x)[1] == [4.0, 6.0, 8.0]

  # the iterator cotangent is a NamedTuple with or without the `from` field of Julia 1.15
  _, back = Zygote.pullback(enumerate, x)
  @test back((itr = [1.0, 2.0, 3.0],)) == ([1.0, 2.0, 3.0],)
  @test back((itr = [1.0, 2.0, 3.0], from = nothing)) == ([1.0, 2.0, 3.0],)

  if VERSION >= v"1.15-"
    function from_zero(x)
      s = 0.0
      for (i, v) in enumerate(x; from = 0)
        s += i * v^2
      end
      s
    end
    @test gradient(from_zero, x)[1] == [0.0, 6.0, 16.0]
    @test gradient(x -> sum(i * v for (i, v) in enumerate(x; from = 0)), x)[1] == [0.0, 1.0, 2.0]
  end
end

@testset "dictionary comprehension" begin
    d = Dict(1 => 5, 2 => 6)
    g = gradient(d -> sum([v^2 for (_,v) in d]), d)[1]
    @test g isa Dict{Int, Float64}
    @test g == Dict(1 => 10.0, 2 => 12.0)

    w = randn(5)
    function f_generator(w)
        d = Dict{Int, Float64}(i => v for (i,v) in enumerate(w))
        sum(v for (_, v) in d)
    end
    @test gradient(f_generator, w)[1] == ones(5)

    function f_comprehension(w)
        d = Dict{Int, Float64}(i => v for (i,v) in enumerate(w))
        sum(v for (_, v) in d)
    end
    @test gradient(f_comprehension, w)[1] == ones(5)

    w = [randn(5); NaN]
    function f_generator_conditional(w)
        d = Dict{Int, Float64}(i => v for (i,v) in enumerate(w) if !isnan(v))
        sum(v for (_, v) in d)
    end
    @test gradient(f_generator_conditional, w)[1] == [ones(5); 0.0]

    function f_comprehension_conditional(w)
        d = Dict{Int, Float64}(i => v for (i,v) in enumerate(w) if !isnan(v))
        sum(v for (_, v) in d)
    end
    @test gradient(f_comprehension_conditional, w)[1] == [ones(5); 0.0]
end

@testset "_reverse" begin
    m = [1 2 3; 4 5 6; 7 8 9]
    @testset "$wrapper" for wrapper in [
        Hermitian, Symmetric, LowerTriangular, UpperTriangular,
        UnitLowerTriangular, UnitUpperTriangular,
    ]
        M = wrapper(m)
        @test collect(_reverse(M)) == _reverse(collect(M))
    end
end

@testset "rrule for `map`" begin
    @testset "MWE from #1393" begin
        # https://github.com/FluxML/Zygote.jl/issues/1393#issuecomment-1468496804
        struct Foo1393 x::Float64 end
        (f::Foo1393)(x) = f.x * x
        x = randn(5, 5)
        out, pb = Zygote.pullback(x -> map(Foo1393(5.0), x), x)
        @testset "$wrapper" for wrapper in [
            Hermitian, Symmetric, LowerTriangular, UpperTriangular,
            UnitLowerTriangular, UnitUpperTriangular,
        ]
            m = wrapper(rand(5, 5))
            res = only(pb(m))
            @test res == 5m
        end
    end
end

@testset "parent" begin
    @testset "$constructor" for constructor in [LowerTriangular, UpperTriangular]
        x = randn(2, 2)
        y, pb = Zygote.pullback(x) do x
            sum(parent(constructor(2 .* x)))
        end
        @test first(pb(one(y))) ≈ constructor(2 * ones(2, 2))
    end
end

@testset "searchsorted is non-differentiable (#1156)" begin
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    @test gradient(x -> float(searchsortedfirst(x, 3.5)), v)[1] === nothing
    @test gradient(x -> float(searchsortedlast(x, 3.5)), v)[1] === nothing
    @test gradient(x -> sum(float, searchsorted(x, 3.0)), v)[1] === nothing  # 3.0 ∈ v ⇒ nonempty range
    # the #1156 reproducer: the searched arrays are differentiable views into `s`,
    # so the binary search's `>>>` (`lshr_int`) midpoint used to be differentiated
    s = sort(rand(10, 3) .* 10; dims=1); x = rand(3, 5)
    g = gradient((s, x) -> sum(searchsortedlast.(eachcol(s), x)), s, x)
    @test g[1] === nothing || all(iszero, g[1])
    @test g[2] === nothing || all(iszero, g[2])
end

@testset "constructors of GPU arrays (#795)" begin
    v = Float32[1, 2, 3]
    w = JLArray(v)
    @test Array(gradient(w -> sum(w .* JLArray(v .> 1)), w)[1]) == [0, 1, 1]
    @test gradient(b -> sum(JLArray{Float32}(b)), v .> 1) == (nothing,)
    # The cotangent returns to the host for any array of the host, and else stays on the device
    @testset "$(nameof(typeof(x)))" for x in (view(v, 1:2), v', 1f0:3f0, Fill(2f0, 3))
        y, back = _pullback(JLArray, x)
        @test y isa JLArray
        @test back(y) isa Tuple{Nothing, Array} && back(y)[2] == x
    end
    @testset "$(nameof(typeof(x)))" for x in (w, w')
        y, back = _pullback(JLArray{Float64}, x)
        @test back(y) == (nothing, y) && back(y)[2] isa JLArray
    end
    @test gradient((v, n) -> sum(v) * length(JLArray{Float32}(undef, n, 2)), v, 3) == ([6, 6, 6], nothing)
end
