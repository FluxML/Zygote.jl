using ChainRulesCore: AbstractThunk, ProjectTo
using FillArrays: Fill
using JLArrays: JLArray
using LinearAlgebra: dot, triu
using NNlib: NNlib  # for `NNlib.scatter!` on a GPU
import ForwardDiff

@testset "indexing.jl" begin
  # `dx[inds...] .+= dy`, one element at a time
  function addindex_reference(dx, dy, inds)
    dx = copy(dx)
    for (I, d) in zip(CartesianIndices(dx)[inds...], dy)
      dx[I] += d
    end
    return dx
  end

  C(i...) = CartesianIndex(i...)
  cases = [
    ((6,), (2:4,)), ((6,), (6:-2:1,)), ((6,), ([1, 3, 3, 6],)), ((6,), (Int32[1 2; 1 2],)), ((6,), (Int[],)),
    ((6,), (Bool[1, 0, 0, 1, 1, 0],)), ((), ([1, 1],)), ((3,), (:, :, [1, 1])),
    ((4, 5), (:,)), ((4, 5), (:, 3)), ((4, 5), (3, :)), ((4, 5), (2:3, 1:2:5)), ((4, 5), ([1, 20, 1],)),
    ((4, 5), (:, [5, 1, 5])), ((4, 5), ([4, 1, 4], :)), ((4, 5), ([4, 1, 4], [2, 2])), ((4, 5), (2, [1, 1, 4])),
    ((4, 5), (2:3, [1, 1, 4])), ((4, 5), (:, [1 5; 1 2])), ((4, 5), (:, [true, false, true, false, true])),
    ((4, 5), ([C(1, 2), C(4, 5), C(1, 2)],)), ((4, 5), (isodd.(reshape(1:20, 4, 5)),)),
    ((3, 4, 2), (:, :, [2, 2])), ((3, 4, 2), (:, [1, 1, 4], :)), ((3, 4, 2), ([1, 1], 2, [2, 2, 1])),
    ((3, 4, 2), (:, [C(1, 2), C(4, 1), C(1, 2)])), ((3, 4, 1), (:, [4, 4])),
  ]

  @testset "addindex! at $(inds) of $(sz)" for (sz, inds) in cases
    dx = rand(Float64, sz)
    dy = rand(Float64, size(dx[inds...]))
    dx_ref = addindex_reference(dx, dy, inds)
    @test Zygote.addindex!(copy(dx), dy, to_indices(dx, inds)) ≈ dx_ref
    x = JLArray(dx)
    @test Array(Zygote.addindex!(x, JLArray(dy), Zygote.device_indices(x, inds))) ≈ dx_ref
    # of `dx[inds...][end]`
    isempty(dy) && continue
    t = Zygote.index_cotangent(dy, ProjectTo(1.0), 1.0, (length(dy),))
    t = Zygote.index_cotangent(dx, ProjectTo(dy), t, to_indices(dx, inds))
    @test Zygote.unthunk_tangent(t) == addindex_reference(zero(dx), eachindex(dy) .== length(dy), inds)
  end

  @testset "scatter_add! of $T" for T in (Float16, ComplexF32, ForwardDiff.Dual{Nothing,Float32,2})
    dx, dy = zeros(T, 3, 4), rand(1:9, 3, 3) .* oneunit(T)
    for inds in ((:, [4, 1, 4]), ([2, 1, 2], 1:3))
      dx_ref = addindex_reference(dx, dy, inds)
      device_inds = Zygote.device_indices(JLArray(dx), inds)
      @test Array(Zygote.scatter_add!(JLArray(dx), JLArray(dy), device_inds...)) == dx_ref
      # without NNlib
      @test Array(invoke(Zygote.scatter_add!, Tuple{Any,Any,Vararg}, JLArray(dx), JLArray(dy), device_inds...)) == dx_ref
    end
  end

  @testset "gradient" begin
    # the cotangent of `y` is `reshape(Δ', size(y))`, which is not an `AnyGPUArray`
    nested(y) = sum(abs2, reshape(y, 3, :)' .* 2)
    f(x, i) = sum(abs2, x[:, i]) + sum(x[i, 2:3]) + sum(view(x, :, 1) .* x[:, 2]) + sum(abs2, x) +
      nested(x[:, i]) + nested(x[:, 1:2])
    x, i = rand(3, 3), [3, 1, 3]
    g = ForwardDiff.gradient(x -> f(x, i), x)
    @testset "$(nameof(typeof(x)))" for x in (x, view([x; x], 1:3, :), Matrix(x')', JLArray(x))
      @test Array(@inferred(gradient(f, x, i))[1]) ≈ g
      @test Array(gradient(x -> sum(abs2, x[x .> 0.5]), x)[1]) ≈ 2 .* Array(x) .* (Array(x) .> 0.5)
    end
    @testset "sum of nested wrappers" for f in (x -> nested(x) + nested(x), x -> nested(x) + nested(x) + sum(x[:, 1]))
      @test Array(gradient(f, JLArray(x))[1]) ≈ gradient(f, x)[1]
    end
    f3(x) = sum(x[:, i] .^ 3) * x[2]
    @test Zygote.hessian_reverse(f3, x) ≈ ForwardDiff.hessian(f3, x)
  end

  @testset "numbers" begin
    @test gradient(x -> x[5], ones(2, 3)) == ([0 0 1; 0 0 0],)
    @test gradient(x -> x[1, 2, 1] * x[1], [1 2; 3 4]) == ([2 1; 0 0],)
    @test gradient(x -> x[1] + sum(x[1:2]) + x[1, 2], [1.0 3.0; 2.0 4.0]) == ([2 1; 1 0],)
    @test gradient(x -> view(x, 2)[]^2, [1.0, 3.0]) == ([0, 6],)
    @test gradient(x -> x[2:3][2] + x'[:, 1:2][2], [1.0, 2.0, 3.0]) == ([0, 1, 1],)
    @test gradient(x -> sum(x[1:2] .* 2.0), [true, false]) == (nothing,)
  end

  @testset "scalar indexing of Fill (#863)" begin
    for f in (x -> x[2], x -> sum(view(x, 2)))
      dx = only(gradient(f, Fill(3, 10_000)))
      @test dx isa Zygote.ChainRules.OneElement
      @test dx[1:3] == [0, 1, 0]
    end
    x = Fill(2.0, (-1:1,))
    for i in (-1, 1)
      dx = only(gradient(x -> x[i]^2, x))
      @test axes(dx) == axes(x)
      @test dx[i] == 4
    end
    @test only(gradient(x -> x[-1:0][2], x))[0] == 1
    f(t) = Fill(t, 8)[2]^2
    @test gradient(f, 3.0) == (6.0,)
    @test gradient(t -> only(gradient(f, t)), 3.0) == (2.0,)
  end

  @testset "cotangents with `nothing`s" begin
    _, back = pullback(getindex, zeros(3), [1, 1, 3])
    @test back(Any[1.0, 2.0, nothing]) == back((1.0, 2.0, nothing)) == ([3, 0, 0], nothing)
    @test back(nothing) === nothing
    @test back(Any[nothing, nothing, nothing]) === (nothing, nothing)
    @test_throws DimensionMismatch back([1.0, 2.0])
    @test gradient(x -> foldl(*, (x[2:3]...,)), [2.0, 3.0, 4.0]) == ([0, 4, 3],)
  end

  @testset "indices mutated after the forward pass" begin
    i, mask = [1, 2], [true, false, false]
    _, back = pullback(getindex, ones(3), i)
    _, back_mask = pullback(getindex, ones(3), mask)
    i[1] = 4
    @test_throws BoundsError back([1.0, 2.0])
    push!(empty!(i), 1)
    @test_throws DimensionMismatch back([1.0, 2.0])
    mask .= true
    @test_throws DimensionMismatch back_mask([1.0])
  end

  @testset "GPU vector resized after the forward pass" begin
    x = JLArray(ones(3))
    _, back = pullback(getindex, x, [1, 3])
    resize!(x, 2)
    @test_throws DimensionMismatch back(JLArray(ones(2)))
  end

  @testset "in a loop" begin
    function f_loop(x)
      s = zero(eltype(x))
      for j in axes(x, 2)
        s += sum(abs2, x[:, j]) + x[j, 1] * sum(view(x, j, :))
      end
      return s
    end
    x = rand(60, 60)
    @testset "$(nameof(typeof(x)))" for x in (x, view(x, :, :), Matrix(x')')
      @test gradient(f_loop, x)[1] ≈ ForwardDiff.gradient(f_loop, x)
      @test @allocated(gradient(f_loop, x)) < 20 * 8 * length(x)  # not an array like `x` per slice
    end

    # a constant is not given a cotangent, and the type of one doesn't grow
    index_thunk(dy) = Zygote._pullback(Zygote.Context(), getindex, x, 1:3)[2](dy)[2]
    @test index_thunk(ones(3)) isa AbstractThunk
    nested(n) = n == 0 ? ones(3) : Zygote.index_cotangent(ones(3), ProjectTo(ones(3)), nested(n - 1), (1:3,))
    @test typeof(nested(3)) == typeof(nested(4))
    shrink(x) = (while length(x) > 1; x = x[2:end]; end; x[1])
    @test gradient(shrink, ones(20))[1] == [zeros(19); 1]

    # loops and sums of `x[i]` are slow if this isn't inferred
    b = Zygote.AccumBuffer(zero(x))
    @test @inferred(Zygote.accum!!(b, index_thunk(ones(3)))) === b
  end

  @testset "sums with captured arrays (#365)" begin
    columns(x) = sum(j -> sum(abs2, x[:, j]), axes(x, 2))
    neighbors(x) = sum(dot(view(x, :, j), view(x, :, j+1)) + x[1, j] for j in 1:size(x, 2)-1)
    x = rand(32, 128)
    @test gradient(columns, x)[1] ≈ 2x
    ref = [zeros(32) x[:, 1:end-1]] + [x[:, 2:end] zeros(32)]
    ref[1, 1:end-1] .+= 1
    @test gradient(neighbors, x)[1] ≈ ref
    @test @allocated(gradient(columns, x)) < 32 * sizeof(x)
    @test @allocated(gradient(neighbors, x)) < 32 * sizeof(x)

    f(x) = sum(i -> x[i]^2, [1 2; 1 3]; dims=1)
    y, back = pullback(f, [1., 2., 3.])
    @test y == [2 13]
    @test back([2. 3.]) == ([8, 12, 18],)
    @test back(nothing) == (nothing,)
  end

  @testset "scans with a captured array (#1808)" begin
    x = rand(2000)
    for f in (x -> foldl((s, i) -> s + x[i]^2, eachindex(x); init=0.0),
              x -> accumulate((s, i) -> s + x[i]^2, eachindex(x); init=0.0)[end],
              # without `init`, the 0 is the initial value
              x -> foldl((s, i) -> s + x[i]^2, 0:length(x)),
              x -> accumulate((s, i) -> s + x[i]^2, 0:length(x))[end])
      @test gradient(f, x) == (2x,)
      @test @allocated(gradient(f, x)) < 200 * sizeof(x)
    end
  end

  # `f` summed over the entries of `xs`, by index or iterating
  by_index(f, xs) = (s = 0.0; for i in eachindex(xs); s += f(xs[i]); end; s)
  by_iterate(f, xs) = (s = 0.0; for x in xs; s += f(x); end; s)

  @testset "arrays of anything but numbers (#1808), $loop" for loop in (by_index, by_iterate)
    vs = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    @test gradient(xs -> loop(x -> sum(abs2, x), xs), vs) == (2 .* vs,)
    @test gradient(xs -> loop(t -> t[1] * t[2], xs), [(1.0, 2.0), (3.0, 4.0)]) == ([(2.0, 1.0), (4.0, 3.0)],)
    @test gradient(xs -> loop(p -> p.a * p.b, xs), [(a=1.0, b=2.0)]) == ([(a=2.0, b=1.0)],)
    @test gradient(xs -> loop(sum, xs), Any[1.0, [2.0, 3.0], (4.0, 5.0)]) == (Any[1.0, [1.0, 1.0], (1.0, 1.0)],)
    @test gradient(xs -> loop(x -> real(sum(x .* im)) + sum(x), xs), vs) == ([ones(2) for _ in 1:3],)
    @test gradient(xs -> loop(x -> x === nothing ? 0.0 : x^2, xs), [1.0, nothing, 3.0]) == ([2.0, nothing, 6.0],)
    @test gradient(xs -> loop(sum, xs), Vector{Float64}[]) == (nothing,)

    many = [rand(3) for _ in 1:2000]
    gradient(loop, sum, many)
    @test @allocated(gradient(loop, sum, many)) < 10_000_000  # 160 MB with an array like `many` per entry
  end

  @testset "sums of entries of an array of arrays" begin
    vs = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    @test gradient(xs -> sum(xs[1]) * sum(xs[1]) + sum(xs[2]), vs) == ([[6.0, 6.0], [1.0, 1.0], nothing],)
    @test gradient(xs -> sum(map(sum, xs)) + sum(xs[1]), vs) == ([[2.0, 2.0], [1.0, 1.0], [1.0, 1.0]],)
    @test gradient(xs -> sum(sum, xs[1:2]) + sum(xs[1]) + sum(xs[3]), vs) == ([[2.0, 2.0], [1.0, 1.0], [1.0, 1.0]],)
    @test gradient(xs -> sum(i -> sum(xs[i]), 1:3), vs) == ([ones(2) for _ in 1:3],)
    @test gradient(xs -> sum(xs[2, 2]) + sum(xs[1]), reshape([[1.0], [2.0], [3.0], [4.0]], 2, 2)) == ([[[1.0]] [nothing]; [nothing] [[1.0]]],)

    b = Zygote._own(Zygote.element_thunk(vs, ProjectTo(vs[1]), ones(2), 1))
    @test Zygote.accum!!(b, Zygote.element_thunk(vs, ProjectTo(vs[1]), ones(2), 3)) === b
    @test Zygote.unbuffer(b) == [ones(2), nothing, ones(2)]
  end

  @testset "iterating an array" begin
    @test gradient(xs -> (s = 0.0; for x in xs; x > 2 && break; s += x^2; end; s), [1.0, 2.0, 3.0]) == ([2.0, 4.0, 0.0],)
    @test gradient(xs -> (s = 0.0; for x in xs; x > 2 && continue; s += x^2; end; s), [3.0, 1.0, 2.0]) == ([0.0, 2.0, 4.0],)
    @test gradient(xs -> by_iterate(abs2, xs), [1.0 2.0; 3.0 4.0]) == ([2.0 4.0; 6.0 8.0],)

    # the same type at the end of the loop, so that its stack is typed
    back(i) = Zygote._pullback(Zygote.Context(), iterate, ones(2), i)[2]
    @test typeof(back(2)) == typeof(back(3))
    @test back(3)(nothing) === nothing
  end

  @testset "loops over $name" for (name, f, dx, ddx) in [
      # the gradient of `f`, and that of its sum, at x = [1, 2, 3]
      ("an array", x -> by_iterate(v -> v^3, x), [3, 12, 27], [6, 12, 18]),
      ("eachindex", x -> by_iterate(i -> x[i]^3, eachindex(x)), [3, 12, 27], [6, 12, 18]),
      ("a step range", x -> by_iterate(i -> x[i]^3, 3:-2:1), [3, 0, 27], [6, 0, 18]),
      ("enumerate", x -> by_iterate(((i, v),) -> i * v^3, enumerate(x)), [3, 24, 81], [6, 24, 54]),
      ("pairs", x -> by_iterate(((i, v),) -> i * v^3, pairs(x)), [3, 24, 81], [6, 24, 54]),
      ("pairs, by field", x -> by_iterate(p -> p.first * p.second^3, pairs(x)), [3, 24, 81], [6, 24, 54]),
      ("zip", x -> by_iterate(((a, b),) -> a * b^2, zip(x, x)), [3, 12, 27], [6, 12, 18]),
      ("zip with a range", x -> by_iterate(((a, i),) -> i * a^3, zip(x, 1:2)), [3, 24, 0], [6, 24, 0]),
      ("enumerate and zip", x -> by_iterate(((i, (a, b)),) -> i * a * b^2, enumerate(zip(x, x))), [3, 24, 81], [6, 24, 54]),
      ("reverse", x -> by_iterate(v -> v^3, Iterators.reverse(x)), [3, 12, 27], [6, 12, 18]),
      ("a view", x -> by_iterate(v -> v^3, view(x, 2:3)), [0, 12, 27], [0, 12, 18]),
      ("a transpose", x -> by_iterate(v -> v^3, transpose(x)), [3, 12, 27], [6, 12, 18]),
    ]
    x = [1.0, 2.0, 3.0]
    @test gradient(f, x)[1] == dx
    @test gradient(x -> sum(gradient(f, x)[1]), x)[1] == ddx
    y = rand(4000)
    gradient(f, y)
    @test @allocated(gradient(f, y)) < 200 * sizeof(y)  # not an array like `y` per entry
  end

  @testset "scalar reads of wrapped arrays (#1808)" begin
    v, x = rand(2000), rand(45, 45)
    upper = UpperTriangular(ones(size(x)))
    function diagloop(x)
      d = Diagonal(x)
      s = 0.0
      for i in eachindex(x)
        s += d[i, i]^2
      end
      return s
    end
    for (f, a, dx) in (
        (v -> by_index(abs2, v'), v, 2v),
        (diagloop, v, 2v),
        (v -> sum(i -> Diagonal(v)[i, i]^2, eachindex(v)), v, 2v),
        (x -> by_index(abs2, Symmetric(x, :L)), x, LowerTriangular(4x) - Diagonal(2x)),
        (x -> by_iterate(identity, UpperTriangular(x)), x, upper),
        (x -> sum(i -> Symmetric(x)[i], eachindex(x)), x, 2upper - Diagonal(upper)),
        (x -> by_index(abs2, Symmetric(x')), x, LowerTriangular(4x) - Diagonal(2x)),
        (x -> by_index(abs2, UnitUpperTriangular(view(x, :, :))'), x, 2triu(x, 1)),
        (v -> sum(i -> Diagonal(view(v, :))[i, i], eachindex(v)), v, one.(v)),
        # more than one read of the wrapper, or a use of the whole of it, at one of the steps
        (v -> sum(i -> (r = v'; r[i] * r[i]), eachindex(v)), v, 2v),
        (v -> (r = v'; s = 0.0; for i in eachindex(v); s += r[i]; i == 1000 && (s += sum(2r)); end; s), v, 3 .* one.(v)),
        (v -> (r = v'; s = 0.0; for i in eachindex(v); s += r[i]; i == 2000 && (s += sum(2r)); end; s), v, 3 .* one.(v)),
    )
      @test gradient(f, a) == (dx,)
      @test @allocated(gradient(f, a)) < 200 * sizeof(a)
    end

    @test gradient(v -> imag(v'[2] + transpose(v)[1]), ones(ComplexF64, 2)) == ([im, -im],)
    @test gradient(v -> Diagonal(v)[1, 2] + Diagonal(v)[4], [1., 2.]) == ([0., 1.],)
    @test gradient(w -> w[1, 2] + 3w[2, 1], Symmetric(ones(2, 2))) == ([0 2; 2 0],)
    @test gradient(x -> LowerTriangular(x)[1, 2] + LowerTriangular(x)[2, 1], ones(2, 2)) == ([0 0; 1 0],)
    @test gradient(x -> imag(Hermitian(x, :L)[1, 2] + Hermitian(x)[2, 2]), ones(ComplexF64, 2, 2)) == ([0 0; -im 0],)

    # can be mutated, as the gradient of any other use of the wrapper
    @test gradient(v -> Diagonal(v)[2, 2], [1., 2.])[1] isa Vector
    @test gradient(x -> Symmetric(x)[2, 1], ones(2, 2))[1] isa Matrix

    # a field of the wrapper
    c = [1. 2.; 3. 4.]
    for W in (Symmetric, Hermitian, UpperTriangular, UnitLowerTriangular)
      @test gradient(x -> sum(W(x).data .* c), ones(2, 2)) == (c,)
    end
  end

  @testset "second derivatives of reads of $(nameof(W))" for (W, ddx) in (
      Symmetric => [0 6; 0 1], Hermitian => [0 6; 0 1], UnitUpperTriangular => [0 6; 0 0], adjoint => [0 0; 6 1])
    f(x) = (w = W(x); w[1, 2]^3 + w[1, 1] * w[2, 2])
    df(x) = (dx = gradient(f, x)[1]; dx[1, 1] + dx[1, 2] + dx[2, 1])
    @test gradient(df, ones(2, 2)) == (ddx,)
  end

  @testset "second derivatives of loops over arrays of arrays and structs" begin
    second(f, xs) = gradient(xs -> sum(sum, gradient(xs -> by_iterate(f, xs), xs)[1]), xs)[1]
    @test second(x -> sum(x .^ 3), [[1.0, 2.0], [3.0, 4.0]]) == [[6.0, 12.0], [18.0, 24.0]]

    # as the layers of Flux's `Chain`, whose gradient is projected (FluxML/Flux.jl#1957)
    layers = [(w = [1.0 2.0; 3.0 4.0], b = [1.0, 2.0])]
    apply(m, x) = (for l in m.layers; x = l.w * x .+ l.b; end; sum(abs2, x))
    second_w(m) = gradient(m -> sum(abs2, gradient(m -> apply(m, ones(2)), m)[1].layers[1].w), m)[1]
    @test second_w((; layers)).layers[1] == second_w((; layers = Tuple(layers))).layers[1]
  end

  @testset "a tuple of arrays in a loop" begin
    f(t) = (s = 0.0; for i in eachindex(t[1]); s += t[1][i] * t[2].x[i]; end; s)
    t = (rand(2000), (x = rand(2000),))
    @test gradient(f, t) == ((t[2].x, (x = t[1],)),)
    @test @allocated(gradient(f, t)) < 200 * sizeof(t[1])  # not an array like `t[1]` per step
    @test Zygote.accum!!((1.0, nothing, 2.0), (3.0, 4.0, nothing), (1.0, nothing, nothing)) == (5.0, 4.0, 2.0)
  end

  @testset "mapreduce over pairs of views (#1487)" begin
    x, y = rand(4096), rand(4096)
    groups = [collect(i:i+31) for i in 1:32:length(x)]
    push!(groups, [1, 1])
    loss(x, y) = mapreduce(dot, +, (view(x, i) for i in groups), (view(y, i) for i in groups))
    counts = [3; ones(Int, length(x)-1)]
    @test gradient(loss, x, y) == (counts .* y, counts .* x)
    @test @allocated(gradient(loss, x, y)) < 64 * sizeof(x)

    products(x, y) = mapreduce(*, +, (i for i in x), (j for j in y))
    a = Int8[10, 10]
    @test first(pullback(products, a, a)) === products(a, a)
    @test gradient(products, [2., 3.], [4.]) == ([4., 0.], [2.])
    comparisons(x, y) = mapreduce(>, +, (i for i in x), (j for j in y))
    @test first(pullback(comparisons, [2.], [1.])) === 1
  end
end
