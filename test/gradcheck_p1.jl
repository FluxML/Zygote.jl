include("gradcheck_testsetup.jl")
using .GradCheckSetup

using Random
using LinearAlgebra
using Statistics
using SparseArrays
using FillArrays
using Zygote: gradient
using Base.Broadcast: broadcast_shape
using Distributed: pmap, CachingPool, workers

import FiniteDifferences
import LogExpFunctions

@testset "println, show, string, etc" begin
  function foo(x)
    Base.show(x)
    Base.print(x)
    Base.print(stdout, x)
    Base.println(x)
    Base.println(stdout, x)
    Core.show(x)
    Core.print(x)
    Core.println(x)
    return x
  end
  println("The following printout is from testing that `print` doesn't upset gradients:")
  @test gradtest(foo, [5.0])

  function bar(x)
    string(x)
    repr(x)
    return x
  end
  @test gradtest(bar, [5.0])
end

@test gradient(//, 2, 3) === (1//3, -2//9)

@testset "power" begin
  @test gradient(x -> x^2, -2) == (-4,)
  @test gradient(x -> x^10, -1.0) == (-10,) # literal_pow
  _pow = 10
  @test gradient(x -> x^_pow, -1.0) == (-_pow,)
  @test gradient(p -> real(2^p), 2)[1] ≈ 4*log(2)

  @test gradient(xs ->sum(xs .^ 2), [2, -1]) == ([4, -2],)
  @test gradient(xs ->sum(xs .^ 10), [3, -1]) == ([10*3^9, -10],)
  @test gradient(xs ->sum(xs .^ _pow), [4, -1]) == ([_pow*4^9, -10],)

  @testset "broadcasted literal_pow: $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    x = T <: Complex ? T.(randn(real(T), 6) .+ im .* randn(real(T), 6)) : T.(randn(6) .+ 3)
    @testset "p = $p" for p in (0, 1, 2, 3, 4, 9, 20, -1, -2, -3)
      # `Val(p)` is what `x .^ p` lowers to for a literal `p`
      g = gradient(x -> real(sum(Base.literal_pow.(^, x, Val(p)))), x)[1]
      @test g isa Vector{T}
      @test g ≈ conj.(p .* x .^ (p - 1)) rtol=sqrt(eps(real(T)))
    end
    @test gradient(x -> real(sum(x .^ 2)), x)[1] ≈ conj.(2 .* x)
    @test gradient(x -> real(sum(x .^ 3)), x)[1] ≈ conj.(3 .* x .^ 2)
    @test gradient(x -> real(sum(x .^ -2)), x)[1] ≈ conj.(-2 .* x .^ -3)

    z = zeros(T, 3)  # exponents 0 and 1 hit `p - 1 == -1` and `0`
    @test gradient(x -> real(sum(x .^ 0)), z)[1] == zeros(T, 3)  # #1761
    @test gradient(x -> real(sum(x .^ 1)), z)[1] == ones(T, 3)
    @test gradient(x -> real(sum(x .^ 2)), z)[1] == zeros(T, 3)
    @test gradient(x -> real(sum(x .^ 3)), z)[1] == zeros(T, 3)
    @test gradient(x -> real(sum(x .^ 4)), z)[1] == zeros(T, 3)
  end

  # https://github.com/FluxML/Zygote.jl/issues/1761 : `x^0` has derivative 0 at `x == 0` too
  @testset "literal x^0 at zero: $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
    @test gradient(x -> real(x^0), zero(T)) === (zero(T),)
    @test gradient(x -> real(x^0), one(T)) === (zero(T),)
  end
  @test gradient(x -> 1.0 * x^0 + 2.0 * x^1 + 3.0 * x^2, 0.0) == (2.0,)
  @test gradient(x -> sum(1.0 .* x .^ 0 .+ 2.0 .* x .+ 3.0 .* x .^ 2), [0.0, 1.0]) == ([2.0, 8.0],)
  @test gradient(x -> sum(x .^ 0), [1, 0]) == ([0.0, 0.0],)
  @testset "literal x^0 with rational input" begin
    @test gradient(x -> x^0, 0//1) == (0//1,)
    @test gradient(x -> x^0, 3//2) == (0//1,)
    @test gradient(x -> sum(x .^ 0), [0//1, 1//1]) == ([0//1, 0//1],)
    @test gradient(x -> x^2, 0//1) == (0//1,)
    @test gradient(x -> x^1, 3//2) == (1//1,)
  end

  # https://github.com/FluxML/Zygote.jl/issues/1696 : a runtime exponent has its own rule
  @testset "broadcasted runtime power: p = $p" for p in (0.5, 2.0, 2.5f0, 3, 1, 0, -1, -2)
    x = rand(5) .+ 0.5
    @test gradient(x -> sum(x .^ p), x)[1] ≈ p .* x .^ (p - 1)
    @test gradcheck(x -> sum(x .^ p), x)
    @test gradcheck((x, p) -> sum(x .^ p[1]), x, [Float64(p)])
    @test gradient(x -> sum(x .^ p), Float32.(x))[1] isa Vector{Float32}
    p >= 0 && @test gradient(x -> sum(x .^ p), [1, 2, 3])[1] ≈ p .* [1.0, 2.0, 3.0] .^ (p - 1) rtol=1e-6
    if isinteger(p)
      # negative bases, where the exponent's derivative is `real(y * log(complex(x)))`
      xn = [-2.0, -1.5, 0.5, 3.0]
      dx, dp = gradient((x, p) -> sum(x .^ p), xn, p)
      @test dx ≈ p .* xn .^ (p - 1)
      @test dp ≈ sum(xn .^ p .* log.(abs.(xn)))
    end
  end

  @testset "broadcasted runtime power" begin
    # same values as the scalar `^` rule, including ChainRules' conventions at `x == 0`
    for x in ([0.0, 1.5, 2.0], [-2.0, -1.0, 0.0, 3.0]), p in (0.5, 1.0, 2.0, 0.0, 0, 1, 2, 3, -1, 1.5)
      any(<(0), x) && !isinteger(p) && continue
      g = gradient((x, p) -> sum(x .^ p), x, p)
      gmap = gradient((x, p) -> sum(map(xi -> xi^p, x)), x, p)
      @test isapprox(g[1], gmap[1]; nans = true)
      @test isapprox(g[2], gmap[2]; nans = true)
    end

    x, pv = rand(4) .+ 0.5, [0.5, 2.0, -1.0, 3.0]
    @test gradcheck((x, p) -> sum(x .^ p), x, pv)
    @test gradcheck((x, p) -> sum(x .^ p'), x, pv)
    @test gradcheck((b, p) -> sum(b[1] .^ p), [2.0], pv)
    @test gradient((x, p) -> sum(x .^ p), [-2.0, 3.0], [2, -1])[1] ≈ [-4.0, -1/9]

    x32 = Float32.(x)
    @test gradient((x, p) -> sum(x .^ p), x32, 0.5f0) isa Tuple{Vector{Float32}, Float32}
    @test gradient((x, p) -> sum(x .^ p), x32, Float32.(pv)) isa NTuple{2, Vector{Float32}}
    @test gradient(x -> sum(x .^ 0.5), x32)[1] isa Vector{Float32}

    # exact where `p * y / x` would over- or underflow
    p = 2
    @test gradient(x -> sum(x .^ p), Float32[1f-25, 1f20]) == (Float32[2f-25, 2f20],)

    # a zero local derivative is a strong zero, as for `literal_pow` (#1598)
    @test gradient(x -> sum(sqrt.(x .^ p)), [0.0, 2.0]) == ([0.0, 1.0],)

    # both cotangents are deferred
    _, back = Zygote._pullback(Zygote.Context(), (x, p) -> x .^ p, [-2.0, 3.0], 2.0)
    dxs = back([1.0, 1.0])
    @test Zygote.unthunk(dxs[2]) ≈ [-4.0, 6.0]
    @test dxs[3] isa Zygote.AbstractThunk
    @test Zygote.unthunk(dxs[3]) ≈ 4log(2) + 9log(3)

    # complex bases keep the generic path
    z = [1.0 + 2im, 3 - 1im]
    for p in (2, 0.5)
      @test gradient(x -> real(sum(x .^ p)), z)[1] ≈ conj.(p .* z .^ (p - 1))
    end

    # higher order
    x, p = [1.0, 2.0], 2.5
    @test gradient(x -> sum(gradient(y -> sum(y .^ p), x)[1]), x)[1] ≈ p .* (p - 1) .* x .^ (p - 2)
    @test gradient(p -> sum(gradient(y -> sum(y .^ p), x)[1]), p)[1] ≈ sum(x .^ (p - 1) .* (1 .+ p .* log.(x)))
    @test Zygote.hessian(y -> sum(y .^ p), x) ≈ Diagonal(p .* (p - 1) .* x .^ (p - 2))
  end

  @test gradient(x -> real((1+3im) * x^2), 5+7im) == (-32 - 44im,)
  @test gradient(p -> real((1+3im) * (5+7im)^p), 2)[1] ≈ real((-234 + 2im)*log(5 - 7im))
  # D[(1+3I)x^p, p] /. {x->5+7I, p->2} // Conjugate
end

@test gradtest((a,b)->sum(reim(acosh(complex(a[1], b[1])))), [-2.0], [1.0])

@test gradtest((x, W, b) -> identity.(W*x .+ b), 5, (2,5), 2)
@test gradtest((x, W, b) -> identity.(W*x .+ b), (5,3), (2,5), 2)

@test gradtest((x, W, b) -> tanh.(W*x .+ b), 5, (2,5), 2)
@test gradtest((x, W, b) -> tanh.(W*x .+ b), (5,3), (2,5), 2)

@testset "broadcasted $f: $T" for f in (exp, log, sqrt, inv), T in (Float32, Float64, ComplexF32, ComplexF64)
  x = T <: Complex ? T.(randn(real(T), 6) .+ im .* randn(real(T), 6)) : T.(rand(6) .+ 0.5)
  g = gradient(x -> real(sum(f.(x))), x)[1]
  @test g isa Vector{T}
  @test g ≈ gradient(x -> real(sum(map(f, x))), x)[1]
  @test gradtest(x -> f.(x), rand(3, 2) .+ 0.5)
  @test gradient(x -> sum(f.(x)), Diagonal(rand(3) .+ 0.5))[1] isa Diagonal
  @test gradient(x -> sum(f.(x)), (rand(3) .+ 0.5)')[1] isa Adjoint
end

@test gradtest((w, x) -> w'*x, randn(10, 2), randn(10))
@test gradtest((w, x) -> Adjoint(w)*x, randn(10, 2), randn(10))
@test gradtest((w, x) -> transpose(w)*x, randn(5,5), randn(5,5))
@test gradtest((w, x) -> Transpose(w)*x, randn(5,5), randn(5,5))

@test gradtest((w, x) -> parent(w)*x, randn(5,5)', randn(5,5))
@test gradtest((w, x) -> parent(w)*x, transpose(randn(5,5)), randn(5,5))

@testset "sum, prod, cumsum" begin
  @test gradtest(x -> sum(x, dims = (2, 3)), (3,4,5))
  @test gradtest(x -> sum(abs2, x), randn(4, 3, 2))
  @test gradtest(x -> sum(abs2, x; dims=1), randn(4, 3, 2))
  @test gradtest(x -> sum(x[i] for i in 1:length(x)), randn(10))
  @test gradtest(x -> sum(i->x[i], 1:length(x)), randn(10)) #  issue #231
  @test gradtest(x -> sum((i->x[i]).(1:length(x))), randn(10))
  @test gradtest(X -> sum(x -> x^2, X), randn(10))
  @test gradtest(X -> sum(sum(x -> x^2, X; dims=1)), randn(10)) # issue #681

  # Non-differentiable sum of booleans
  @test gradient(sum, [true, false, true]) == (nothing,)
  @test gradient(x->sum(x .== 0.0), [1.2, 0.2, 0.0, -1.1, 100.0]) == (nothing,)

  # https://github.com/FluxML/Zygote.jl/issues/314
  @test gradient((x,y) -> sum(yi -> yi*x, y), 1, [1,1]) == (2, [1, 1])
  @test gradient((x,y) -> prod(yi -> yi*x, y), 1, [1,1]) == (2, [1, 1])

  @test gradient((x,y) -> sum(map(yi -> yi*x, y)), 1, [1,1]) == (2, [1, 1])
  @test gradient((x,y) -> prod(map(yi -> yi*x, y)), 1, [1,1]) == (2, [1, 1])

  @test gradtest(x -> prod(x, dims = (2, 3)), (3,4,5))
  @test gradtest(x -> prod(x), (3,4))
  @test gradient(x -> prod(x), (1,2,3))[1] == (6,3,2)

  @test gradtest(x -> cumsum(x, dims=2), (3,4,5))
  @test gradtest(x -> cumsum(x, dims=1), (3,))
  @test gradtest(x -> cumsum(x), (4,))
  @test gradtest(x -> cumsum(x, dims=3), (5,))  # trivial
  @test gradtest(x -> cumsum(x, dims=3), (3,4)) # trivial
end

# What Base throws when reducing an empty collection: a `MethodError` on Julia 1.10.
const EmptyReduceError = typeof(try sum(a^2 for a in Float64[]) catch e; e end)

@testset "mapreduce, reduce with + and *" begin
  for (op, red) in ((+, sum), (*, prod)), f in (identity, abs2, sin, x -> x^2 + 1)
    @test gradtest(x -> mapreduce(f, op, x), (7,))
    @test gradtest(x -> mapreduce(f, op, x), (3, 4))
    @test gradtest(x -> mapreduce(f, op, x; dims=1), (3, 4))
    @test gradtest(x -> mapreduce(f, op, x; dims=(1, 2)), (3, 4))
    @test gradtest(x -> mapreduce(f, op, x; init=2.0), (3, 4))
    @test gradtest(x -> mapreduce(f, op, x; dims=2, init=2.0), (3, 4))
    @test gradtest(x -> reduce(op, f.(x)), (3, 4))
    @test gradtest(x -> reduce(op, f.(x); dims=2), (3, 4))
    @test gradtest(x -> reduce(op, f.(x); dims=2, init=2.0), (3, 4))

    x = randn(5, 4)
    @test gradient(x -> mapreduce(f, op, x), x)[1] == gradient(x -> red(f, x), x)[1]
  end

  # differentiable `init`, closures, ranges
  @test gradient((x, p) -> mapreduce(abs2, +, x; init=p), [1.0, 2.0], 3.0) == ([2.0, 4.0], 1.0)
  @test gradient((x, p) -> mapreduce(abs2, *, x; init=p), [1.0, 2.0], 3.0) == ([24.0, 12.0], 4.0)
  @test gradient((x, p) -> sum(mapreduce(abs2, +, x; dims=1, init=p)), [1.0 2.0; 3.0 4.0], 3.0) ==
        ([2.0 4.0; 6.0 8.0], 2.0)
  @test gradient((x, p) -> reduce(+, x; init=p), [1.0, 2.0], 3.0) == ([1.0, 1.0], 1.0)
  @test gradient((p, x) -> mapreduce(z -> z * p, +, x), 2.0, [1.0, 2.0]) == (3.0, [2.0, 2.0])
  @test gradient((p, x) -> mapreduce(z -> z * p, *, x), 2.0, [1.0, 2.0]) == (8.0, [8.0, 4.0])
  @test gradient(p -> mapreduce(i -> p * i, +, 1:3), 2.0) == (6.0,)
  @test gradient(xs -> sum(reduce(+, xs)), [[1.0, 2.0], [3.0, 4.0]])[1] == [[1.0, 1.0], [1.0, 1.0]]

  # non-commutative `*` and other operators
  @test gradtest((A, B, C) -> reduce(*, [A, B, C]), (3, 3), (3, 3), (3, 3))
  @test gradient(x -> mapreduce(abs2, max, x), [1.0, 3.0, 2.0]) == ([0.0, 6.0, 0.0],)
  @test gradient(x -> reduce(max, x), [1.0, 3.0, 2.0]) == ([0.0, 1.0, 0.0],)

  @test hessian(x -> mapreduce(abs2, +, x), [1.0, 2.0]) ≈ [2.0 0.0; 0.0 2.0]

  # several arrays go through `reduce(op, map(f, xs, ys))`, keeping Base's shape rules
  for op in (+, *)
    @test gradtest((x, y) -> mapreduce((a, b) -> a * b + 1, op, x, y), (7,), (7,))
    @test gradtest((x, y) -> mapreduce((a, b) -> a * b + 1, op, x, y), (3, 4), (3, 4))
    @test gradtest((x, y) -> mapreduce((a, b) -> a * b + 1, op, x, y; dims=1), (3, 4), (3, 4))
    @test gradtest((x, y) -> mapreduce((a, b) -> a * b + 1, op, x, y; init=2.0), (3, 4), (3, 4))
    @test gradtest((x, y, z) -> mapreduce((a, b, c) -> a * b + c, op, x, y, z), (3, 4), (3, 4), (3, 4))
  end
  x, y = randn(3, 4), randn(3, 4)
  @test gradient((x, y) -> mapreduce(*, +, x, y), x, y) == gradient((x, y) -> sum(x .* y), x, y)
  @test_throws DimensionMismatch gradient((x, y) -> mapreduce(*, +, x, y), randn(3, 3), randn(2, 2))

  # a lazy broadcast built inside the function is materialized by the `broadcasted` adjoint
  @test all(map(≈, gradient((x, y) -> mapreduce(abs2, +, Broadcast.broadcasted(*, x, y)), x, y),
                   gradient((x, y) -> sum(abs2.(x .* y)), x, y)))

  # empty arrays: Base's result (`init` if given) and a zero gradient
  @test gradient(x -> mapreduce(abs2, +, x), Float64[]) == (Float64[],)
  @test gradient(x -> mapreduce(a -> a^2, +, x; init=0.0), Float64[]) == (Float64[],)
  @test gradient((x, p) -> mapreduce(a -> a^2, *, x; init=p), Float64[], 2.0) == (Float64[], 1.0)
  @test gradient((x, p) -> sum(mapreduce(a -> a^2, +, x; dims=1, init=p)), zeros(0, 3), 2.0) == (zeros(0, 3), 3.0)
  @test_throws EmptyReduceError gradient(x -> mapreduce(a -> a^2, +, x), Float64[])

  # `prod(f, x; dims, init)` goes through Base's in-place `mapreduce(f, Base.mul_prod, ...)` (#1801)
  for f in (abs2, sin, x -> x^2 + 1)
    @test gradtest(x -> prod(f, x; dims=1), (3, 4))
    @test gradtest(x -> prod(f, x; dims=(1, 2)), (3, 4))
    @test gradtest(x -> prod(f, x; dims=2, init=2.0), (3, 4))
    x = randn(3, 4)
    @test gradient(x -> sum(prod(f, x; dims=1)), x)[1] ≈ gradient(x -> sum(prod(f.(x); dims=1)), x)[1]
  end
  x = [1.0 2.0 0.5; 3.0 -1.0 2.0]
  @test gradient(x -> sum(prod(abs2, x; dims=1)), x) == ([18.0 4.0 4.0; 6.0 -8.0 1.0],)
  @test gradient((x, p) -> sum(prod(a -> a * p, x; dims=2)), x, 2.0) == ([8.0 4.0 16.0; -16.0 48.0 -24.0], -60.0)
  @test gradient((x, p) -> sum(prod(abs2, x; dims=1, init=p)), x, 3.0) == ([54.0 12.0 12.0; 18.0 -24.0 3.0], 14.0)
  @test gradient((x, p) -> prod(abs2, x; init=p), [1.0, 2.0], 3.0) == ([24.0, 12.0], 4.0)
  @test gradient(x -> sum(prod(abs2, x; dims=1)), zeros(0, 3)) == (zeros(0, 3),)
  @test gradient((x, p) -> sum(prod(abs2, x; dims=1, init=p)), zeros(0, 3), 2.0) == (zeros(0, 3), 3.0)

  # more `dims` cases: integer, range and vector `dims`, keyword order, zeros, direct `mapreduce` calls
  @test gradtest(x -> sum(prod(sin, x; dims=2)), (3, 4))
  @test gradtest(x -> sum(prod(abs2, x; dims=[2])), (3, 4))
  @test gradtest(x -> sum(prod(abs2, x; init=2.0, dims=1)), (3, 4))
  @test gradtest(x -> sum(prod(abs2, x; dims=(1, 3))), (2, 3, 4))
  x = [1.0 2.0 0.5; 3.0 -1.0 2.0]
  @test gradient(x -> sum(prod(abs2, x; dims=2)), x) == ([2.0 1.0 4.0; 24.0 -72.0 36.0],)
  @test gradient(x -> sum(mapreduce(abs2, Base.mul_prod, x; dims=1)), x) == ([18.0 4.0 4.0; 6.0 -8.0 1.0],)
  @test gradient(x -> sum(mapreduce(abs2, Base.mul_prod, x; init=3.0, dims=1)), x) == ([54.0 12.0 12.0; 18.0 -24.0 3.0],)
  @test gradient(x -> sum(prod(identity, x; dims=1)), [0.0 2.0; 3.0 0.0]) == ([3.0 0.0; 0.0 2.0],)
  @test gradient(x -> sum(prod(identity, x; dims=2)), [0.0 2.0 0.0; 3.0 0.0 1.0]) == ([0.0 0.0 0.0; 0.0 3.0 0.0],)
  @test gradient((x, p) -> sum(prod(abs2, x; init=p, dims=2)), x, 2.0)[2] ≈ sum(prod(abs2, x; dims=2))

  # calls that already work without `dims`, or with `dims=:`, keep their previous behaviour:
  # Base only passes `dims` on to `mapreduce` when it is not `:`
  @test gradient(x -> prod(a -> a > 0 ? a : 1.0, x; init=2.0), [1.5, -2.0]) == ([2.0, 0.0],)
  @test Zygote.withgradient(p -> prod(identity, 1:25; init=p), 1.0).val == prod(identity, 1:25; init=1.0) == 1.5511210043330986e25
  @test Zygote.withgradient(x -> prod(identity, x; init=1f-30), Float32[1f30, 1f30]).val === 1.0f30
  @test gradient(x -> prod(abs2, x; init=3.0), fill(2.0)) == (fill(12.0),)
  @test gradient(x -> prod(abs2, x; dims=:), fill(2.0)) == (fill(4.0),)
  @test gradient(y -> sum(abs2, gradient(z -> prod(identity, z; dims=:), y)[1]), [1.5, -2.0, 0.5]) == ([12.75, -10.0, 6.25],)
  @test hessian(z -> prod(identity, z; init=2.0), [0.0, 3.0, 4.0]) == [0.0 8.0 6.0; 8.0 0.0 0.0; 6.0 0.0 0.0]
  @test hessian(z -> prod(identity, z; dims=:), [0.0, 3.0, 4.0]) == [0.0 4.0 3.0; 4.0 0.0 0.0; 3.0 0.0 0.0]
  x = [1.0, 2.0, 0.5]
  @test gradient(x -> prod(abs2, x; init=2.0), x) == ([4.0, 2.0, 8.0],)
  @test gradient(x -> prod(abs2, x; dims=:), x) == gradient(x -> prod(abs2, x), x) == ([2.0, 1.0, 4.0],)
  @test gradient(x -> prod(abs2, x; dims=:, init=2.0), x) == ([4.0, 2.0, 8.0],)

  # the generic path is quadratic in the length (#1691): ~32 MiB for this input
  x = rand(2000)
  for g in (x -> mapreduce(abs2, +, x), x -> mapreduce(abs2, *, x), x -> reduce(+, x), x -> reduce(*, x),
            x -> mapreduce(*, +, x, x), x -> mapreduce(*, *, x, x))
    gradient(g, x)
    @test @allocated(gradient(g, x)) < 2^20
  end
end

@testset "sum, prod, reduce, mapreduce of generators" begin
  for f in (a -> a^2, sin, a -> 2a + 1)
    @test gradtest(x -> sum(f(a) for a in x), (7,))
    @test gradtest(x -> sum(f(a) for a in x), (3, 4))
    @test gradtest(x -> prod(f(a) for a in x), (3, 4))
    @test gradtest(x -> reduce(+, f(a) for a in x), (3, 4))
    @test gradtest(x -> reduce(*, f(a) for a in x), (3, 4))
    x = randn(5, 4)
    @test gradient(x -> sum(f(a) for a in x), x)[1] ≈ gradient(x -> sum(f, x), x)[1]
    @test gradient(x -> prod(f(a) for a in x), x)[1] ≈ gradient(x -> prod(f, x), x)[1]
  end

  for op in (+, *)
    @test gradtest(x -> mapreduce(abs2, op, a^2 + 1 for a in x), (7,))
    @test gradtest(x -> mapreduce(sin, op, a^2 + 1 for a in x), (3, 4))
    @test gradtest((x, p, q) -> mapreduce(b -> p[1] * b, op, q[1] * a for a in x), (3, 4), (1,), (1,))
    @test gradient((x, p) -> mapreduce(identity, op, p * a for a in x), [1.0, 2.0], 3.0) ==
          gradient((x, p) -> reduce(op, p * a for a in x), [1.0, 2.0], 3.0)
  end
  @test gradient(x -> mapreduce(abs2, +, a for a in x), Float64[]) == (Float64[],)
  @test_throws EmptyReduceError gradient(x -> mapreduce(a -> a^2, +, a for a in x), Float64[])

  # captured parameters, ranges, nested generators, arrays of arrays
  @test gradient((x, p) -> sum(p * a for a in x), [1.0, 2.0], 3.0) == ([3.0, 3.0], 3.0)
  @test gradient((x, p) -> prod(p * a for a in x), [1.0, 2.0], 3.0) == ([18.0, 9.0], 12.0)
  @test gradient(p -> sum(p * i for i in 1:3), 2.0) == (6.0,)
  @test gradient(p -> prod(p * i for i in 1:3), 2.0) == (72.0,)
  @test gradtest(x -> sum(sum(a * b for b in x) for a in x), (6,))
  @test gradient(vs -> sum(sum(v) for v in vs), [[1.0, 2.0], [3.0, 4.0]])[1] == [[1.0, 1.0], [1.0, 1.0]]

  # other iterators keep the generic path
  @test gradtest(x -> sum(a^2 for a in x if a > 0.5), (4, 3))
  @test gradient(x -> sum(a * b for (a, b) in zip(x, x)), [1.0, 2.0])[1] == [2.0, 4.0]
  @test gradient(x -> sum(a * x for a in (1.0, 2.0)), 1.0) == (3.0,)

  # like Base, empty generators error
  @test_throws EmptyReduceError gradient(x -> sum(a^2 for a in x), Float64[])
  @test_throws EmptyReduceError gradient(x -> prod(a^2 for a in x), Float64[])

  @test hessian(x -> sum(a^2 for a in x), [1.0, 2.0]) ≈ [2.0 0.0; 0.0 2.0]

  # the generic path is quadratic in the length: ~38 MiB for this input
  x = rand(2000)
  for g in (x -> sum(a^2 for a in x), x -> prod(a^2 for a in x), x -> reduce(+, a^2 for a in x),
            x -> reduce(*, a^2 for a in x), x -> mapreduce(abs2, +, a^2 for a in x),
            x -> mapreduce(abs2, *, a^2 for a in x))
    gradient(g, x)
    @test @allocated(gradient(g, x)) < 2^20
  end
end

@testset "foldl, accumulate with init or dims" begin
  # the cotangent of `init` used to be dropped (#1684, #1558)
  @test gradient(p -> last(accumulate(*, [2.0, 3.0]; init=p)), 1.0) == (6.0,)
  @test gradient(p -> foldl(*, [2.0, 3.0]; init=p), 1.0) == (6.0,)
  @test gradient(p -> foldl(*, (2.0, 3.0); init=p), 1.0) == (6.0,)
  @test gradient(v -> foldl(getindex, (1, 2); init=v), [[1.1, 2.2]])[1] == [[0.0, 1.0]]

  op(a, b) = a * b + sin(b)
  for f in (foldl, accumulate)
    @test gradtest((x, p) -> f(op, x; init=p[1]), (5,), (1,))
    @test gradtest((x, p) -> f(op, x; init=p[1]), (2, 3), (1,))
    @test gradtest((x, p) -> f(op, Tuple(x); init=p[1]), (4,), (1,))
    @test gradtest((x, p) -> f((a, b) -> a * b + p[2], x; init=p[1]), (5,), (2,))
    @test gradtest((x, p) -> sum(f((a, b) -> a .* b, x; init=p)), (4,), (2,))
    @test gradtest((x, p) -> sum(first, f((a, b) -> (a[1] * b, a[2] + b), x; init=(p[1], p[2]))), (4,), (2,))
  end

  for d in 1:3, kw in ((dims=d,), (dims=d, init=0.5))
    @test gradtest(x -> accumulate(op, x; kw...), (2, 3, 4))
  end
  @test gradtest((x, p) -> accumulate(op, x; init=p[1], dims=2), (3, 4), (1,))
  @test gradtest((x, p) -> sum(first, accumulate((a, b) -> (a[1] * b, a[2] + b), x; dims=2, init=(p[1], p[2]))), (3, 4), (2,))
  @test gradient(p -> sum(accumulate(op, [1.0 2.0]; dims=3, init=p)), 0.5) == (nothing,)  # Base ignores `init`
  @test gradient((x, p) -> sum(accumulate(op, x; dims=1, init=p)), zeros(0, 3), 1.0) == (zeros(0, 3), nothing)

  # a range iterated only for its length (ChainRules.jl#567)
  K, v = randn(3, 3), randn(3)
  @test all(map(≈, gradient((K, v) -> sum(sum, accumulate((u, _) -> K * u, 1:3; init=v)), K, v),
                   gradient((K, v) -> sum(K * v) + sum(K * K * v) + sum(K * K * K * v), K, v)))

  # `op` runs in order, its pullbacks in reverse order
  fwd, bwd = Float64[], Float64[]
  logged(a, b) = (Zygote.ignore_derivatives(() -> push!(fwd, b)); Zygote.hook(Δ -> (push!(bwd, b); Δ), a * b))
  @test gradient(p -> foldl(logged, [2.0, 3.0]; init=p), 1.0) == (6.0,)
  @test fwd == [2.0, 3.0] && bwd == [3.0, 2.0]

  @test gradient(p -> foldl(*, Float64[]; init=p), 2.0) == (1.0,)
  @test gradient(p -> foldl(*, (); init=p), 2.0) == (1.0,)
  @test gradient(p -> sum(accumulate(*, Float64[]; init=p)), 2.0) == (nothing,)

  @test gradient(x -> foldl(+, x; init=0.0), Float32[1, 2])[1] isa Vector{Float32}
  @test hessian(p -> foldl(*, [2.0, 3.0]; init=p[1]^2), [1.5]) ≈ [12.0;;]
end

@test gradtest(x -> x', rand(5))

@test gradtest(det, (4, 4))
@test gradtest(logdet, map(x -> x*x', (rand(4, 4),))[1])
@test gradtest(x -> logabsdet(x)[1], (4, 4))
@test gradient(det, 2.0)[1] == 1
@test gradient(logdet, 2.0)[1] == 0.5

@testset "getindex" begin
  @test gradtest(x -> x[:, 2, :], (3, 4, 5))
  @test gradtest(x -> x[1:2, 3:4], (3, 4))

  imat = [1 2; 3 4]
  @test gradtest(x -> x[:, imat], (3, 4))
  @test gradtest(x -> x[:, [1, 2, 2]], (3, 4))
  irep = [1 2; 2 2]
  @test gradtest(x -> x[1, irep], (3, 4))

  # https://github.com/invenia/Nabla.jl/issues/139
  x = rand(3)
  z = [1, 2, 3, 3]
  y(x, z) = dot(ones(4), x[z])
  @test gradient(y, x, z) == ([1, 1, 2], nothing)

  # https://github.com/FluxML/Zygote.jl/issues/376
  _, back = Zygote.pullback(x -> x[1] * im, randn(2))
  @test back(1.0)[1] == real([-im, 0]) == [0, 0]

  # _droplike
  @test gradient(x -> sum(inv, x[1, :]'), ones(2, 2)) == ([-1 -1; 0 0],)
  @test gradient(x -> sum(inv, x[1:1, :]'), ones(2, 2)) == ([-1 -1; 0 0],)
  @test gradient(x -> sum(inv, transpose(view(x, 1, :))), ones(2, 2)) == ([-1 -1; 0 0],)

  # https://github.com/FluxML/Zygote.jl/issues/513
  @test gradient(p -> sum(Float32[1, 0] - p), [2, 3]) == ([-1, -1],)
  @test gradient(x -> sum(Float32[1, x] .+ x), 4) == (3.0f0,)

  # Ensure that nothings work with numeric types.
  _, back = Zygote.pullback(getindex, randn(4), [1])
  @test back([nothing]) === nothing

  # Ensure that nothings work with non-numeric types.
  _, back = Zygote.pullback(getindex, [randn(2) for _ in 1:3], [1])
  @test back([nothing]) == nothing
end

@testset "view" begin
  @test gradtest(x -> view(x,:,2,:), (3,4,5))
  @test gradtest(x -> view(x,1:2,3:4), (3,4))
  @test gradtest(x -> view(x,:,[1,2,2]), (3,4))

  # https://github.com/FluxML/Zygote.jl/issues/272
  g(x) = view(x,1:2)[1]
  @test gradient(g, ones(3)) == ([1,0,0],)
end

@testset "eachcol" begin
    @test gradtest(x -> map(sum, eachcol(x)), (3,4))
    @test gradtest(x -> map(sum, eachcol(transpose(x))), (3,4))

    @test gradtest(x -> map(norm, eachcol(x)), (3,4))
    @test gradtest(x -> map(norm, eachrow(x)), (3,4))
    @test gradtest(x -> map(norm, eachslice(x, dims=3)), (3,4,5))

    # some slices may have gradient nothing
    @test gradient(x -> sum(y -> rand()>0.5 ? 0 : first(y), eachcol(x)), rand(3,10))[1] isa Matrix

    # strange errors
    @test_skip gradient(x -> sum(norm, eachcol(x)), [1 2 3; 4 5 6])[1] isa Matrix
    @test_skip gradient(x -> sum(norm, eachcol(x)), rand(3,400))[1] isa Matrix
end

@testset "collect" begin
  @test gradient(x -> sum(inv, collect(x)), (1,2)) === ((-1.0, -1/4),)

  @test gradient(x -> sum(collect(view(x, 1:1))), rand(2)) == ([1,0],)
  @test gradient(x -> sum(inv, collect(view(x', 1,:))), ones(2,2)) == ([-1 0; -1 0],)

  @test gradient(xs -> sum(inv, [x^2 for x in xs]), ones(2)) == ([-2, -2],)

  # adjoint of generators is available and should support generic arrays and iterators
  # generator of array
  @test gradient(p -> sum(collect(p*i for i in [1.0, 2.0, 3.0])), 2.0) == (6.0,)
  # generator of iterator with HasShape
  @test gradient(p -> sum(collect(p*i for (i,) in zip([1.0, 2.0, 3.0]))), 2.0) == (6.0,)
  # generator of iterator with HasLength
  @test gradient(p -> sum(collect(p*i for i in Iterators.take([1.0, 2.0, 3.0], 3))), 2.0) == (6.0,)
  @test gradient(p -> sum(collect(p*i for i in Iterators.take(p*[1.0, 2.0, 3.0], 2))), 2.0) == (12.0,)
  # generator of a number, whose shape is 0-d
  @test gradient(p -> sum(collect(p*i for i in 1.0)), 2.0) == (1.0,)
  @test gradient(p -> sum(collect(p*i for i in fill(1.0))), 2.0)[1] == 1.0
  
  # adjoints for iterators
  @test gradient(x -> sum(collect(Iterators.take([x*i for i in 1:5], 4))), 1.0) == (10.0,)
  @test gradient(x -> sum(collect(Iterators.take([x*i for i in 1:5], 5))), 1.0) == (15.0,)
  @test_broken gradient(sum∘collect, 1.0) == (1.0,) # broken since no generic adjoint
end

@test gradtest(x -> reverse(x), rand(17))
@test gradtest(x -> reverse(x, 8), rand(17))
@test gradtest(x -> reverse(x, 8, 13), rand(17))
@test gradtest(x -> reverse(x, dims=2), rand(17, 42))

@test gradtest(x -> permutedims(x), rand(2))
@test gradtest(x -> permutedims(x), rand(2,3))
@test gradtest(x -> permutedims(x, [3,1,2]), rand(4,5,6))
@test gradtest(x -> PermutedDimsArray(x, (3,1,2)), rand(4,5,6))
let
  y, back = Zygote.pullback(permutedims, randn(3))
  @test first(back(randn(1, 3))) isa Vector
end

@test gradtest(x -> repeat(x; inner=2), rand(5))
@test gradtest(x -> repeat(x; inner=2, outer=3), rand(5))
@test gradtest(x -> repeat(x; inner=(2,2,1), outer=(1,1,3)), rand(5,4,3))
@test gradtest(x -> repeat(x; outer=3), rand(5))
@test gradtest(x -> repeat(x; inner=(2,1), outer=(1,3)), rand(5))
@test gradtest(x -> repeat(x; inner=(2,3)), rand(4,3))
@test gradtest(x -> repeat(x; outer=(2,3)), rand(4,3))
@test gradtest(x -> repeat(x; inner=(2,1,2), outer=(1,3,2)), rand(4,3))  # more counts than dims
@test gradtest(x -> repeat(x; inner=(2,1,3,2), outer=(1,2,1,2)), rand(4,3,2))

@testset "repeat(x; inner, outer) matches the elementwise reference" begin
  function repeat_ref(Δ, x, inner, outer)  # accumulates each element of Δ into its source in x
    Δ′ = zero(x)
    for (dest, val) in pairs(IndexCartesian(), Δ)
      src = [mod1(div(dest[d] - 1, inner[d]) + 1, size(x, d)) for d in 1:ndims(x)]
      Δ′[src...] += val
    end
    Δ′
  end
  for (x, inner, outer) in [
        (rand(5), (2,), (3,)), (rand(5), (2,1), (1,3)), (rand(4,3), (2,3), (3,2)),
        (rand(4,3), (2,1,2), (1,3,2)), (rand(4,3,2), (2,2,1), (1,1,3)),
        (rand(Float32, 4,3), (2,1), (1,2)), (rand(ComplexF64, 4,3), (2,1), (1,2))]
    y, back = Zygote.pullback(x -> repeat(x; inner, outer), x)
    Δ = rand(eltype(y), size(y))
    g = only(back(Δ))
    @test size(g) == size(x)
    @test g ≈ repeat_ref(Δ, x, inner, outer)
  end

  # the keyword arguments given as an integer, a vector or only one of the two
  y, back = Zygote.pullback(x -> repeat(x; inner=[2,1], outer=3), rand(4))
  @test only(back(ones(size(y)))) == fill(6.0, 4)

  # no per-element work: the old scalar loop allocated ~25x the size of the cotangent
  X = rand(100, 100)
  y, back = Zygote.pullback(X -> repeat(X; inner=(2,1), outer=(1,3)), X)
  Δ = ones(size(y))
  back(Δ)
  @test (@allocated back(Δ)) < sizeof(Δ)
end

@test gradtest(x -> repeat(x, 3), rand(5))
@test gradtest(x -> repeat(x, 2, 3), rand(5))
@test gradtest(x -> repeat(x, 5), rand(5,7))
@test gradtest(x -> repeat(x, 3, 2), rand(5,3))

@test gradtest(tr, rand(4, 4))

@testset "fill" begin
  rng, N, M, P = MersenneTwister(123456), 11, 6, 5
  @test gradtest(x->fill(first(x), N), randn(rng, 1))
  @test gradtest(x->fill(first(x), N, M), randn(rng, 1))
  @test gradtest(x->fill(first(x), N, M, P), randn(rng, 1))

  # fill(struct, ...) handled by ChainRules after
  # https://github.com/FluxML/Zygote.jl/pull/1051
  @test gradient(x -> fill(x, 3)[1][1], (1,2)) === ((1.0, nothing),)
  @test gradient(x -> fill(x, 3)[1].a, (a=1, b=2)) == ((a=1.0, b=nothing),)  # 1 not 1.0
end

@testset "circshift" begin
  L = 5
  for D ∈ 1:5, reps ∈ 1:5
    x0 = zeros(ntuple(d->L, D))
    g = gradient(x -> x[1], x0)[1] #Zero shift gradient
    shift = ntuple(_ -> rand(-L:L), D) #Random shift
    @test gradient(x -> circshift(x, shift)[1], x0)[1] == circshift(g, map(-, shift))
  end
end

@testset "dot" begin
  rng = MersenneTwister(123456)
  @test gradtest((x, y)->dot(x[1], y[1]), [randn(rng)], [randn(rng)])
  @test gradtest(dot, randn(rng, 10), randn(rng, 10))
  @test gradtest(dot, randn(rng, 10, 3), randn(rng, 10, 3))
end

@test gradtest(kron, rand(5), rand(3))
@test gradtest(kron, rand(5), rand(3), rand(8))
@test gradtest(kron, rand(5,1), rand(3,1))
@test gradtest(kron, rand(5,1), rand(3,1), rand(8,1))
@test gradtest(kron, rand(5,2), rand(3,2), rand(8,2))
@test gradtest(kron, rand(5), rand(3, 2))
@test gradtest(kron, rand(3, 2), rand(5))

for mapfunc in [map,pmap]
  @testset "$mapfunc" begin
    @test gradtest(xs -> sum(mapfunc(x -> x^2, xs)), rand(2,3))
    @test gradtest((xss...) -> sum(mapfunc((xs...) -> sqrt(sum(xs.^2)), xss...)), [rand(5) for _ in 1:6]...)
    function foo(y)
      bar = (x) -> x*y
      sum(mapfunc(bar, 1:5))
    end
    @test gradtest(foo, 3)
    @test gradient(v -> sum([x for x in v]), [1.1,2.2,3.3]) == ([1, 1, 1],)
  end

  @testset "Tuple adjoint" begin
    x = randn(3)
    _, pb = Zygote.pullback(x -> map(abs2, x), x)
    Δy = randn(3)
    @test first(pb((Δy..., ))) ≈ first(pb(Δy))
  end

  @testset "empty tuples" begin
    out, pb = Zygote.pullback(map, -, ())
    @test pb(out) === (nothing, ())

    out, pb = Zygote.pullback(map, +, (), ())
    @test pb(()) === (nothing, (), ())

    function build_foo(z)
      foo(x) = x * z
      return foo
    end
    out, pb = Zygote.pullback(map, build_foo(5.0), ())
    @test pb(()) === (nothing, ())
  end

  @testset "Vector{Nothing} cotangent" begin
    Δ = Vector{Nothing}(nothing, 5)

    # Unary stateless
    out, pb = Zygote.pullback(map, -, randn(5))
    @test pb(Δ)[2] isa Vector{Nothing}

    # Binary stateless
    out, pb = Zygote.pullback(map, +, randn(5), randn(5))
    @test pb(Δ)[2] isa Vector{Nothing}
    @test pb(Δ)[3] isa Vector{Nothing}

    # Stateful
    function build_foo(z)
      foo(x) = x * z
      return foo
    end
    out, pb = Zygote.pullback(map, build_foo(5.0), randn(5))
    @test pb(Δ)[2] isa Vector{Nothing}
  end
end

# Check that map infers correctly. pmap still doesn't infer.
@testset "map inference" begin
  @testset "$name" for (name, f, ȳ, xs) in [
    ("unary empty vector", sin, Float64[], (Float64[], )),
    ("unary vector", sin, randn(3), (randn(3), )),
    ("unary empty tuple", sin, (), ((), )),
    ("unary tuple", sin, (randn(), randn()), ((randn(), randn()), )),
    ("binary empty vector", +, Float64[], (Float64[], Float64[])),
    ("binary vector", +, randn(2), (randn(2), randn(2))),
    ("binary empty tuple", +, (), ((), ())),
    ("binary tuple", +, (randn(), randn()), ((randn(), randn()), (randn(), randn()))),
  ]
    @inferred Zygote._pullback(Zygote.Context(), map, f, xs...)
    y, pb = Zygote._pullback(Zygote.Context(), map, f, xs...)
    @inferred pb(ȳ)
  end
end

@testset "map and tuples" begin
  # arrays of tuples, ChainRules's Tangent should not escape
  @test gradient(x -> sum(map(first, x)), [(1,2), (3,4)]) == ([(1.0, nothing), (1.0, nothing)],)
  @test gradient(x -> sum(first, x), [(1,2), (3,4)]) == ([(1.0, nothing), (1.0, nothing)],)

  @test gradient(x -> map(+, x, (1,2,3))[1], (4,5,6)) == ((1.0, nothing, nothing),)
  @test gradient(x -> map(+, x, [1,2,3])[1], (4,5,6)) == ((1.0, 0.0, 0.0),)
  @test gradient(x -> map(+, x, (1,2,3))[1], [4,5,6]) == ([1,0,0],)

  # mismatched lengths, should zip
  @test gradient(x -> map(+, x, [1,2,3,99])[1], (4,5,6)) == ((1.0, 0.0, 0.0),)
  @test gradient(x -> map(+, x, [1,2,3])[1], (4,5,6,99)) == ((1.0, 0.0, 0.0, nothing),)
end

@testset "Alternative Pmap Dispatch" begin
    cache_and_map(f,xs...) = pmap(f, CachingPool(workers()), xs...; batch_size = 1)
    @test gradtest(xs -> sum(cache_and_map(x -> x^2, xs)), rand(2,3))
    @test gradtest((xss...) -> sum(cache_and_map((xs...) -> sqrt(sum(xs.^2)), xss...)), [rand(5) for _ in 1:6]...)
    function foo(y)
      bar = (x) -> x*y
      sum(cache_and_map(bar, 1:5))
    end
    @test gradtest(foo, 3)
    @test gradient(v -> sum([x for x in v]), [1.1,2.2,3.3]) == ([1, 1, 1],)
end

@testset "Stateful Map" begin
  s = 0
  f(x) = (s += x)
  @test_broken gradient(x -> sum(f.(x)), 1:10) == (10:-1:1,)
  s = 0
  @test gradient(x -> sum(map(f, x)), 1:10) == (10:-1:1,)
end

@testset "vararg map" begin
  # early stop
    # In Julia 1.4 and earlier, map(*,rand(5),[1,2,3]) is a DimensionMismatch
  @test gradient(x -> sum(map(*,x,[1,2,3])), rand(5)) == ([1,2,3,0,0],)
  @test gradient(x -> sum(map(*,x,(1,2,3))), rand(5)) == ([1,2,3,0,0],)
  @test gradient(x -> sum(map(*,x,[1,2,3])), Tuple(rand(5))) == ((1.0, 2.0, 3.0, nothing, nothing),)

  # mixed shapes
  @test gradient((x,y) -> sum(map(*,x,y)), [1,2,3,4], [1 2; 3 4]) == ([1,3,2,4], [1 3; 2 4])
  @test gradient((x,y) -> sum(map(*,x,y)), [1,2,3], [1 2; 3 4]) == ([1,3,2], [1 3; 2 0])
  @test gradient((x,y) -> sum(map(*,x,y)), (1,2,3), [1 2; 3 4]) == ((1,3,2), [1 3; 2 0])
  @test gradient((x,y) -> sum(map(*,x,y)), [1,2,3,4,5], [1 2; 3 4]) == ([1,3,2,4,0], [1 3; 2 4])
  @test gradient((x,y) -> sum(map(*,x,y)), (1,2,3,4,5), [1 2; 3 4]) == ((1,3,2,4,nothing), [1 3; 2 4])
end

@testset "map: issye 1374" begin
  # The code to reverse iteration in map was very sloppy, could reverse fwd & not reverse, wtf.
  # https://github.com/FluxML/Zygote.jl/issues/1374
  struct Affine1374
    W
    b
  end
  (m::Affine1374)(x) = [sum(x.*r) for r in eachrow(m.W)] + m.b
  m = Affine1374(zeros(3,3), zeros(3,1))
  x = [ 1.0,  2.0,  3.0]
  y = [-1.0, -2.0, -3.0]
  l1374(y,ŷ) = sum(abs2.(y - ŷ))/2
  grads = gradient(m -> l1374(y,m(x)), m)
  @test grads[1].W ≈ [1 2 3; 2 4 6; 3 6 9]
end

@testset "sort" begin
  @test gradtest(sort, 5)
  correct = [
      [2,3,1],
      [1, 2, 3],
      [1,2,3],
      [2,1,3],
      [1,3,2],
      [3,2,1]
  ]
  for i = 1:3
    @test gradient(v->sort(v)[i], [3.,1,2])[1][correct[1][i]] == 1
    @test gradient(v->sort(v)[i], [1.,2,3])[1][correct[2][i]] == 1
    @test gradient(v->sort(v,by=x->x%10)[i], [11,2,99])[1][correct[3][i]] == 1
    @test gradient(v->sort(v,by=x->x%10)[i], [2,11,99])[1][correct[4][i]] == 1
    @test gradient(v->sort(v,rev=true)[i], [3.,1,2])[1][correct[5][i]] == 1
    @test gradient(v->sort(v,rev=true)[i], [1.,2,3])[1][correct[6][i]] == 1
  end
end

@testset "filter" begin
  @test gradtest(xs -> filter(x -> x > 0.5, xs), 20)

  @test gradient(x -> sum(log, filter(iseven, x)), 1:10) ==
    (map(x -> iseven(x) ? 1/x : 0, 1:10),)
  @test gradient(x -> sum(abs2, im .+ filter(iseven, x)), 1:10) ==
    (map(x -> iseven(x) ? 2x : 0, 1:10),)
    # (map(x -> iseven(x) ? 2x+2im : 0, 1:10),)
end

@testset "mean" begin
  @test gradtest(mean, rand(2, 3))

  @test gradtest(x -> mean(x, dims=1), rand(2, 3))
  @test gradtest(x -> mean(x, dims=2), rand(2, 3))
  @test gradtest(x -> mean(x, dims=3), rand(2, 3, 4))

  @test gradtest(x -> mean(x, dims=[1, 2]), rand(2, 3, 4))
end

@testset "var" begin
  @test gradtest(var, rand(2, 3))
  @test gradtest(x -> var(x, dims=1), rand(2, 3))
  @test gradtest(x -> var(x, dims=2), rand(2, 3))
  @test gradtest(x -> var(x, dims=3), rand(2, 3, 4))
  @test gradtest(x -> var(x, dims=[1, 2]), rand(2, 3, 4))


  @test gradtest(x -> var(x, corrected=false), rand(2, 3))
  @test gradtest(x -> var(x, dims=1, corrected=false), rand(2, 3))
  @test gradtest(x -> var(x, dims=2, corrected=false), rand(2, 3))
  @test gradtest(x -> var(x, dims=3, corrected=false), rand(2, 3, 4))
  @test gradtest(x -> var(x, dims=[1, 2], corrected=false), rand(2, 3, 4))

  @test gradtest(x -> var(x, mean=mean(x)), rand(2, 3))
  @test gradtest(x -> var(x, dims=1, mean=mean(x, dims=1)), rand(2, 3))
  @test gradtest(x -> var(x, dims=2, mean=mean(x, dims=2)), rand(2, 3))
  @test gradtest(x -> var(x, dims=3, mean=mean(x, dims=3)), rand(2, 3, 4))
  @test gradtest(x -> var(x, dims=[1, 2], mean=mean(x, dims=[1, 2])), rand(2, 3, 4))

  @test gradtest(x -> var(x, corrected=false, mean=mean(x)), rand(2, 3))
  @test gradtest(x -> var(x, dims=1, corrected=false, mean=mean(x, dims=1)), rand(2, 3))
  @test gradtest(x -> var(x, dims=2, corrected=false, mean=mean(x, dims=2)), rand(2, 3))
  @test gradtest(x -> var(x, dims=3, corrected=false, mean=mean(x, dims=3)), rand(2, 3, 4))
  @test gradtest(x -> var(x, dims=[1, 2], corrected=false, mean=mean(x, dims=[1, 2])), rand(2, 3, 4))
end

@testset "std" begin
  @test gradtest(std, rand(2, 3))
  @test gradtest(x -> std(x, dims=1), rand(2, 3))
  @test gradtest(x -> std(x, dims=2), rand(2, 3))
  @test gradtest(x -> std(x, dims=3), rand(2, 3, 4))
  @test gradtest(x -> std(x, dims=[1, 2]), rand(2, 3, 4))


  @test gradtest(x -> std(x, corrected=false), rand(2, 3))
  @test gradtest(x -> std(x, dims=1, corrected=false), rand(2, 3))
  @test gradtest(x -> std(x, dims=2, corrected=false), rand(2, 3))
  @test gradtest(x -> std(x, dims=3, corrected=false), rand(2, 3, 4))
  @test gradtest(x -> std(x, dims=[1, 2], corrected=false), rand(2, 3, 4))

  @test gradtest(x -> std(x, mean=mean(x)), rand(2, 3))
  @test gradtest(x -> std(x, dims=1, mean=mean(x, dims=1)), rand(2, 3))
  @test gradtest(x -> std(x, dims=2, mean=mean(x, dims=2)), rand(2, 3))
  @test gradtest(x -> std(x, dims=3, mean=mean(x, dims=3)), rand(2, 3, 4))
  @test gradtest(x -> std(x, dims=[1, 2], mean=mean(x, dims=[1, 2])), rand(2, 3, 4))

  @test gradtest(x -> std(x, corrected=false, mean=mean(x)), rand(2, 3))
  @test gradtest(x -> std(x, dims=1, corrected=false, mean=mean(x, dims=1)), rand(2, 3))
  @test gradtest(x -> std(x, dims=2, corrected=false, mean=mean(x, dims=2)), rand(2, 3))
  @test gradtest(x -> std(x, dims=3, corrected=false, mean=mean(x, dims=3)), rand(2, 3, 4))
  @test gradtest(x -> std(x, dims=[1, 2], corrected=false, mean=mean(x, dims=[1, 2])), rand(2, 3, 4))
end

@testset "maximum" begin
  @test gradtest(maximum, rand(2, 3))

  @test gradtest(x -> maximum(x, dims=1), rand(2, 3))
  @test gradtest(x -> maximum(x, dims=2), rand(2, 3))
  @test gradtest(x -> maximum(x, dims=3), rand(2, 3, 4))

  @test gradtest(x -> maximum(x, dims=[1, 2]), rand(2, 3, 4))

  @test gradient(x -> 1 / maximum(x), [1., 2, 3])[1] == [0, 0, -1/9]

  # issue 1224, second order
  f1244(w, x) = sum(maximum((w * x).^2, dims=1))
  g1244(w, x) = sum(gradient(f1244, w, x)[2].^2)
  h1244(w, x) = gradient(g1244, w, x)[2]
  @test h1244([1 2 3; 4 5 6.0], [7,8,9.0]) ≈ [300608, 375760, 450912]
end

@testset "minimum" begin
  @test gradtest(minimum, rand(2, 3))

  @test gradtest(x -> minimum(x, dims=1), rand(2, 3))
  @test gradtest(x -> minimum(x, dims=2), rand(2, 3))
  @test gradtest(x -> minimum(x, dims=3), rand(2, 3, 4))

  @test gradtest(x -> minimum(x, dims=[1, 2]), rand(2, 3, 4))
end

@testset "dropdims" begin
  @test gradtest(x -> dropdims(x, dims = 3), rand(2, 2, 1, 2))
  @test gradtest(x -> dropdims(x, dims = (2, 3)), rand(2, 1, 1, 3))
  @test gradtest(x -> dropdims(x, dims = (1, 2, 3)), rand(1, 1, 1, 3))
end

@testset "$f(::AbstractArray)" for f in (real, conj, imag)
  rng, N = MersenneTwister(123456), 3
  Ts = (Float64, ComplexF64)
  @testset "$f(::Array{$IT})" for IT in Ts
    A = randn(IT, N, N)
    y, back = Zygote.pullback(f, A)
    y2, back2 = Zygote.pullback(x->f.(x), A)
    @test y == y2
    @testset "back(::Array{$BT})" for BT in Ts
      ȳ = randn(BT, N, N)
      @test back(ȳ)[1] == back2(ȳ)[1]
    end
  end
end

@testset "(p)inv" begin
  rng, P, Q = MersenneTwister(123456), 13, 11
  A, B, C = randn(rng, P, Q), randn(rng, P, P), randn(Q, P)
  @test gradtest(pinv, A)
  @test gradtest(inv, B)
  @test gradtest(pinv, C)
  @test gradtest(pinv, B)
  @test gradient(inv, 2.0)[1] == -0.25

  @testset "pinv pullback avoids max(m, n) square temporaries" for sz in ((600, 4), (4, 600))
    Z, back = Zygote.pullback(pinv, randn(rng, sz...))
    Δ = ones(size(Z)...)
    back(Δ)
    @test (@allocated back(Δ)) < 600^2  # an m×m Float64 temporary takes 8m^2 bytes
  end

  @testset "pinv complex $(size(M))" for M in (A, B, C)
    Mi = randn(rng, size(M)...)
    @test gradtest((Mr, Mi) -> (W = pinv(complex.(Mr, Mi)); vcat(vec(real(W)), vec(imag(W)))), M, Mi)
  end
end

@testset "multiplication" begin
  rng, M, P, Q = MersenneTwister(123456), 13, 7, 11
  @testset "matrix-matrix" begin

    @test gradtest(*, randn(rng, M, P), randn(rng, P, Q))
    @test gradtest(*, randn(rng, M, P), randn(rng, P))
    @test gradtest(*, randn(rng, M, 1), randn(rng, 1, Q))
    @test gradtest(*, randn(rng, M), randn(rng, 1, Q))
    @test gradtest(*, randn(rng, 10)', randn(rng, 10))
    @test gradtest(*, randn(rng, 10)', randn(rng, 10))

    let
      y, back = Zygote.pullback(*, randn(rng, M, P), randn(rng, P))
      @test last(back(randn(rng, M))) isa Vector
    end
    let
      y, back = Zygote.pullback(*, randn(rng, M), randn(rng, 1, P))
      @test first(back(randn(rng, M, P))) isa Vector
    end
  end
end
