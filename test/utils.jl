using ForwardDiff
using LinearAlgebra
using Zygote: hessian_dual, hessian_reverse

@testset "hessian: $hess" for hess in [hessian_dual, hessian_reverse]
  @test hess(x -> x[1]*x[2], randn(2)) ≈ [0 1; 1 0]
  @test hess(((x,y),) -> x*y, randn(2)) ≈ [0 1; 1 0]  # original docstring version
  @test hess(x -> sum(x.^3), [1 2; 3 4]) ≈ Diagonal([6, 18, 12, 24])
  @test hess(sin, pi/2) ≈ -1

  @test_throws Exception hess(sin, im*pi)
  @test_throws Exception hess(x -> x+im, pi)
  @test_throws Exception hess(identity, randn(2))
end

@testset "diagonal hessian" begin
  @test diaghessian(x -> x[1]*x[2]^2, [1, pi]) == ([0, 2],)

  # Gradient of ^ may contain log(complex(...)), which interacts badly with Dual below Julia 1.6:
  # julia> log(ForwardDiff.Dual(1,0) + 0im) # ERROR: StackOverflowError:
  # https://github.com/JuliaDiff/ChainRules.jl/issues/525
  # Fixed in 1.6 by: https://github.com/JuliaLang/julia/pull/36030
  xs, y = randn(2,3), rand()
  f34(xs, y) = xs[1] * (sum(xs .^ (1:3)') + y^4)  # non-diagonal Hessian, two arguments

  dx, dy = diaghessian(f34, xs, y)
  @test size(dx) == size(xs)
  @test vec(dx) ≈ diag(hessian(x -> f34(x,y), xs))
  @test dy ≈ hessian(y -> f34(xs,y), y)

  zs = randn(7,13)  # test chunk mode
  @test length(zs) > ForwardDiff.DEFAULT_CHUNK_THRESHOLD
  @test length(zs) % ForwardDiff.DEFAULT_CHUNK_THRESHOLD != 0
  f713(zs) = sum(vec(zs)' .* exp.(vec(zs)))
  @test vec(diaghessian(f713, zs)[1]) ≈ diag(hessian(f713, zs))

  @test_throws Exception diaghessian(sin, im*pi)
  @test_throws Exception diaghessian(x -> x+im, pi)
  @test_throws Exception diaghessian(identity, randn(2))
end

@testset "jacobian(f, args...)" begin
  @test jacobian(identity, [1,2])[1] == [1 0; 0 1]
  @test withjacobian(identity, [1,2]) == (val = [1,2], grad = ([1 0; 0 1],))

  j1 = jacobian((a,x) -> a.^2 .* x, [1,2,3], 1)
  @test j1[1] ≈ Diagonal([2,4,6])
  @test j1[2] ≈ [1, 4, 9]
  @test j1[2] isa Vector

  j2 = jacobian((a,t) -> sum(a .* t[1]) + t[2], [1,2,3], (4,5))  # scalar output is OK
  @test j2[1] == [4 4 4]
  @test j2[1] isa Matrix
  @test j2[2] === nothing  # input other than Number, Array is ignored

  j3 = jacobian((a,d) -> prod(a, dims=d), [1 2; 3 4], 1)
  @test j3[1] ≈ [3 1 0 0; 0 0 4 2]
  @test j3[2] ≈ [0, 0]  # pullback is always Nothing, but array already allocated

  j4 = jacobian([1,2,-3,4,-5]) do xs
    map(x -> x>0 ? x^3 : 0, xs)  # pullback gives Nothing for some elements x
  end
  @test j4[1] ≈ Diagonal([3,12,0,48,0])

  j5 = jacobian((x,y) -> hcat(x[1], y), fill(pi), exp(1))  # zero-array
  @test j5[1] isa Matrix
  @test vec(j5[1]) == [1, 0]
  @test j5[2] == [0, 1]

  @test_throws ArgumentError jacobian(identity, [1,2,3+im])
  @test_throws ArgumentError jacobian(sum, [1,2,3+im])  # scalar, complex

  f6(x,y) = abs2.(x .* y)
  g6 = gradient(first∘f6, [1+im, 2], 3+4im)
  j6 = jacobian((x,y) -> abs2.(x .* y), [1+im, 2], 3+4im)
  @test j6[1][1,:] ≈ g6[1]
  @test j6[2][1] ≈ g6[2]
end

# NOTE: implicit-params tests (`jacobian(loss, ::Params)`) live in test/deprecated.jl

using ForwardDiff

@testset "adjoints of ForwardDiff functions" begin
  f1(x) = ForwardDiff.gradient(x -> sum(exp.(x.+1)), x)
  x1 = randn(3,7)
  @test Zygote.jacobian(f1, x1)[1] ≈ ForwardDiff.jacobian(f1, x1)

  f2(x) = ForwardDiff.jacobian(x -> log.(x[1:3] .+ x[2:4]), x)
  x2 = rand(5) .+ 1
  @test Zygote.jacobian(f2, x2)[1] ≈ ForwardDiff.jacobian(f2, x2)

  f3(x) = sum(ForwardDiff.hessian(x -> sum(x .^2 .* x'), x)[1:4:end])
  x3 = rand(3)
  @test Zygote.gradient(f3, x3)[1] ≈ ForwardDiff.gradient(f3, x3)

  @test gradient(x -> ForwardDiff.derivative(x -> x^4, x), 7) == (4 * 3 * 7^2,)

  f4(x) = ForwardDiff.derivative(x -> [x,x^2,x^3], x)
  @test Zygote.jacobian(f4, pi)[1] ≈ ForwardDiff.derivative(f4, pi)

  # Tests from https://github.com/FluxML/Zygote.jl/issues/769
  f(x) = [2x[1]^2 + x[1],x[2]^2 * x[1]]
  g1(x) = sum(ForwardDiff.jacobian(f,x))
  out,back = Zygote.pullback(g1,[2.0,3.2])
  stakehouse = back(1.0)[1]
  @test typeof(stakehouse) <: Vector
  @test size(stakehouse) == (2,)
  @test stakehouse ≈ ForwardDiff.gradient(g1,[2.0,3.2])

  g2(x) = prod(ForwardDiff.jacobian(f,x))
  out,back = Zygote.pullback(g2,[2.0,3.2])
  @test_skip back(1.0)[1] == ForwardDiff.gradient(g2,[2.0,3.2])  # contains NaN, @adjoint prod isn't careful

  g3(x) = sum(abs2,ForwardDiff.jacobian(f,x))
  out,back = Zygote.pullback(g3,[2.0,3.2])
  @test back(1.0)[1] == ForwardDiff.gradient(g3,[2.0,3.2])
  
  # From https://github.com/FluxML/Zygote.jl/issues/1218
  f1218(x::AbstractVector,y::AbstractVector) = sum(x)*sum(y)
  gradf1218(x,y) = ForwardDiff.gradient(x->f1218(x,y), x)[1]
  x = [0.1]
  y = rand(5)
  @test ForwardDiff.gradient(y->gradf1218(x,y), y) == ones(5)
  # this returns (nothing,) -- now prints a warning
  @test_broken Zygote.gradient(y->gradf1218(x,y), y) == ones(5)
end

using FiniteDifferences: central_fdm, grad, to_vec
using Random
using Zygote: jvp, vjp

@testset "jvp and vjp" begin
  fdgrad(f, args...) = grad(central_fdm(5, 1), f, args...)
  flat(g) = first(to_vec(g))
  mlp(m, x) = m.W2 * tanh.(m.W1 * x .+ m.b1) .+ m.b2
  Random.seed!(0)
  m = (W1 = randn(3, 2), b1 = randn(3), W2 = randn(2, 3), b2 = randn(2))
  x, v, u = randn(2, 4), randn(2, 4), randn(2, 4)
  jvp_ref(m, x, v) = ForwardDiff.derivative(t -> mlp(m, x .+ t .* v), 0.0)
  vjp_ref(m, x, u) = reshape(ForwardDiff.jacobian(z -> mlp(m, z), x)' * vec(u), size(x))

  @test jvp(z -> mlp(m, z), x, v) ≈ jvp_ref(m, x, v)
  @test vjp(z -> mlp(m, z), x, u) ≈ vjp_ref(m, x, u)
  for (op, ref) in ((jvp, jvp_ref), (vjp, vjp_ref))
    pen(m, x, v) = sum(abs2, op(z -> mlp(m, z), x, v))
    pen_ref(m, x, v) = sum(abs2, ref(m, x, v))
    @test flat(gradient(pen, m, x, v)) ≈ flat(fdgrad(pen_ref, m, x, v)) rtol = 1e-6
  end

  # tuples, a scalar, and a cotangent that is partly `nothing`
  f(xs) = (xs[1] * sum(xs[2]), sin.(xs[2]))
  xs, vs = (2.0, [1.0, 2.0]), (0.5, [1.0, -1.0])
  pen_jvp(a, b) = (y = jvp(f, (a, b), vs); y[1]^2 + sum(y[2]))
  pen_jvp_ref(a, b) = (y = ForwardDiff.derivative(t -> [f((a + t * vs[1], b .+ t .* vs[2]))...;], 0.0); y[1]^2 + sum(y[2:3]))
  @test flat(gradient(pen_jvp, xs...)) ≈ flat(fdgrad(pen_jvp_ref, xs...)) rtol = 1e-6
  pen_vjp(a, b) = sum(abs2, vjp(f, (a, b), (1.5, nothing))[2])
  @test flat(gradient(pen_vjp, xs...)) ≈ flat(fdgrad(pen_vjp, xs...)) rtol = 1e-6

  # third order: within `hessian`, and nested
  w, x3 = [0.3, -0.2, 0.5], [0.1, 0.2, 0.3]
  g(z) = sin.(z) .* sum(z)
  h1(x) = sum(abs2, vjp(g, x, w))
  @test hessian(h1, x3) ≈ ForwardDiff.hessian(x -> sum(abs2, ForwardDiff.jacobian(g, x)' * w), x3)
  h2(x) = sum(abs2, jvp(y -> vjp(g, y, w), x, w))
  @test gradient(h2, x3)[1] ≈ fdgrad(h2, x3)[1] rtol = 1e-6

  # the backward pass of `vjp` sees the same dropout mask
  Random.seed!(1); mask = rand(3, 4) .> 0.5
  pen_drop(drop) = m -> sum(abs2, vjp(z -> m.W2 * drop(tanh.(m.W1 * z)), x, u))
  ref = gradient(pen_drop(h -> h .* mask), m)[1]
  Random.seed!(1)
  @test flat(gradient(pen_drop(h -> h .* (rand(size(h)...) .> 0.5)), m)[1]) ≈ flat(ref)

  @test_throws ErrorException gradient(() -> sum(jvp(z -> mlp(m, z), x, v)), Params([m.W1]))
end
