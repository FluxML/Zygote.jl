using Zygote, Test, ForwardDiff, FiniteDifferences, Random, LinearAlgebra
using Zygote: nested_gradient, nested_withgradient, hvp

fdgrad(f, args...) = FiniteDifferences.grad(central_fdm(5, 1), f, args...)

approx(a::NamedTuple, b::NamedTuple) = all(k -> approx(a[k], b[k]), keys(b))
approx(a::Tuple, b::Tuple) = all(map(approx, a, b))
approx(::Nothing, b) = isapprox(zero(b), b; atol = 1e-8)
approx(a, b) = isapprox(a, b; rtol = 1e-6)

mlp(m, x) = m.W2 * tanh.(m.W1 * x .+ m.b1) .+ m.b2

Random.seed!(0)
const m = (W1 = randn(3, 2), b1 = randn(3), W2 = randn(1, 3), b2 = randn(1))
const x = randn(2, 4)

@testset "nested_gradient" begin
  g(m, x) = only(nested_gradient(z -> sum(mlp(m, z)), x))
  @test g(m, x) == only(gradient(z -> sum(mlp(m, z)), x))

  pen(m, x) = sum(abs2, g(m, x))
  pen_ref(m, x) = sum(abs2, only(gradient(z -> sum(mlp(m, z)), x)))
  @test approx(gradient(pen, m, x), fdgrad(pen_ref, m, x))

  # only the first gradient is used, so the cotangent of the second is `nothing`
  y = randn(1, 4)
  pen2(m, x, y) = sum(abs2, nested_gradient((a, b) -> sum(mlp(m, a) .* b), x, y)[1])
  pen2_ref(m, x, y) = sum(abs2, gradient((a, b) -> sum(mlp(m, a) .* b), x, y)[1])
  @test approx(gradient(pen2, m, x, y), fdgrad(pen2_ref, m, x, y))

  # third order
  h(x) = sum(nested_gradient(y -> sum(abs2, nested_gradient(z -> sum(sin, z) * sum(z), y)[1]), x)[1] .^ 3)
  x3 = randn(3)
  @test gradient(h, x3)[1] ≈ fdgrad(h, x3)[1] rtol = 1e-5
end

@testset "nested_withgradient" begin
  f(m, z) = sum(abs2, mlp(m, z))
  pen(m, x) = (r = nested_withgradient(z -> f(m, z), x); r.val + sum(abs2, only(r.grad)))
  pen_ref(m, x) = f(m, x) + sum(abs2, only(gradient(z -> f(m, z), x)))
  @test approx(gradient(pen, m, x), fdgrad(pen_ref, m, x))

  # auxiliary output
  aux(m, x) = (r = nested_withgradient(z -> (f(m, z), mlp(m, z)), x); sum(r.val[2]) + sum(abs2, only(r.grad)))
  aux_ref(m, x) = sum(mlp(m, x)) + sum(abs2, only(gradient(z -> f(m, z), x)))
  @test approx(gradient(aux, m, x), fdgrad(aux_ref, m, x))
end

@testset "hvp" begin
  f(x) = sum(abs2, x) * sum(sin, x)
  x0, v = randn(5), randn(5)
  @test hvp(f, x0, v) ≈ hessian(f, x0) * v
  @test all(hvp(((a, b),) -> a^2 * b, (1.0, 2.0), (1.0, 0.0)) .≈ (4.0, 2.0))
  @test hvp(f, 2.0, 1.0) ≈ hessian(f, 2.0)
  @test hvp(_ -> 1.0, x0, v) === nothing
end

@testset "mutation and randomness inside nested_gradient" begin
  function lower(x)  # issue 1497
    L = Zygote.bufferfrom(zeros(eltype(x), 2, 2))
    L[1, 1] = x[1]; L[2, 1] = x[2]; L[2, 2] = x[3]
    return copy(L)
  end
  z0 = randn(3)
  F(w, z) = sum(abs2, lower(w .* z) * [1.0, 2.0])
  pen(w) = sum(nested_gradient(z -> F(w, z), z0)[1])
  w = randn(3)
  @test gradient(pen, w)[1] ≈ fdgrad(w -> sum(gradient(z -> F(w, z), z0)[1]), w)[1] rtol = 1e-6

  # the backward pass sees the same dropout mask as the forward pass
  drop(h) = h .* (rand(size(h)...) .> 0.5)
  Random.seed!(1); mask = rand(3, 4) .> 0.5
  pen_drop(dropout) = m -> sum(abs2, only(nested_gradient(z -> sum(m.W2 * dropout(tanh.(m.W1 * z))), x)))
  ref = gradient(pen_drop(h -> h .* mask), m)[1]
  Random.seed!(1)
  @test approx(gradient(pen_drop(drop), m)[1].W1, ref.W1)
end

@testset "ForwardDiff within Zygote tracks gradients of closures" begin
  pen(m) = sum(abs2, ForwardDiff.gradient(z -> sum(mlp(m, z)), x))
  @test approx(gradient(pen, m)[1], fdgrad(pen, m)[1])

  # derivative of a vector-valued closure, as in a physics-informed loss
  ts = [0.1, 0.5]
  res(m) = sum(t -> sum(abs2, ForwardDiff.derivative(s -> mlp(m, [s, -s]), t) .+ mlp(m, [t, -t])), ts)
  @test approx(gradient(res, m)[1], fdgrad(res, m)[1])

  # Zygote cannot differentiate this closure: fall back to ForwardDiff over ForwardDiff
  c = randn(3)
  mutating(x) = (y = copy(x); y[1] = 2y[1]; sum(c .* y .^ 3))
  fd(x) = sum(abs2, ForwardDiff.gradient(mutating, x))
  x0 = randn(3)
  g = @test_logs (:warn, r"falls back") match_mode = :any gradient(fd, x0)[1]
  @test g ≈ ForwardDiff.gradient(fd, x0)
end
