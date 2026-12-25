using ForwardDiff
using LinearAlgebra
using Zygote: hessian_dual, hessian_reverse, hvp

@testset "hessian: $hess" for hess in [hessian_dual, hessian_reverse]
  @test hess(x -> x[1]*x[2], randn(2)) ≈ [0 1; 1 0]
  @test hess(((x,y),) -> x*y, randn(2)) ≈ [0 1; 1 0]  # original docstring version
  @test hess(x -> sum(x.^3), [1 2; 3 4]) ≈ Diagonal([6, 18, 12, 24])
  @test hess(sin, pi/2) ≈ -1

  @test_throws Exception hess(sin, im*pi)
  @test_throws Exception hess(x -> x+im, pi)
  @test_throws Exception hess(identity, randn(2))
end

@testset "hvp" begin
  f(x) = sum(abs2, x) * sum(sin, x)
  x, v = [0.1 0.3; 0.2 0.4], [0.5 -0.5; 1.0 0.0]
  @test hvp(f, x, v) ≈ reshape(hessian(f, x) * vec(v), size(x))
  @test hvp(((a, b),) -> a^2 * b, (1.0, 2.0), (1.0, 0.0)) == (4.0, 2.0)
  @test hvp(p -> p.a^2 * p.b, (a=1.0, b=2.0), (a=1.0, b=0.0)) == (a=4.0, b=2.0)
  @test hvp(sin, pi / 2, 2.0) ≈ -2.0
  @test hvp(_ -> 1.0, x, v) === nothing
end

# https://github.com/FluxML/Zygote.jl/issues/1794
@testset "differentiating hvp" begin
  f(x) = sum(abs2, x) * x[1]
  x, v = [1.0, 2.0, 3.0], [0.5, -1.0, 2.0]
  y, back = Zygote.pullback(x -> hvp(f, x, v), x)
  @test y isa Vector{Float64}
  @test y ≈ [11.0, 0.0, 7.0]
  @test back(ones(3))[1] ≈ [5.0, -1.0, 5.0]
  @test gradient(v -> sum(hvp(f, x, v)), v)[1] ≈ [16.0, 6.0, 8.0]
  @test gradient(x -> sum(hvp(x -> x[1]^2 * x[2], x, [1.0, 0.0])), [1.0, 2.0])[1] ≈ [2.0, 2.0]
  @test gradient(x -> hvp(x -> x^3, x, 1.0), 2.0)[1] ≈ 6.0
  _, back = Zygote.pullback(hvp, f, x, v)
  @test back(nothing) === nothing

  # a cotangent other than ones, against ForwardDiff over `hvp`
  g(x) = sum(tanh.(x) .* x .^ 2) + prod(x)
  x, v, w = [0.3, -1.2, 0.8, 0.5], [1.0, 0.4, -0.7, 2.0], [-0.6, 1.5, 0.2, 0.9]
  _, ∂x, ∂v = Zygote.pullback(hvp, g, x, v)[2](w)
  @test ∂x ≈ ForwardDiff.gradient(x -> w' * hvp(g, x, v), x)
  @test ∂v ≈ ForwardDiff.gradient(v -> w' * hvp(g, x, v), v)

  # what `f` closes over, such as the weights of a model
  W, x, v = [0.5 -1.0 0.3; 0.2 0.8 -0.4; -0.7 0.1 0.6], [0.4, -0.3, 1.1], [1.0, 2.0, -0.5]
  loss(W) = sum(abs2, hvp(x -> sum(tanh.(W * x)), x, v))
  @test gradient(loss, W)[1] ≈ ForwardDiff.gradient(loss, W)

  # tuples
  t = gradient(t -> sum(hvp(((a, b),) -> a^2 * b^3, t, (1.0, 2.0))), (1.0, 2.0))[1]
  @test collect(t) ≈ ForwardDiff.gradient(a -> sum(hvp(((a, b),) -> a^2 * b^3, (a[1], a[2]), (1.0, 2.0))), [1.0, 2.0])

  p = [1.0, 2.0]
  @test_throws ErrorException gradient(() -> sum(hvp(z -> sum(p .* z .^ 3), [1.0, 1.0], [1.0, 0.0])), Params([p]))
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
  gs = @test_logs (:warn, r"cannot track gradients") Zygote.gradient(y->gradf1218(x,y), y)
  @test_broken gs == ones(5)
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

  # `hessian` with respect to what `f` closes over, and to the cotangent of a constant `jvp`
  gw(a, z) = sin.(a) .* z .^ 2 .+ a .* sum(z)
  h3(a) = sum(abs2, jvp(z -> gw(a, z), x3, w)) + sum(abs2, a .* jvp(g, x3, w))
  h3_ref(a) = sum(abs2, ForwardDiff.derivative(t -> gw(a, x3 .+ t .* w), 0.0)) +
    sum(abs2, a .* ForwardDiff.derivative(t -> g(x3 .+ t .* w), 0.0))
  @test hessian(h3, w) ≈ ForwardDiff.hessian(h3_ref, w)

  # a mutable struct, used twice inside `f` and once outside
  mutable struct VJPWeights
    W::Matrix{Float64}
  end
  W0, z2 = [1.0 2; 3 4], x3[1:2]
  loss(mw) = sum(abs2, vjp(z -> mw.W * sin.(z) .+ mw.W * z, z2, w[1:2])) + sum(mw.W)
  loss_ref(W) = sum(abs2, (cos.(z2) .+ 1) .* (W' * w[1:2])) + sum(W)
  @test gradient(loss, VJPWeights(W0))[1].W ≈ ForwardDiff.gradient(loss_ref, W0)

  @test gradient(c -> real(sum(jvp(z -> c .* z .^ 2, x3, w))), 1.0 + 2.0im)[1] ≈ sum(2 .* x3 .* w)

  # a dropout mask drawn like its input, as `NNlib.dropout` does: the same in the backward pass of `vjp`
  drop(h) = h .* (rand!(similar(h)) .> 0.5)
  a, z, d = 1.5, randn(10, 10), randn(10, 10)  # enough for bulk random draws
  Random.seed!(1); mask = rand(10, 10) .> 0.5
  Random.seed!(1)
  @test jvp(z -> a .* drop(z), z, d) ≈ a .* mask .* d
  Random.seed!(1)
  @test gradient(a -> sum(abs2, vjp(z -> a .* drop(z), z, d)), a)[1] ≈ 2a * sum(abs2, mask .* d)

  @test_deprecated begin
    @test_throws ErrorException gradient(() -> sum(jvp(z -> mlp(m, z), x, v)), Params([m.W1]))
  end
end

@testset "ForwardDiff Jacobian and Hessian closure cotangents" begin
  w = (a=4.0, b=[5.0])
  x = [2.0 3.0]

  jac(w, x) = ForwardDiff.jacobian(x) do z
    b = w.b[1]
    [w.a*z[1]^2 b*z[1]*z[2]; z[2]^2 b*z[1]]
  end
  J, back_jac = pullback(jac, w, x)
  @test J == [16.0 0; 0 6; 15 10; 5 0]
  @test back_jac([2.0 3; 5 7; 11 13; 17 19]) == ((a=8.0, b=[76.0]), [81.0 69.0])

  hess(w, x) = ForwardDiff.hessian(z -> w.a*z[1]^2*z[2] + w.b[1]*z[2]^3, x)
  H, back_hess = pullback(hess, w, x)
  @test H == [24.0 16; 16 90]
  @test back_hess([2.0 3; 5 7]) == ((a=44.0, b=[126.0]), [64.0 226.0])

  # a mutable struct, used twice inside `f` and once outside
  mutable struct JacobianScale
    a::Float64
  end
  (s::JacobianScale)(x) = s.a .* x.^3
  loss(s, x) = s.a + sum(ForwardDiff.jacobian(z -> s(z) .+ s(z), x))
  @test gradient(loss, JacobianScale(4.0), x) == ((a=79.0,), [96.0 144.0])

  # captured arrays of structs
  @test gradient((ps, x) -> sum(ForwardDiff.jacobian(z -> ps[1].a .* z.^3, x)), [(a=4.0,)], x)[1] == [(a=39.0,)]

  # ForwardDiff over Zygote over the rule, after it ran with plain cotangents
  inner(θ) = gradient(W -> sum(θ .* ForwardDiff.jacobian(z -> W * z.^2, [2.0, 3.0])), [1.0 2; 3 4])[1]
  inner([1.0 2; 3 4])
  @test ForwardDiff.jacobian(inner, [1.0 2; 3 4]) ≈ Diagonal([4.0, 4, 6, 6])

  # implicit `Params` keep falling back, with a warning
  W = [1.0 2; 3 4]
  @test_logs (:warn, r"cannot track gradients") match_mode=:any begin
    @test gradient(() -> sum(ForwardDiff.jacobian(z -> W * z.^2, [2.0, 3.0])), Params([W]))[W] === nothing
  end

  random_jac(a, x) = ForwardDiff.jacobian(z -> rand() .* a .* z.^2, x)
  J, back_random = pullback(random_jac, 4.0, x)
  Δ = [2.0 3; 5 7]
  da, dx = back_random(Δ)
  @test da ≈ sum(J .* Δ) / 4
  @test dx ≈ (J[1, 1] / x[1]) .* [2.0 7.0]

  mutating_jac(w, x) = sum(ForwardDiff.jacobian(x) do z
    y = copy(z)
    y[1] = w * z[1]^2
    y
  end)
  @test_logs (:warn, r"falls back to ForwardDiff over ForwardDiff") begin
    @test gradient(mutating_jac, 4.0, [2.0]) == (nothing, [8.0])
  end
end
