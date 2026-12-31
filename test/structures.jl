using ChainRulesCore: MutableTangent, NoTangent, Tangent
using LinearAlgebra: norm
using Zygote: bufferfrom
using Base.Threads: @spawn

function tasks1(x)
  ch = Channel(Inf)
  put!(ch, x^2) + take!(ch)
end

@test gradient(tasks1, 5) == (20,)

function tasks2(x)
  ch = Channel(0)
  t = @async put!(ch, x^2)
  y = take!(ch)
  wait(t)
  return y
end

@test gradient(tasks2, 5) == (10,)

function tasks3(x)
  ch = Channel(0)
  @sync begin
    @async put!(ch, x^2)
    take!(ch)
  end
end

@test gradient(tasks3, 5) == (10,)

tasks4(x) = fetch(@async x^2)
@test gradient(tasks4, 5) == (10,)

tasks5(x) = fetch(schedule(Task(() -> x^2)))
@test gradient(tasks5, 5) == (10,)

@static if isdefined(Base, :ScopedValues)
  const scoped = Base.ScopedValues.ScopedValue(1.0)
  function with_scope(x)
    y = sin(x)
    Base.ScopedValues.@with(scoped => 2.0, x * scoped[]) + 0 * y
  end
  @test gradient(with_scope, 3.0) == (2.0,)
end

@test Zygote.pullback(Array, [1f0])[1] == [1f0]

@testset "Gradient of a mutable callable" begin
  mutable struct InverseDistanceSurrogate{X,Y,L,U,P}
    x::X
    y::Y
    lb::L
    ub::U
    p::P
  end

  function (surrogate::InverseDistanceSurrogate)(point)
    p = surrogate.p
    d = [norm(point .- surrogate.x[i]) for i in eachindex(surrogate.x)]
    d_min = minimum(d)
    w = (d ./ d_min) .^ (-p)
    return sum(w[i] * surrogate.y[i] for i in eachindex(w)) / sum(w)
  end

  x = collect(range(0.0, 10.0; length = 1000))
  surrogate = InverseDistanceSurrogate(x, x .^ 2, 0.0, 10.0, 1.4)
  @test isapprox(only(gradient(surrogate, 5.0)), 14.000000000001783; rtol = 1e-9)
end

@testset "ChainRules translation of mutable cotangents" begin
  tangent = MutableTangent{Base.RefValue{ComplexF64}}(;
    x = Tangent{ComplexF64}(; re = 2.0, im = NoTangent()),
  )
  @test Zygote.wrap_chainrules_output(tangent) === (; x = (; re = 2.0, im = nothing))
  zero = MutableTangent{Base.RefValue{Float64}}(; x = NoTangent())
  @test Zygote.wrap_chainrules_output(zero) === (; x = nothing)
end

# NOTE: implicit-params test "#300" lives in test/deprecated.jl

struct A594 x::Float64 end

@testset "#594" begin
  f(a,v) = a.x + v
  g(A,V) = sum(f.(A,V))
  X = A594.(randn(2))
  Y = randn(2,2)
  ∇ = gradient(g,X,Y)
  @test ∇[1] == [(x = 2.0,); (x = 2.0,)]
  @test vec(∇[1]) == [(x = 2.0,); (x = 2.0,)]
  @test ∇[2] == [1 1; 1 1]
end

@testset "UnionAll Stackoverflow" begin
  struct M{T,B}
    a::T
    b::B
  end

  m, b = Zygote._pullback(Zygote.Context(), nameof, M)
  @test b(m) === nothing
end

# https://github.com/FluxML/Zygote.jl/issues/1517
struct FewerArgs1517
  x::Float64
  y::Float64
  FewerArgs1517(x) = new(x)  # inner constructor leaves `y` undefined
end

@testset "new with fewer arguments than fields (#1517)" begin
  @test gradient(x -> FewerArgs1517(x).x * 2, 2.0) == (2.0,)
  @test gradient(x -> 3 * FewerArgs1517(x).x, 5.0) == (3.0,)
end

@testset "threads" begin
    function threads1(x)
      ch = Channel(0)
      @sync begin
        @spawn put!(ch, x^2)
        take!(ch)
      end
    end

    @test gradient(threads1, 5) == (10,)

    function threads2(xs)
      n = length(xs)
      chunks = view(xs, 1:n÷2), view(xs, n÷2+1:n)
      p = bufferfrom([0.0, 0.0])
      @sync begin
        for i = 1:2
          @spawn begin
            s = zero(eltype(chunks[i]))
            for j = 1:length(chunks[i])
              s += chunks[i][j]
            end
            p[i] = s
          end
        end
      end
      return p[1]+p[2]
    end

    @test gradient(threads2, [1, 2, 3, 4]) == ([1, 1, 1, 1],)

    # Reductions and broadcasts over tasks gave `nothing`, as the cotangent of each task did (#1836)
    spawned(a) = [@spawn(a * x) for x in 1.0:3.0]
    @test gradient(a -> sum(map(fetch, spawned(a))), 2.0) == (6.0,)
    @test gradient(a -> sum(fetch.(spawned(a))), 2.0) == (6.0,)
    @test gradient(a -> sum(fetch, spawned(a)), 2.0) == (6.0,)
    @test gradient(a -> sum(fetch(t) for t in spawned(a)), 2.0) == (6.0,)
    @test gradient(a -> sum(fetch.([@async(a^2 * x) for x in 1:2])), 2.0) == (12.0,)
    @test gradient(a -> sum(fetch.((@spawn(a), @spawn(2a)))), 2.0) == (3.0,)
    @test gradient(a -> sum(fetch.(spawned(a)) .+ [1.0 2.0]), 2.0) == (12.0,)
    @test gradient(a -> fetch(@spawn sum(fetch.(spawned(a)))), 2.0) == (6.0,)
    @test gradient(a -> (local ts; @sync(ts = spawned(a)); sum(fetch.(ts))), 2.0) == (6.0,)
    function waited(a)
      ch = Channel(Inf)
      ts = [@async(put!(ch, a * x)) for x in 1.0:3.0]
      foreach(wait, ts)
      return take!(ch) + take!(ch) + take!(ch)
    end
    @test gradient(waited, 2.0) == (6.0,)

    # A task fetched twice, or waited on and then fetched: the second gave a `MethodError`
    @test gradient(a -> (ts = spawned(a); sum(fetch.(ts)) + sum(fetch.(ts))), 2.0) == (12.0,)
    @test gradient(a -> (t = @spawn(a^2); fetch(t) + fetch(t)), 2.0) == (8.0,)
    @test gradient(a -> (t = @spawn(a^2); wait(t); fetch(t)), 2.0) == (4.0,)
    @test gradient(a -> (local t; @sync(t = @spawn(a^2)); fetch(t)), 2.0) == (4.0,)

    # The pullback of a task runs once, whatever the order of `fetch` and `wait`. The `put!`
    # pullback takes the gradient out of a channel, so a second run would hang.
    function putfetched(a, order)
      ch = Channel(Inf)
      local y
      if order == :sync
        @sync begin
          t = @spawn (put!(ch, a); 2a)
          y = fetch(t)
        end
      else
        t = @spawn (put!(ch, a); 2a)
        order == :wait_fetch && wait(t)
        y = order == :fetch_twice ? (fetch(t) + fetch(t)) / 2 : fetch(t)
        order == :fetch_wait && wait(t)
      end
      return y + take!(ch)
    end
    @testset "$order" for order in (:sync, :fetch_wait, :wait_fetch, :fetch_twice)
      @test gradient(a -> putfetched(a, order), 2.0) == (3.0,)
    end

    # Each reverse pass runs the pullback of a task again, rather than reusing the first result
    @test Zygote.jacobian(a -> [fetch(@spawn a^2), fetch(@spawn 3a)], 2.0) == ([4.0, 3.0],)
    y, back = Zygote.pullback(a -> fetch(@spawn a^2), 2.0)
    @test back(1.0) == (4.0,)
    @test back(10.0) == (40.0,)
    y, back = Zygote.pullback(a -> (t = @spawn(a^2); fetch(t) + fetch(t)), 2.0)
    @test back(1.0) == (8.0,)
    @test back(2.0) == (16.0,)
    y, back = Zygote.pullback(waited, 2.0)
    @test back(1.0) == (6.0,)
    @test back(2.0) == (12.0,)
end
