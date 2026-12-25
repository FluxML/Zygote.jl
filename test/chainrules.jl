using ChainRulesCore
using ChainRulesTestUtils
using Zygote: ZygoteRuleConfig
using LinearAlgebra
using FillArrays: Fill
using JLArrays: JLArray
using LogExpFunctions: logaddexp
using StaticArrays: SVector

@testset "ChainRules integration" begin
    @testset "ChainRules basics" begin
        cr_inner_demo_rrule_hitcount = Ref(0)
        cr_inner_demo_pullback_hitcount = Ref(0)
        cr_inner_demo(x) = 5x
        function ChainRulesCore.rrule(::typeof(cr_inner_demo), x)
            cr_inner_demo_rrule_hitcount[] += 1
            function cr_inner_demo_pullback(Δx)
                cr_inner_demo_pullback_hitcount[] += 1
                return NoTangent(), 5.0*Δx
            end
            return cr_inner_demo(x), cr_inner_demo_pullback
        end

        function cr_outer_demo(x)
            2 + 10cr_inner_demo(x)
        end

        #

        @testset "gradient inner" begin
            cr_inner_demo_rrule_hitcount[] = 0
            cr_inner_demo_pullback_hitcount[] = 0
            @test (5.0,) == gradient(cr_inner_demo, 11)
            @test cr_inner_demo_rrule_hitcount[] == 1
            @test cr_inner_demo_pullback_hitcount[] == 1
        end

        @testset "gradient outer" begin
            cr_inner_demo_rrule_hitcount[] = 0
            cr_inner_demo_pullback_hitcount[] = 0
            @test (50.0,) == gradient(cr_outer_demo, 11)
            @test cr_inner_demo_rrule_hitcount[] == 1
            @test cr_inner_demo_pullback_hitcount[] == 1
        end

        @testset "pullback inner" begin
            cr_inner_demo_rrule_hitcount[] = 0
            cr_inner_demo_pullback_hitcount[] = 0
            y, pb = pullback(cr_inner_demo, 11)
            @test y == 55
            @test cr_inner_demo_rrule_hitcount[] == 1
            @test cr_inner_demo_pullback_hitcount[] == 0
            @test pb(1)==(5.0,);
            @test pb(2)==(10.0,);
            @test pb(3)==(15.0,);
            @test cr_inner_demo_pullback_hitcount[] == 3
            @test cr_inner_demo_rrule_hitcount[] == 1
        end
    end

    @testset "Multiple output single input" begin
        simo_rrule_hitcount = Ref(0)
        simo_pullback_hitcount = Ref(0)
        simo(x) = (5x, 7x)
        function ChainRulesCore.rrule(::typeof(simo), x)
            simo_rrule_hitcount[] += 1
            function simo_pullback((Δa, Δb))
                simo_pullback_hitcount[] += 1
                return NoTangent(), 5*Δa + 7*Δb
            end
            return simo(x), simo_pullback
        end

        simo_outer(x) = sum(simo(x))

        simo_rrule_hitcount[] = 0
        simo_pullback_hitcount[] = 0
        @test (12,) == Zygote.gradient(simo_outer, π)
        @test simo_rrule_hitcount[] == 1
        @test simo_pullback_hitcount[] == 1
    end

    @testset "multiple input, Single output" begin
        miso_rrule_hitcount = Ref(0)
        miso_pullback_hitcount = Ref(0)
        miso(a, b) = 5a + 7b
        function ChainRulesCore.rrule(::typeof(miso), a, b)
            miso_rrule_hitcount[] += 1
            function miso_pullback(Δy)
                miso_pullback_hitcount[] += 1
                return NoTangent(), 5Δy , 7Δy
            end
            return miso(a, b), miso_pullback
        end


        miso_outer(x) = miso(100x, 10x)

        miso_rrule_hitcount[] = 0
        miso_pullback_hitcount[] = 0
        @test (570,) == Zygote.gradient(miso_outer, π)
        @test miso_rrule_hitcount[] == 1
        @test miso_pullback_hitcount[] == 1
    end

    @testset "multiple input multiple output" begin
        mimo_rrule_hitcount = Ref(0)
        mimo_pullback_hitcount = Ref(0)
        mimo(a, b) = (5a + 7b, 100a, 10b)
        function ChainRulesCore.rrule(::typeof(mimo), a, b)
            mimo_rrule_hitcount[] += 1
            function mimo_pullback((Δx, Δy, Δz))
                mimo_pullback_hitcount[] += 1
                return NoTangent(), 5Δx + 100Δy , 7Δx + 10Δz
            end
            return mimo(a, b), mimo_pullback
        end

        mimo_rrule_hitcount[] = 0
        mimo_pullback_hitcount[] = 0
        _, pb = Zygote.pullback(mimo, π, 2π)
        @test (105, 17) == pb((1, 1, 1))
        @test mimo_rrule_hitcount[] == 1
        @test mimo_pullback_hitcount[] == 1

        mimo_outer(x) = sum(mimo(x, x))

        mimo_rrule_hitcount[] = 0
        mimo_pullback_hitcount[] = 0
        @test (122,) == gradient(mimo_outer, π)
        @test mimo_rrule_hitcount[] == 1
        @test mimo_pullback_hitcount[] == 1
    end

    @testset "all AbstractZero partials" begin
        # while ChainRules always has a partial for every input, Zygote combined them all
        # to a single `nothing` if they are all zero-like.

        not_diff_eg(x, i) = [10, 20][i]
        function ChainRulesCore.rrule(::typeof(not_diff_eg), x, i)
            function not_diff_eg_pullback(Δ)
                return NoTangent(), ZeroTangent(), NoTangent()
            end
            return not_diff_eg(x, i), not_diff_eg_pullback
        end


        _, pb = Zygote.pullback(not_diff_eg, 10.4, 2)
        @test pb(1.2) === nothing
    end

    @testset "nested AD hitting identity(::Tuple) pullback" begin
        # This is is  a particularly fiddly case.
        # Its kind of a simplified version of `sin'''(0.5)` but different in some places.

        f(x) = tuple(x, 2x, 3x)

        function g(y)
            a1, pb1 = Zygote.pullback(f, π)
            pb1((y,0,0))
        end

        @test (1,) == g(1)

        function h(n)
            a2, pb2 = Zygote.pullback(g, 1)
            pb2(n)
        end

        @test (1,) == h(1)


        @test begin
            a3, pb3 = Zygote.pullback(h, 1)
            ((1,),) == pb3(1)
        end
    end

    @testset "kwargs" begin
        kwfoo_rrule_hitcount = Ref(0)
        kwfoo_pullback_hitcount = Ref(0)
        kwfoo(x; k=10) = x + k
        function ChainRulesCore.rrule(::typeof(kwfoo), x; k=10)
            kwfoo_rrule_hitcount[] += 1
            function kwfoo_pullback(Δy)
                kwfoo_pullback_hitcount[] += 1
                return NoTangent(), Δy
            end
            return kwfoo(x; k=k), kwfoo_pullback
        end


        kwfoo_outer_unused(x) = kwfoo(x)
        kwfoo_outer_used(x) = kwfoo(x; k=-15)

        @testset "$outer" for outer in (kwfoo_outer_used, kwfoo_outer_unused)
            kwfoo_rrule_hitcount[] = 0
            kwfoo_pullback_hitcount[] = 0
            @test (1,) == Zygote.gradient(outer, π)
            @test kwfoo_rrule_hitcount[] == 1
            @test kwfoo_pullback_hitcount[] == 1
        end
    end

    @testset "kwarg, with all AbstractZero partials" begin
        # while ChainRules always has a partial for every input, Zygote combined them all
        # to a single `nothing` if they are all zero-like.

        not_diff_kw_eg(x, i; kw=1.0) = [10, 20][i]
        function ChainRulesCore.rrule(::typeof(not_diff_kw_eg), x, i; kwargs...)
            function not_diff_kw_eg_pullback(Δ)
                return NoTangent(), ZeroTangent(), NoTangent()
            end
            return not_diff_kw_eg(x, i; kwargs...), not_diff_kw_eg_pullback
        end


        @test (nothing,) == Zygote.gradient(x->not_diff_kw_eg(x, 2), 10.4)
        @test (nothing,) == Zygote.gradient(x->not_diff_kw_eg(x, 2; kw=2.0), 10.4)
    end

    @testset "Type only rrule" begin
        struct StructForTestingTypeOnlyRRules{T}
            x::T
        end
        StructForTestingTypeOnlyRRules() = StructForTestingTypeOnlyRRules(1.0)

        function ChainRulesCore.rrule(P::Type{<:StructForTestingTypeOnlyRRules})
            # notice here we mess with the primal doing 2.0 rather than 1.0, this is for testing purposes
            # and also because apparently people actually want to do this. Weird, but 🤷
            # https://github.com/SciML/SciMLBase.jl/issues/69#issuecomment-865639754
            P(2.0),  _ -> (NoTangent(),)
        end

        @assert StructForTestingTypeOnlyRRules().x == 1.0
        aug_primal_val, _ = Zygote.pullback(x->StructForTestingTypeOnlyRRules(), 1.2)
        @test aug_primal_val.x == 2.0
    end

    @testset "@opt_out" begin
        oout_id(x) = x
        oout_id_rrule_hitcount = Ref(0)
        function ChainRulesCore.rrule(::typeof(oout_id), x::Any)
            oout_id_rrule_hitcount[] += 1
            oout_id_pullback(ȳ) = (NoTangent(), ȳ)
            return oout_id(x), oout_id_pullback
        end

        @opt_out ChainRulesCore.rrule(::typeof(oout_id), x::AbstractArray)

        # Hit one we haven't opted out
        oout_id_rrule_hitcount[] = 0
        oout_id_outer(x) = sum(oout_id(x))
        @test (1.0,) == Zygote.gradient(oout_id_outer, π)
        @test oout_id_rrule_hitcount[] == 1

        # make sure don't hit the one we have opted out
        oout_id_rrule_hitcount[] = 0
        @test ([1.0],) == Zygote.gradient(oout_id_outer, [π])
        @test oout_id_rrule_hitcount[] == 0

        # Now try opting out After we have already used it
        @opt_out ChainRulesCore.rrule(::typeof(oout_id), x::Real)
        oout_id_rrule_hitcount[] = 0
        @test (1.0,) == Zygote.gradient(oout_id_outer, π)
        @test oout_id_rrule_hitcount[] == 0
    end

    # https://github.com/FluxML/Zygote.jl/issues/1759
    @testset "rrule defined after first use" begin
        late_rule(x) = 2x
        late_rule_outer(x) = late_rule(x) + 1
        late_configured_rule(x) = 2x
        @test gradient(late_rule, 1.0) == (2.0,)
        @test gradient(late_rule_outer, 1.0) == (2.0,)
        @test gradient(late_configured_rule, 1.0) == (2.0,)

        ChainRulesCore.rrule(::typeof(late_rule), x) = late_rule(x), Δ -> (NoTangent(), 100Δ)
        ChainRulesCore.rrule(::ZygoteRuleConfig, ::typeof(late_configured_rule), x) =
            late_configured_rule(x), Δ -> (NoTangent(), 100Δ)
        @test gradient(late_rule, 1.0) == (100.0,)
        @test gradient(late_rule_outer, 1.0) == (100.0,)
        @test gradient(late_configured_rule, 1.0) == (100.0,)

        a = 2.0
        scale(x) = a * x
        sum_scale(x) = sum(scale, x)
        @test gradient(sum_scale, [1.0]) == ([2.0],)
        ChainRulesCore.rrule(::ZygoteRuleConfig, ::typeof(sum), ::typeof(scale), x::AbstractArray) =
            sum(scale, x), Δ -> (NoTangent(), NoTangent(), fill(100Δ, size(x)))
        @test gradient(sum_scale, [1.0]) == ([100.0],)

        struct FirstIndex end
        Base.to_index(::FirstIndex) = 1
        read_first(x) = x[FirstIndex()]
        view_first(x) = sum(view(x, FirstIndex()))
        @test gradient(read_first, [1.0]) == ([1.0],)
        @test gradient(view_first, [1.0]) == ([1.0],)
        ChainRulesCore.rrule(::typeof(getindex), x::Vector, i::FirstIndex) =
            x[i], Δ -> (NoTangent(), fill(100Δ, size(x)), NoTangent())
        ChainRulesCore.rrule(::ZygoteRuleConfig, ::typeof(view), x::Vector, i::FirstIndex) =
            view(x, i), Δ -> (NoTangent(), fill(200 * only(Δ), size(x)), NoTangent())
        @test gradient(read_first, [1.0]) == ([100.0],)
        @test gradient(view_first, [1.0]) == ([200.0],)
    end

    # issue #1204
    @testset "NotImplemented" begin
        f_notimplemented(x) = x
        @scalar_rule f_notimplemented(x) @not_implemented("not implemented :(")
        @test Zygote.gradient(f_notimplemented, 0.1) === (nothing,)
        @test Zygote.gradient(x -> f_notimplemented(x[1]), 0.1) === (nothing,)
        if isdefined(Base, :only)
            @test Zygote.gradient(x -> f_notimplemented(only(x)), (0.1,)) === (nothing,)
            @test Zygote.gradient(x -> f_notimplemented(only(x)), [0.1]) === (nothing,)
        end
    end

    @testset "scalar rules in broadcasts (#1814)" begin
        guarded(x) = iszero(x) ? zero(x) : x^2 / x
        @scalar_rule guarded(x) one(x)
        x = [0.0, 0.5]
        # JLArrays take the path of GPU broadcasts, with nested ones fused
        for A in (identity, JLArray), T in (Float64, Float32)
            xA = A(T.(x))
            y, (dx,) = withgradient(x -> sum(guarded.(x)), xA)
            @test y === T(0.5)
            @test dx isa typeof(xA) && Array(dx) == [1, 1]
            y, (dx,) = withgradient(x -> sum(2 .* guarded.(x .* x) .+ x), xA)
            @test y === T(1)
            @test dx isa typeof(xA) && Array(dx) == [1, 3]
        end

        # rules that aren't the derivative, to tell which is used
        scaled(x, y) = x * y
        @scalar_rule scaled(x, y) (10y, 100x)
        handwritten(x) = x^2
        ChainRulesCore.rrule(::typeof(handwritten), x::Real) =
            x^2, Δ -> (NoTangent(), @thunk(100.0 * Δ))
        configured(x) = x^2
        ChainRulesCore.rrule(::RuleConfig{>:HasReverseMode}, ::typeof(configured), x::Real) =
            x^2, Δ -> (NoTangent(), 100Δ)
        for A in (identity, JLArray)
            x, y = A([1.0, 2.0]), A([3.0, 4.0])
            @test map(Array, gradient((x, y) -> sum(scaled.(x, y)), x, y)) == ([30, 40], [100, 200])
            dx, dy = gradient((x, y) -> sum(scaled.(x, y)), x, 3.0)
            @test Array(dx) == [30, 30] && dy == 300
            @test Array(gradient(x -> sum(scaled.(x, 3)), x)[1]) == [30, 30]
            @test Array(gradient(x -> sum(configured.(x)), x)[1]) == [100, 100]
            # the rule's `Float64` doesn't leak
            y, (dx,) = withgradient(x -> sum(handwritten.(x)), A([1f0, 2f0]))
            @test y === 5f0
            @test eltype(dx) == Float32 && Array(dx) == [100, 100]
        end

        # integer values stay so
        halved(x) = 2x
        ChainRulesCore.rrule(::typeof(halved), x::Real) = 2x, Δ -> (NoTangent(), Δ / 2)
        y, back = pullback(x -> halved.(x), [1, 2])
        @test y isa Vector{Int} && y == [2, 4]
        @test back([1.0, 1.0]) == ([0.5, 0.5],)

        # complex, neither holomorphic nor real-valued
        mixed(z, x) = conj(z) * x
        ChainRulesCore.rrule(::typeof(mixed), z::Complex, x::Real) =
            conj(z) * x, Δ -> (NoTangent(), 10 * conj(Δ) * x, 10 * real(conj(Δ) * conj(z)))
        z, x, Δ = [1.0 + 2im, 3.0 - 1im], [2.0, -1.0], [1.0 - 1im, 2.0 + 3im]
        y, back = pullback((z, x) -> mixed.(z, x), z, x)
        @test y == conj.(z) .* x
        dz, dx = back(Δ)
        @test dz ≈ 10 .* conj.(Δ) .* x
        @test dx ≈ 10 .* real.(conj.(Δ) .* conj.(z))

        # a rule defined later, and an opted out one
        late(x) = x^2
        glate(x) = gradient(x -> sum(late.(x)), x)[1]
        @test glate([1.0, 2.0]) == [2, 4]
        ChainRulesCore.rrule(::typeof(late), x::Real) = late(x), Δ -> (NoTangent(), 100Δ)
        @test glate([1.0, 2.0]) == [100, 100]
        ChainRulesCore.@opt_out rrule(::typeof(late), x::Float64)
        @test glate([1.0, 2.0]) == [2, 4]

        # ChainRules' own, where ForwardDiff's derivative is `NaN`
        @test gradient((x, y) -> sum(hypot.(x, y)), [0.0, 3.0], [0.0, 4.0])[1] ≈ [0, 0.6]

        # without cotangents, the backward pass ends there
        rounded(x) = round(x)
        @scalar_rule rounded(x) true
        constant(x) = x^2
        @non_differentiable constant(::Any)
        for A in (identity, JLArray)
            x = A([0.3, 1.7])
            @test Array(gradient(x -> sum(rounded.(x)), x)[1]) == [1, 1]
            @test gradient(x -> sum(constant.(x)), x) == (nothing,)
            @test gradient(x -> sum(abs2, constant.(x)), complex(x)) == (nothing,)
            @test gradient(x -> sum(floor.(x)), x) == (nothing,)
        end

        # a function that `Dual`s make type unstable
        y, (dx,) = withgradient(x -> sum((x -> x > 0 ? x : 0.0).(x)), [-1.0, 2.0])
        @test y === 2.0
        @test something.(dx, 0.0) == [0, 1]

        @test Zygote.hessian(x -> sum(guarded.(x) .^ 2), [0.5, 1.0]) ≈ [2 0; 0 2]
    end

    @testset "functions without a scalar rule are inlined in broadcasts (#1844)" begin
        huber(e, δ) = ifelse(e < δ, e * e / 2, δ * (e - δ / 2))
        code, _ = only(code_typed(Zygote.dual_function(huber), (Float32, Float32)))
        @test !any(ex -> Meta.isexpr(ex, :invoke), code.code)
        @test gradient(e -> sum(huber.(e, 0.5f0)), [0.2f0, 2f0]) == ([0.2f0, 0.5f0],)
    end

    # https://github.com/FluxML/Zygote.jl/issues/1234
    @testset "rrule lookup ambiguities" begin
      @testset "unconfigured" begin
        f_ambig(x, y) = x + y
        ChainRulesCore.rrule(::typeof(f_ambig), x::Int, y) = x + y, _ -> (0, 0)
        ChainRulesCore.rrule(::typeof(f_ambig), x, y::Int) = x + y, _ -> (0, 0)

        @test_throws MethodError pullback(f_ambig, 1, 2)
      end
      @testset "configured" begin
        h_ambig(x, y) = x + y
        ChainRulesCore.rrule(::ZygoteRuleConfig, ::typeof(h_ambig), x, y) = x + y, _ -> (0, 0)
        ChainRulesCore.rrule(::RuleConfig, ::typeof(h_ambig), x::Int, y::Int) = x + y, _ -> (0, 0)

        @test_throws MethodError pullback(h_ambig, 1, 2)
      end
    end
end

struct Moments{T}; μ::T; σ::T; end
struct Moments32; μ::Float32; σ::Float32; end
moments(μ, σ) = Moments(μ, σ)
logdensity(d, y) = -abs2((y - d.μ) / d.σ) / 2
momentsrule(d, y) = d.μ^2 * y + d.σ
ChainRulesCore.rrule(::typeof(momentsrule), d::Moments, y) =  # not the derivative, to tell if it is used
  momentsrule(d, y), Δ -> (NoTangent(), Tangent{typeof(d)}(μ = 100Δ, σ = 10Δ), 7Δ)

# JLArrays take the path of GPU broadcasts, in forward mode, which leaked its `Dual`s here. #1116
@testset "GPU broadcasts of structs" begin
  same(a, b) = b === nothing ? a === nothing || iszero(a) : a ≈ b
  same(a::Union{Tuple, NamedTuple}, b::Union{Tuple, NamedTuple}) = keys(a) == keys(b) && all(map(same, Tuple(a), Tuple(b)))
  same(a::JLArray, b::Array) = all(map(same, Array(a), b))
  jl(x) = x isa Array ? JLArray(x) : x
  μ, σ, y = Float32[0.1, 0.2, 0.3], Float32[0.5, 0.7, 0.9], Float32[1, 2, 3]
  z = ComplexF32[1 + 2im, 3 - im, -im]
  shift(d, v, s) = Moments(d.μ + v * s, d.σ)
  for (f, args...) in [
      ((μ, σ, y) -> (d = moments.(μ, σ); sum(logdensity.(d, y))), μ, σ, y),
      ((μ, z) -> (d = ((μ, z) -> (a = (z, 2), b = Moments(SVector(μ, 2μ), SVector(μ, 1)))).(μ, z);
                  sum((d -> abs2(d.a[1]) * d.a[2] * sum(d.b.μ .* d.b.σ)).(d))), μ, z),
      # fields that must be of one type
      ((d, y, s) -> sum(d -> d.μ^2 * d.σ, shift.(d, y', s)), Moments.(μ, σ), y, 0.1f0),
      # other arguments than arrays of the size of the output, and a captured variable
      ((r, a, c, y) -> sum(((r, a, y) -> logdensity(r, y) * a.μ * c.σ).(Ref(r), a, y)),
       Moments(1f0, 2f0), [Moments(5f0, 6f0)], Moments(7f0, 8f0), y),
      ((μ, σ, y) -> sum(momentsrule.(Moments.(μ, σ), y)), μ, σ, y),
    ]
    @test all(map(same, gradient(f, map(jl, args)...), gradient(f, args...)))
  end

  d, back = pullback((μ, σ) -> moments.(μ, σ), jl(μ), jl(σ))
  @test d isa JLArray{Moments{Float32}} && Array(d) == moments.(μ, σ)
  for Δ in (Moments(1f0, 2f0), (μ = 1f0, σ = 2f0), Tangent{Moments}(μ = 1f0, σ = 2f0))
    @test map(Array, @inferred(back(jl(fill(Δ, 3))))) == (ones(3), fill(2, 3))
  end
  @test map(Array, back(jl(fill((μ = nothing, σ = 2f0), 3)))) == (zeros(3), fill(2, 3))
  @test map(Array, back(jl(fill((μ = Inf32, σ = 2f0), 3)))) == (fill(Inf, 3), fill(2, 3))
  @test_throws "cannot pull back a cotangent" back(jl(ones(Float32, 3)))
  @test gradient(μ -> sum(d -> d.σ, (μ -> Moments(μ > 0.1f0, true)).(μ)), jl(μ)) == (nothing,)

  # no spurious zero, as if the node had no input with a partial, when fused
  @test Array(gradient(μ -> sum((d -> sqrt(d.μ)).(moments.(μ .* 1, 1f0))), jl([0f0]))[1]) == [Inf]

  # fields that can't hold `Dual`s
  d, back = pullback(μ -> Moments32.(μ, 1f0), jl(μ))
  @test Array(d) == Moments32.(μ, 1f0)
  @test_throws "cannot differentiate the broadcast" back(jl(fill((μ = 1f0, σ = 1f0), 3)))
  @test (@test_logs (:warn, r"x\.μ, x\.σ") gradient(d -> sum(d -> d.μ * d.σ, d), d)) == (nothing,)
  d = jl(Union{Nothing, Moments{Float32}}[Moments(1f0, 2f0), nothing])
  @test (@test_logs (:warn, r"of several types") gradient(d -> sum(d -> d === nothing ? 0f0 : d.μ, d), d)) == (nothing,)
end

@testset "ChainRulesCore.rrule_via_ad" begin
    @testset "basic" begin
        # Not marked as tests since perhaps ZeroTangent would be better.
        rrule_via_ad(ZygoteRuleConfig(), round, 2.2)[2](1) == (NoTangent(), 0.0)
        # But test_rrule is happy:
        test_rrule(ZygoteRuleConfig(), round, 2.2; rrule_f=rrule_via_ad)

        test_rrule(ZygoteRuleConfig(), vcat, rand(3), rand(4); rrule_f=rrule_via_ad)
        test_rrule(ZygoteRuleConfig(), getindex, rand(5), 3; rrule_f=rrule_via_ad)
    end

    @testset "kwargs" begin
        test_rrule(
            ZygoteRuleConfig(), sum, [1.0 2; 3 4];
            rrule_f=rrule_via_ad, check_inferred=false, fkwargs=(;dims=1)
        )
    end

    @testset "struct" begin
        struct Foo
            x
            y
        end
        makefoo(a, b) = Foo(a, b)
        sumfoo(foo) = foo.x + foo.y


        test_rrule(
            ZygoteRuleConfig(), sumfoo, Foo(1.2, 2.3); rrule_f=rrule_via_ad, check_inferred=false
        )
        test_rrule(
            ZygoteRuleConfig(), makefoo, 1.0, 2.0;
            rrule_f=rrule_via_ad, check_inferred=false
        )
    end

    @testset "tuples/namedtuples" begin
        my_tuple(a, b, c) = (a+b, b+c)
        my_namedtuple(a, b, c) = (a=a, b=b, c=0.0)

        test_rrule(
            ZygoteRuleConfig(), my_tuple, 1., 2., 3.; rrule_f=rrule_via_ad
        )
        test_rrule(
            ZygoteRuleConfig(), my_namedtuple, 1., 2., 3.; rrule_f=rrule_via_ad
        )
        test_rrule(
            ZygoteRuleConfig(), my_namedtuple, 1., (2.0, 2.4), 3.; rrule_f=rrule_via_ad
        )
        test_rrule(
            ZygoteRuleConfig(), sum, (1.0, 2.0, 3.0); rrule_f=rrule_via_ad, check_inferred=false
        )
        test_rrule(
            ZygoteRuleConfig(), sum, (a=1.0, b=2.0); rrule_f=rrule_via_ad, check_inferred=false
        )
        # There is at present no rrule for sum(::Tuple), so those are testing zygote directly.
    end

    @testset "arrays" begin
        nada(x, y) = 1.0
        test_rrule(ZygoteRuleConfig(), nada, rand(3), rand(2,3); rrule_f=rrule_via_ad)
        test_rrule(ZygoteRuleConfig(), +, rand(3), rand(3); rrule_f=rrule_via_ad)
        test_rrule(ZygoteRuleConfig(), *, rand(1, 3), rand(3); rrule_f=rrule_via_ad)
    end

    @testset "rules which call rrule_via_ad" begin
        # since cbrt has a rule, this will test the shortcut:
        test_rrule(ZygoteRuleConfig(), sum, cbrt, randn(5))
        test_rrule(ZygoteRuleConfig(), sum, cbrt, randn(5); rrule_f=rrule_via_ad)

        # but x -> cbrt(x) has no rule, so will be done by Zygote
        # increased tolerances because these are occasionally flaky at rtol=1e-9
        test_rrule(ZygoteRuleConfig(), sum, x -> cbrt(x), randn(5); rtol=1e-8)
        test_rrule(ZygoteRuleConfig(), sum, x -> cbrt(x), randn(5); rtol=1e-8,
                   rrule_f=rrule_via_ad)
    end

    # See https://github.com/FluxML/Zygote.jl/issues/1078
    @testset "ProjectTo{AbstractArray}(::Tangent{Any})" begin
        X = UpperHessenberg(randn(5, 5))
        dX = Tangent{Any}(element=randn(5, 5))
        @test ProjectTo(X)(dX) === dX
    end
end

@testset "FastMath support" begin
    @test gradient(2.0) do x
      @fastmath x^2.0
    end == (4.0,)

    @test gradient(2) do x
      @fastmath log(x)
    end == (1/2,)
end

@testset "zygote2differential inference" begin
    @test @inferred(Zygote.z2d(1.0, 2.0)) isa Real
    @test @inferred(Zygote.z2d([1,2,3], [4,5,6])) isa Vector
    @test @inferred(Zygote.z2d((1, 2.0, 3+4im), (5, 6.0, 7+8im))) isa Tangent{<:Tuple}

    # Below Julia 1.7, these need a @generated version to be inferred:
    @test @inferred(Zygote.z2d((re=1,), 3.0+im)) isa Tangent{ComplexF64}
    @test @inferred(Zygote.z2d((re=1, im=nothing), 3.0+im)) isa Tangent{ComplexF64}

    # collapse nothings
    @test @inferred(Zygote.z2d((nothing,), (1,))) === NoTangent()
    @test @inferred(Zygote.z2d((nothing, nothing), (1,2))) === NoTangent()

    # To test the generic case, we need a struct within a struct.
    nested = Tangent{Base.RefValue{ComplexF64}}(; x=Tangent{ComplexF64}(; re=1, im=NoTangent()),)
    @test @inferred(Zygote.z2d((; x=(; re=1)), Ref(3.0+im))) == nested
    @test @inferred(Zygote.z2d((; x=(; re=nothing)), Ref(3.0+im))) === NoTangent()

    x = (c = (a = randn(3,3), b = rand(3)), d = randn(5))
    z2d_compiled = Zygote.z2d(x, x)
    z2d_fallback = Zygote._z2d_struct_fallback(x, x)
    @test z2d_compiled.d === z2d_fallback.d
    @test z2d_compiled.c.a === z2d_fallback.c.a
    @test z2d_compiled.c.b === z2d_fallback.c.b
end

@testset "ChainRules translation" begin
    @test Zygote.wrap_chainrules_input(nothing) == ZeroTangent()
    @test Zygote.wrap_chainrules_input((nothing,)) == ZeroTangent()
    @test Zygote.wrap_chainrules_input([nothing]) == ZeroTangent()
    @test Zygote.wrap_chainrules_input(((1.0, 2.0), 3.0)) == Tangent{Any}(Tangent{Any}(1.0, 2.0), 3.0)
    @test Zygote.wrap_chainrules_input((; a = 1.0, b = 2.0)) == Tangent{Any}(a = 1.0, b = 2.0)
    @test Zygote.wrap_chainrules_input(Ref(1)) == 1
    @test Zygote.wrap_chainrules_input([2.0; 4.0]) == [2.0; 4.0]
    @test Zygote.wrap_chainrules_input([[2.0; 4.0], [1.0; 3.0]]) == [[2.0; 4.0], [1.0; 3.0]]
    @test Zygote.wrap_chainrules_input([nothing; 4.0]) == [0.0; 4.0] # ChainRules uses the numeric zero where possible
end

@testset "rules for mutable objects (#1111)" begin
    mutable struct MutRule; x; end
    square(p) = p.x^2
    ChainRulesCore.rrule(::typeof(square), p::MutRule) =
        p.x^2, Δ -> (NoTangent(), Tangent{MutRule}(x = 2p.x * Δ))
    half(p) = MutRule(p.x / 2)
    ChainRulesCore.rrule(::typeof(half), p::MutRule) = MutRule(p.x / 2), Δ -> (NoTangent(), Δ / 2)

    # the gradient given by a rule adds to that of the fields
    @test gradient(p -> square(p) + p.x, MutRule(3.0)) == ((x = 7.0,),)
    @test gradient(q -> square(q.a) + 2q.a.x, (a = MutRule(3.0),)) == ((a = (x = 8.0,),),)
    @test gradient(p -> sum(i -> isodd(i) ? square(p) : p.x, 1:3), MutRule(3.0)) == ((x = 13.0,),)
    @test gradient(p -> (h = half(p); h.x^2 + h.x + p.x), MutRule(3.0)) == ((x = 3.0,),)

    ref = Ref{Any}((x = 1.0, y = nothing))
    for t in (Zygote.wrap_chainrules_input(ref), Zygote.z2d(ref, nothing))
        @test t isa Tangent
        @test t.x == 1.0
        @test ChainRulesCore.backing(canonicalize(t)).x == 1.0
        @test 2t == Tangent{Any}(x = 2.0, y = ZeroTangent())
        @test typeof(t + t) == typeof(t)
        @test Zygote.unref(Zygote.wrap_chainrules_output([t + 2t])) == [(x = 3.0, y = nothing)]
    end
end

# How a rule or adjoint gives the cotangent of a mutable object `y` on to its arguments
mutable struct MutArg; x; end
for r in (:adjoint, :rrule)
    same, copied, plus, rebuilt, copies = Symbol.((:same_, :copied_, :plus_, :rebuilt_, :copies_), r)
    @eval begin
        $same(p) = p
        $rebuilt(p) = p
        $copied(p) = MutArg(p.x)
        $plus(p, q) = MutArg(p.x + q.x)
        $copies(ps) = map($copied, ps)
    end
end
Zygote.@adjoint same_adjoint(p) = p, Δ -> (Δ,)
Zygote.@adjoint copied_adjoint(p) = MutArg(p.x), Δ -> (Δ,)
Zygote.@adjoint plus_adjoint(p, q) = MutArg(p.x + q.x), Δ -> (Δ, Δ)
Zygote.@adjoint copies_adjoint(ps) = [MutArg(p.x) for p in ps], Δ -> (Δ,)
ChainRulesCore.rrule(::typeof(same_rrule), p::MutArg) = p, Δ -> (NoTangent(), Δ)
ChainRulesCore.rrule(::typeof(copied_rrule), p::MutArg) = MutArg(p.x), Δ -> (NoTangent(), Δ)
ChainRulesCore.rrule(::typeof(plus_rrule), p::MutArg, q::MutArg) = MutArg(p.x + q.x), Δ -> (NoTangent(), Δ, Δ)
ChainRulesCore.rrule(::typeof(copies_rrule), ps::Vector) = [MutArg(p.x) for p in ps], Δ -> (NoTangent(), Δ)
ChainRulesCore.rrule(::typeof(rebuilt_rrule), p::MutArg) = p, Δ -> (NoTangent(), Tangent{MutArg}(x = Δ.x))
doubled(p) = p
ChainRulesCore.rrule(::typeof(doubled), p::MutArg) = p, Δ -> (NoTangent(), Tangent{MutArg}(x = 2Δ.x))

@testset "cotangent of a mutable object passed on by an $name" for (name, same, copied, plus, copies) in (
        ("adjoint", same_adjoint, copied_adjoint, plus_adjoint, copies_adjoint),
        ("rrule", same_rrule, copied_rrule, plus_rrule, copies_rrule))
    p = MutArg(3.0)
    @test gradient(p -> same(p).x^2 + same(p).x + p.x, p) == ((x = 8.0,),)
    @test gradient(p -> copied(p).x^2 + copied(p).x + same(p).x, p) == ((x = 8.0,),)
    @test gradient(p -> copied(p).x^2 + p.x, p) == ((x = 7.0,),)
    @test gradient(q -> copied(q.a).x^2 + q.a.x, (a = p,)) == ((a = (x = 7.0,),),)
    @test gradient(x -> copied(MutArg(x)).x^2, 3.0) == (6.0,)
    @test gradient(p -> plus(p, p).x^2, p) == ((x = 24.0,),)
    @test gradient((p, q) -> plus(p, q).x^2 + p.x + 2q.x, p, MutArg(1.0)) == ((x = 9.0,), (x = 10.0,))
    @test gradient(ps -> copies(ps)[1].x^2 + ps[1].x, [p]) == ([(x = 7.0,)],)
    @test gradient(x -> gradient(p -> copied(p).x^3 + same(p).x^2, MutArg(x))[1].x, 2.0) == (14.0,)
end

@testset "rebuilt cotangent of a mutable argument that is returned" begin
    @test gradient(p -> rebuilt_rrule(p).x^2 + p.x, MutArg(3.0)) == ((x = 7.0,),)
    @test gradient(x -> rebuilt_rrule(MutArg(x)).x^2, 3.0) == (6.0,)
    # `Δ` is also given to `q`, which doesn't change
    @test gradient((p, q) -> plus_adjoint(doubled(p), q).x^2, MutArg(3.0), MutArg(1.0)) == ((x = 16.0,), (x = 8.0,))
    @test gradient((p, q) -> plus_rrule(q, doubled(p)).x^2, MutArg(3.0), MutArg(1.0)) == ((x = 16.0,), (x = 8.0,))
end

@testset "Lazy" begin
    custom_add(x, y) = x + y
    function ChainRulesCore.rrule(::typeof(custom_add), x, y)
        function pullback(Δ)
            return NoTangent(), unthunk(Δ), @thunk(error("Should not compute."))
        end
        custom_add(x, y), pullback
    end

    x, y = 1f0, 1f0
    Zygote.gradient(x) do x
        sum(custom_add(x, y))
    end
end

@testset "Deferred scalar cotangents in accum and scalar rules" begin
    # https://github.com/FluxML/Zygote.jl/issues/1741
    nevals = Ref(0)
    scale(x, s) = x * s
    function ChainRulesCore.rrule(::typeof(scale), x::AbstractArray, s::Number)
        scale_pullback(Δ) = (NoTangent(), @thunk(unthunk(Δ) * s), @thunk((nevals[] += 1; dot(unthunk(Δ), x))))
        return scale(x, s), scale_pullback
    end
    kwscale(s; k) = k * s
    function ChainRulesCore.rrule(::typeof(kwscale), s::Number; k)
        return kwscale(s; k), Δ -> (NoTangent(), k * Δ)
    end
    x, t = [0.5, -2.0, 3.0], 4.0

    # not computed for a constant, through scalar rules (`inv` and `-` as in NNlib and Flux's losses)
    for (f, dx) in [(x -> sum(scale(x, 1 - t)), -3.0), (x -> sum(scale(x, inv(sqrt(t)))), 0.5),
                    (x -> sum(scale(x, t)) + sum(scale(x, 1 - t)), 1.0),
                    (x -> sum((x .+ t) .* scale(x, t)), 2t .* x .+ t^2), (x -> sum(scale(x, t)) + t^2, t),
                    (x -> sum(scale(x, logaddexp(t, 1.0))), logaddexp(t, 1.0)),
                    (x -> sum(scale(x, kwscale(t; k = 2))), 2t),
                    (x -> (y = 0.0; for i in 1:2; y += sum(scale(x, i * t)); end; y), 3t)]
        nevals[] = 0
        @test gradient(f, x)[1] ≈ dx .* ones(3)
        @test nevals[] == 0
    end
    # computed once, for both arguments of `-`
    nevals[] = 0
    @test gradient((a, b) -> sum(scale(x, a - b)), 1.0, t) == (sum(x), -sum(x))
    @test nevals[] == 1

    # deferred, with the right value
    s = 0.25
    for (f, ds) in [((x, s) -> sum((x .+ s) .* (x .- s)), -6s), ((x, s) -> sum(x .+ s) + sum(x .* s), 3 + sum(x)),
                    ((x, s) -> sum(x .+ inv(s)), -3 / s^2), ((x, s) -> sum(x .* (1 - s)), -sum(x)),
                    ((x, s) -> sum(x .* Fill(s, 3)), sum(x))]
        dxs = Zygote._pullback(Zygote.Context(), f, x, s)[2](1.0)
        @test dxs[3] isa AbstractThunk
        @test unthunk(dxs[3]) ≈ ds
        @test gradient(f, x, s)[2] ≈ ds
    end
    # a non-differentiable rule never computes it
    @test Zygote._pullback(Zygote.Context(), s -> sum(x .+ (s > 0)), 0.25)[2](1.0)[2] === nothing

    # nested AD evaluates them eagerly
    @test gradient(a -> gradient(s -> sum(x .* (1 - s)) + sum((x .+ s) .* (x .- s)), a)[1], 2.0)[1] ≈ -6
end

@testset "No thunks in the gradient" begin
    struct CustomDense
        w::Matrix{Float32}
    end
    (d::CustomDense)(x) = d.w * x

    layers = [CustomDense(rand(Float32, 3, 3))]
    x = ones(Float32, 3)
    g = gradient(layers -> sum(layers[1](x)), layers)[1]
    @test g[1] isa NamedTuple
    @test g[1].w isa Array
end

@testset "Accumulated thunks of rules in Zygote's format" begin
    # https://github.com/JuliaGraphs/GraphNeuralNetworks.jl/issues/731
    # the `getindex` rule's thunks hold `ZeroTangent()`s, which the broadcast's pullback can't take
    xs, b = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [0.5, 0.5]
    @test gradient(xs -> (ys = map(x -> x .+ b, xs); sum(ys[1]) + sum(ys[2])), xs)[1] ==
          [[1.0, 1.0], [1.0, 1.0], nothing]

    struct TwoFields
        a::Float64
        b::Float64
    end
    first_field(t::TwoFields) = t.a
    ChainRulesCore.rrule(::typeof(first_field), t::TwoFields) =
        t.a, Δ -> (NoTangent(), @thunk(Tangent{TwoFields}(a = Δ)))
    @test gradient(a -> (t = TwoFields(a, 2.0); first_field(t) + first_field(t)), 1.0) == (2.0,)
end

@testset "Adjoints of the plumbing functions" begin
    cx = Zygote.Context()
    x, dx, d = rand(Float32, 3, 2), rand(Float32, 3, 2), rand(Float32, 3, 2)

    for f in (Zygote.unthunk_tangent, Zygote.wrap_chainrules_output, Zygote.wrap_chainrules_input), a in (1.5, x)
        y, back = Zygote._pullback(cx, f, a)
        @test y === f(a)
        @test back(d) === (nothing, d)
    end

    y, back = Zygote._pullback(cx, Zygote.z2d, dx, x)
    @test y === dx
    @test back(d) === (nothing, d, nothing)
    y, back = Zygote._pullback(cx, Zygote.z2d, 1.5, (1.0, 2.0))
    @test y === 1.5
    @test back(2.0) === (nothing, 2.0, nothing)

    y, back = Zygote._pullback(cx, Zygote._project, x, dx)
    @test y === dx
    @test back(d) === (nothing, nothing, d)
    @test_throws DimensionMismatch Zygote._pullback(cx, Zygote._project, x, rand(Float32, 2, 3))

    y, back = Zygote._pullback(cx, Zygote.accum_param, cx, x, dx)
    @test y === dx
    @test back(d) === (nothing, nothing, nothing, d)

    t = (1.0, [1.0], nothing)
    y, back = Zygote._pullback(cx, Zygote.gradindex, t, 2)
    @test y === t[2]
    @test back(d) === (nothing, (nothing, d, nothing), nothing)

    # reverse over reverse, through the rules above
    W, v = randn(Float32, 4, 3), randn(Float32, 3)
    inner(w) = gradient(w -> sum(tanh.(w * v)), w)[1]
    t = tanh.(W * v)
    s = 1 .- t .^ 2
    @test gradient(w -> sum(abs2, inner(w)), W)[1] ≈ (-4 .* s .^ 2 .* t) * v' .* sum(abs2, v)
end
