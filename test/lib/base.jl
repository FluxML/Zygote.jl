@testset "base.jl" begin
    # NOTE: "Dict getindex with implicit params" lives in test/deprecated.jl

    @testset "Type preservation under broadcast" begin
        # https://github.com/FluxML/Zygote.jl/pull/1302
        g_simple = gradient(a->sum(broadcast(x->x+3,a)),Diagonal([1,2,3]));
        g_hard = gradient((a,b)->sum(broadcast(x->x*b,a)),Diagonal([1,2,3]),4);
        @test first(g_simple) isa Diagonal
        @test first(g_hard) isa Diagonal
    end

    @testset "Dict get" begin
        # https://github.com/FluxML/Zygote.jl/issues/1610
        d = Dict(:a => 2.0, :b => 3.0)

        # get(d, k, default)
        @test gradient(d -> get(d, :a, 0.0), d)[1] == Dict(:a => 1.0)
        g = gradient((d, def) -> get(d, :missing, def), d, 10.0)
        @test g[1] === nothing
        @test g[2] == 1.0

        # get(default, d, k) -- the do-block form
        hit = Ref(false)
        @test gradient(d -> get(() -> (hit[] = true; 0.0), d, :a), d)[1] == Dict(:a => 1.0)
        @test hit[] == false  # default is not evaluated when the key is present
        @test gradient(y -> get(() -> 2y, d, :missing), 5.0)[1] == 2.0

        # value-typed (array) gradients route through the dict
        da = Dict(:x => ones(3))
        @test gradient(d -> sum(get(d, :x, zeros(3))), da)[1] == Dict(:x => ones(3))
        @test gradient(d -> sum(get(() -> zeros(3), d, :x)), da)[1] == Dict(:x => ones(3))
    end

    @testset "Dict iteration" begin
        # https://github.com/FluxML/Zygote.jl/issues/1065
        function sumkv(d)
            s = zero(d["c"])
            for (k, v) in d
                s += v
                k == :b && (s += v)
            end
            return sum(s)
        end

        function sumvals(d)
            s = zero(d["c"])
            for v in values(d)
                s += v
            end
            return sum(s)
        end

        d_num = Dict(:a => 3, :b => 4, "c" => 5)

        @test gradient(sumkv, d_num)[1] == Dict(:a => 1, :b => 2, "c" => 1)

        @test gradient(sumvals, d_num)[1] == Dict(:a => 1, :b => 1, "c" => 1)

        # https://github.com/FluxML/Zygote.jl/issues/1421
        sumkeys(d) = sum(k -> 2d[k], keys(d))
        for (f, scale) in ((sumkv, [1, 2, 1]), (sumvals, [1, 1, 1]), (sumkeys, [2, 2, 2]))
            @test gradient(x -> f(IdDict(:a => x[1], :b => x[2], "c" => x[3])), [3.0, 4.0, 5.0]) == (scale,)
        end
        @test gradient(x -> sum(k -> k * x, keys(Dict(2.0 => 1, 3.0 => 1))), 1.0) == (5.0,)
    end

    @testset "Dict comprehensions, map and sum" begin
        # https://github.com/FluxML/Zygote.jl/issues/1421
        function build(x)
            d = Dict{Int,Vector{Float64}}()
            for i in eachindex(x)
                d[i] = [x[i]^2, x[i]]
            end
            return d
        end
        x = [0.3, 0.6, 0.9]
        d = build(x)
        i2 = findfirst(==(2), collect(keys(d)))

        @testset "$name" for (name, f, scale) in [
            ("map values", d -> sum(map(sum, values(d))), k -> 1),
            ("comprehension of values", d -> sum([3sum(v) for v in values(d)]), k -> 3),
            ("sum over values", d -> sum(sum, values(d)), k -> 1),
            ("comprehension of pairs", d -> sum([k * sum(v) for (k, v) in d]), identity),
            ("collected pairs", d -> sum(p -> first(p) * sum(last(p)), collect(d)), identity),
            ("comprehension of keys", d -> sum([k * sum(d[k]) for k in keys(d)]), identity),
            ("some of the values", d -> sum([sum(v) for v in values(d) if v[2] > 0.5]), k -> k > 1),
            ("some of the pairs", d -> sum([k * sum(v) for (k, v) in d if k > 1]), k -> k > 1 ? k : 0),
            ("splatted values", d -> sum(vcat(values(d)..., [1.0])), k -> 1),
            ("one of the values", d -> map(sum, values(d))[i2], k -> k == 2),
            ("values and getindex", d -> 3sum(d[2]) + sum(map(sum, values(d))) + sum(d[1]), k -> (2, 4, 1)[k]),
            ("all together", d -> sum(map(sum, values(d))) + sum(sum, values(d)) + sum([k * sum(v) for (k, v) in d]), k -> 2 + k),
        ]
            @test gradient(f ∘ build, x)[1] ≈ [scale(k) * (2x[k] + 1) for k in 1:3]
            g = gradient(f, d)[1]
            @test all(v -> v isa AbstractArray, values(g))  # no thunks
            @test filter(!iszero ∘ last, g) == Dict(k => fill(scale(k), 2) for k in 1:3 if scale(k) != 0)
        end

        # The values read before an entry is overwritten
        function overwrite(x)
            d = build(x)
            s = sum(map(sum, values(d)))
            d[1] = 2 .* d[2]
            return s + sum(map(sum, values(d)))
        end
        @test gradient(overwrite, x)[1] ≈ [1, 4, 2] .* (2x .+ 1)

        loopvalues(d) = (s = 0.0; for v in values(d); s += sum(v); end; s)
        @test gradient(loopvalues, d)[1] == Dict(k => ones(2) for k in 1:3)  # no thunks

        # Adding entries rehashes the dictionary
        function addentries(x)
            d = build(x)
            s = loopvalues(d)
            for i in 4:100
                d[i] = x
            end
            return s
        end
        @test gradient(addentries, x)[1] ≈ 2x .+ 1

        nested(x) = sum(gradient(d -> sum([sum(abs2, v) for (_, v) in d]), build(x))[1][2])
        @test gradient(nested, x)[1] ≈ [0, 4x[2] + 2, 0]
    end

    @testset "Dict gradient types" begin
        d = Dict(:a => 2.0, :b => 3.0)
        sumsquares(d) = sum([v^2 for v in values(d)])
        g = @inferred Tuple{Dict{Symbol,Any}} gradient(sumsquares, d)
        @test g[1] isa Dict{Symbol,Float64}
        @test gradient(d -> d[:a] * d[:b] + sumsquares(d), d)[1] isa Dict{Symbol,Float64}
        @test gradient(d -> (s = 0.0; for (_, v) in d; s += v^2; end; s), d)[1] isa Dict{Symbol,Float64}
        @test gradient(sumsquares, IdDict(d))[1] isa IdDict{Symbol,Float64}
        @test gradient(d -> d[1] + d[1], Dict(1 => true)) == (Dict(1 => 2),)

        # Cotangents of several types for the entries, here arrays and thunks
        W, x = [1.0 2.0; 3.0 4.0], [0.5, 0.7]
        darr = Dict(1 => x, 2 => 2x)
        sumabs2(d) = sum([sum(v .^ 2) for v in values(d)])
        @test gradient(sumabs2, darr)[1] isa Dict{Int,Vector{Float64}}
        mixed(d) = sumabs2(d) + sum(W * d[1]) + sumabs2(d)
        @test gradient(mixed, darr) == (Dict(1 => 4x + [4, 6], 2 => 8x),)
        nested(x) = sum(abs2, gradient(mixed, Dict(1 => x, 2 => 2x))[1][1])
        @test gradient(nested, x)[1] ≈ 8 .* (4x + [4, 6])

        # The dictionary first returned is left empty when another one takes its place
        cx = Zygote.Context()
        g1 = Zygote._accum_entry(cx, d, :a, 2.0, 1.0)
        g2 = Zygote._accum_entry(cx, d, :a, 2.0, 1.0im)
        @test g2 == Dict(:a => 1 + 1im)
        @test Zygote.accum(g1, g2) === g2 === Zygote.accum(g2, g1)
    end
end
