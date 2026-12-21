using Test
using PythonCall
using DimensionalData
using HirexFitting: HirexFitting as HF, gaussian, double_gaussian, fit_gaussian

@testset "DimVector lookup is used as x data" begin
    energies = range(9000.0, step=0.5, length=200)
    y = DimArray([gaussian(x, 1.0, 50.0, 9040.0, 5.0) for x in energies], X(energies))

    @test fit_gaussian(y) ≈ [1.0, 50.0, 9040.0, 5.0] rtol=1e-6
    @test fit_gaussian(y; workspace=HF.FitWorkspace(y)) ≈ [1.0, 50.0, 9040.0, 5.0] rtol=1e-6

    # A workspace made from a plain vector still works with a non-integer lookup
    @test fit_gaussian(y; workspace=HF.FitWorkspace(parent(y))) ≈ [1.0, 50.0, 9040.0, 5.0] rtol=1e-6

    # No lookup: fall back to indices
    y_nolookup = DimArray(parent(y), X(DimensionalData.NoLookup()))
    @test fit_gaussian(y_nolookup)[3] ≈ 81.0 rtol=1e-6

    # Matrices use the lookup of the first dimension
    ys = DimArray(hcat(parent(y), parent(y)), (X(energies), Dim{:trainId}(1:2)))
    @test fit_gaussian(ys) ≈ repeat([1.0, 50.0, 9040.0, 5.0], 1, 2) rtol=1e-6
    ys_nolookup = DimArray(parent(ys), (X(DimensionalData.NoLookup()), Dim{:trainId}(1:2)))
    @test fit_gaussian(ys_nolookup)[3, :] ≈ [81.0, 81.0] rtol=1e-6

    # More than one other dimension, e.g. pulses within trains
    ys3 = DimArray(repeat(parent(y), 1, 2, 3), (X(energies), Dim{:pulseIndex}(1:2), Dim{:trainId}(1:3)))
    fits = fit_gaussian(ys3)
    @test dims(fits) == (Dim{:param}(["y0", "A", "mu", "sigma"]), dims(ys3)[2:3]...)
    @test fits ≈ repeat([1.0, 50.0, 9040.0, 5.0], 1, 2, 3) rtol=1e-6
    @test fit_gaussian(parent(ys3))[3, :, :] ≈ fill(81.0, 2, 3) rtol=1e-6
end

@testset "double_gaussian" begin
    # Narrow seeding peak on top of a broad SASE peak. Fits must be done in Float64.
    seeding = (400.0, 300.0, 3.0)
    sase = (150.0, 350.0, 80.0)
    xs = 1:731
    y = [double_gaussian(x, seeding..., sase...) for x in xs]

    params = fit_gaussian(y; f=double_gaussian)
    @test params ≈ [seeding..., sase...] rtol=1e-3

    # Check the struct output, field by field
    params = fit_gaussian(y; f=double_gaussian, params_as_array=false)
    @test params isa HF.DoubleGaussianParams
    for (fitted, expected) in ((params.seeding, seeding), (params.sase, sase))
        @test fitted.y0 == 0
        @test fitted.A ≈ expected[1] rtol=1e-3
        @test fitted.mu ≈ expected[2] rtol=1e-3
        @test fitted.sigma ≈ expected[3] rtol=1e-3
    end

    # Reusing a workspace, with x data in other units than pixels (the bounds depend on x)
    energies = range(9000.0, step=0.5, length=400)
    workspace = HF.FitWorkspace(zeros(length(energies)); f=double_gaussian, xdata=energies)
    for (seeding, sase) in (((100.0, 9080.0, 1.0), (30.0, 9100.0, 15.0)),
                            ((50.0, 9120.0, 0.8), (20.0, 9090.0, 20.0)))
        y = DimArray([double_gaussian(x, seeding..., sase...) for x in energies], X(energies))
        @test fit_gaussian(y; f=double_gaussian, workspace) ≈ [seeding..., sase...] rtol=1e-3
    end
end

@testset "PythonCall extension" begin
    xr = pyimport("xarray")
    energies = collect(range(9000.0, step=0.5, length=200))
    y = [gaussian(x, 1.0, 50.0, 9040.0, 5.0) for x in energies]
    da = xr.DataArray(y, dims=("pixel",), coords=pydict(Dict("pixel" => energies)))

    @test fit_gaussian(da) ≈ [1.0, 50.0, 9040.0, 5.0] rtol=1e-6
    # From Python via juliacall the DataArray arrives as a PyIterable
    @test fit_gaussian(PyIterable(da)) ≈ [1.0, 50.0, 9040.0, 5.0] rtol=1e-6

    # Fits of multiple spectra are returned as a DataArray
    da2 = xr.DataArray(permutedims(hcat(y, y)), dims=("trainId", "pixel"))
    @test pyisinstance(fit_gaussian(PyIterable(da2)), xr.DataArray)
end
