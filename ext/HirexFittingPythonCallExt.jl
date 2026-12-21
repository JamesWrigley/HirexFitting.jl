module HirexFittingPythonCallExt

import HirexFitting: fit_gaussian, find_spikes
using DimensionalData: DimArray
using PythonCall: Py, PyIterable, pyconvert

const PyArg = Union{Py, PyIterable}

# DimensionalData only defines `pyconvert(DimArray, ::Py)`, so unwrap PyIterable first
to_dimarray(x::PyArg) = pyconvert(DimArray, Py(x))

fit_gaussian(ydata::PyArg; kwargs...) = fit_gaussian(to_dimarray(ydata); kwargs...)
find_spikes(data::PyArg, args...; kwargs...) = find_spikes(to_dimarray(data), args...; kwargs...)

end
