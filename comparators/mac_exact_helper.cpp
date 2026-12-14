#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <vector>

namespace py = pybind11;

py::tuple select_cliques(const py::list& cliques,
                        py::array_t<float, py::array::c_style> graph) {
    const auto matrix = graph.unchecked<2>();
    const auto n = matrix.shape(0);
    std::vector<double> maximum(n, 0.0);
    std::vector<long> selected(n, -1);
    int max_size = 3;
    long index = 0;
    for (const auto& item : cliques) {
        const auto clique = py::cast<std::vector<int>>(item);
        double weight = 0.0;
        if (clique.size() >= 3) {
            for (size_t i = 0; i < clique.size(); ++i) {
                for (size_t j = i + 1; j < clique.size(); ++j) {
                    weight += static_cast<double>(matrix(clique[i], clique[j]));
                }
            }
        }
        if (weight > 0.0) {
            for (const auto node : clique) {
                if (weight > maximum[node]) {
                    maximum[node] = weight;
                    selected[node] = index;
                    max_size = std::max(max_size, static_cast<int>(clique.size()));
                }
            }
        }
        ++index;
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    selected.erase(std::remove(selected.begin(), selected.end(), -1), selected.end());
    return py::make_tuple(selected, max_size);
}

PYBIND11_MODULE(mac_exact_helper, module) {
    module.def("select_cliques", &select_cliques);
}
