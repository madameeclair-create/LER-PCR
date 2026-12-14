#include <pybind11/pybind11.h>
#include <teaser/registration.h>

PYBIND11_MODULE(teaser_status, module) {
    module.def("valid", [](const teaser::RegistrationSolution& solution) {
        return solution.valid;
    });
    module.def("status_only_test_solution", [](bool value) {
        teaser::RegistrationSolution solution;
        solution.valid = value;
        return solution;
    });
}
