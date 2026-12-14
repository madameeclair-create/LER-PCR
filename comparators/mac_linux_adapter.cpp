// Headless boundary for the audited official indoor C++ MAC core.
#include <boost/random.hpp>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <string>
#include "Eva.h"

bool add_overlap = false;
bool low_inlieratio = false;
bool no_logs = true;
std::string folderPath;

#include "mac_core.inc"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: MAC_linux_adapter REF_SRC_Nx6.txt POSE_4x4.txt STATUS.json\n";
        return 64;
    }
    std::string status = "error";
    std::size_t count = 0;
    bool valid = false;
    Eigen::Matrix4d pose;
    try {
        omp_set_dynamic(0);
        omp_set_num_threads(2);
        Eigen::setNbThreads(2);
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("input_open_failed");
        std::vector<Corre_3DMatch> correspondence;
        std::string line;
        while (std::getline(input, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            std::istringstream row(line);
            double xyz[6];
            for (double& value : xyz)
                if (!(row >> value) || !std::isfinite(value) ||
                    std::abs(value) > std::numeric_limits<float>::max())
                    throw std::runtime_error("invalid_Nx6_input");
            std::string extra;
            if (row >> extra) throw std::runtime_error("extra_input_columns");
            Corre_3DMatch c{};
            // Manifest layout is reference then source. MAC maps src to des.
            c.des = pcl::PointXYZ(xyz[0], xyz[1], xyz[2]);
            c.src = pcl::PointXYZ(xyz[3], xyz[4], xyz[5]);
            c.src_index = c.des_index = static_cast<int>(correspondence.size());
            c.score = 0;
            c.inlier_weight = 0;
            correspondence.push_back(c);
        }
        count = correspondence.size();
        if (count < 3) status = "insufficient_correspondences";
        else if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            status = "integer_index_overflow";
        else {
            status = "no_consensus";
            valid = mac_indoor_core(correspondence, pose);
            if (valid) {
                const Eigen::Matrix3d r = pose.topLeftCorner<3, 3>();
                valid = pose.allFinite() &&
                    (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() < 1e-4 &&
                    std::abs(r.determinant() - 1) < 1e-4 &&
                    (pose.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() < 1e-8;
                status = valid ? "ok" : "invalid_SE3";
            }
        }
        if (valid) {
            std::ofstream output(argv[2]);
            output << std::setprecision(17) << pose << '\n';
            if (!output) throw std::runtime_error("pose_write_failed");
        }
    } catch (const std::exception& error) {
        // Fixed error identifiers contain no JSON-special characters.
        std::cerr << error.what() << '\n';
        status = "exception";
        valid = false;
    }
    std::ofstream report(argv[3]);
    report << "{\"status\":\"" << status << "\",\"valid\":"
           << (valid ? "true" : "false") << ",\"n_corr\":" << count
           << ",\"GT_used\":false,\"pose_direction\":\"src_to_ref\"}\n";
    if (!report) return 74;
    return valid ? 0 : 2;
}
