#include "echo_rf/geometry.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace echo_rf {

size_t Scene::load_obj(const std::string& path,
                       uint32_t mat_id,
                       const Vec3& offset,
                       float scale,
                       const Vec3& vel) {
    std::ifstream in(path);
    if (!in) return 0;

    std::vector<Vec3> verts;
    std::vector<size_t> face_idx;
    size_t added = 0;
    std::string line;

    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line.size() - first < 2) continue;
        const char tag = line[first];
        const char sep = line[first + 1];
        if (sep != ' ' && sep != '\t') continue;

        if (tag == 'v') {
            std::istringstream ss(line.substr(first + 2));
            Vec3 v{};
            if (ss >> v.x >> v.y >> v.z) {
                verts.push_back(v * scale + offset);
            }
        } else if (tag == 'f') {
            std::istringstream ss(line.substr(first + 2));
            face_idx.clear();
            bool valid = true;
            std::string tok;
            while (ss >> tok) {
                const size_t slash = tok.find('/');
                const std::string idx_str = (slash == std::string::npos) ? tok : tok.substr(0, slash);
                char* endp = nullptr;
                const long raw = std::strtol(idx_str.c_str(), &endp, 10);
                if (endp == idx_str.c_str() || raw == 0) {
                    valid = false;
                    break;
                }
                const long resolved = (raw > 0) ? (raw - 1) : (static_cast<long>(verts.size()) + raw);
                if (resolved < 0 || static_cast<size_t>(resolved) >= verts.size()) {
                    valid = false;
                    break;
                }
                face_idx.push_back(static_cast<size_t>(resolved));
            }
            if (!valid) continue;
            for (size_t k = 1; k + 1 < face_idx.size(); ++k) {
                add_triangle(verts[face_idx[0]], verts[face_idx[k]], verts[face_idx[k + 1]], mat_id, vel);
                ++added;
            }
        }
    }
    return added;
}

} // namespace echo_rf
