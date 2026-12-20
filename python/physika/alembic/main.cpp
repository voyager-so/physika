// SPDX-License-Identifier: MIT OR Apache-2.0
// Private little-endian stream from physika.formats. One Ogawa sample per frame.
#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>
#include <ImathQuat.h>
#include <iostream>
#include <map>
#ifdef _WIN32
#include <filesystem>
#include <fcntl.h>
#include <io.h>
#endif

using namespace Alembic::AbcGeom;
using Id = uint64_t;

template<class T> T read_value() {
    T value{};
    std::cin.read(reinterpret_cast<char*>(&value), sizeof(T));
    return value;
}

V3f point() {
    float x = read_value<float>(), y = read_value<float>(), z = read_value<float>();
    return {x, z, -y}; // Z-up to Y-up
}

struct Body {
    OXform transform;
    OVisibilityProperty visibility;
    size_t last;
};

void write_archive(const char* path) {
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    double dt = 1.0 / read_value<double>();
    OArchive archive(Alembic::AbcCoreOgawa::WriteArchive(), path);
    auto sampling = archive.addTimeSampling(TimeSampling(dt, dt));
    auto root = archive.getTop();
    std::map<Id, Body> active;
    OPoints chips;
    std::vector<OPoints> layers;
    std::vector<OPolyMesh> surfaces;
    for (size_t frame = 1; std::cin.peek() != EOF; ++frame) {
        auto births = read_value<uint32_t>();
        auto poses = read_value<uint32_t>();
        auto count = read_value<uint32_t>();
        auto meshes = read_value<uint32_t>();
        auto groups = read_value<uint32_t>();
        for (uint32_t i = 0; i < groups; ++i) {
            auto length = read_value<uint32_t>(), n = read_value<uint32_t>();
            std::string name(length, ' ');
            std::cin.read(name.data(), length);
            if (frame == 1)
                layers.emplace_back(root, name + "_" + std::to_string(i), sampling);
            std::vector<Id> ids(n);
            std::vector<V3f> positions(n), velocities(n);
            std::vector<float> widths(n);
            for (auto& id : ids) id = read_value<Id>();
            for (auto& p : positions) p = point();
            for (auto& v : velocities) v = point();
            for (auto& w : widths) w = read_value<float>();
            OPointsSchema::Sample sample(positions, ids);
            sample.setVelocities(velocities);
            sample.setWidths(OFloatGeomParam::Sample(widths, kVertexScope));
            layers.at(i).getSchema().set(sample);
        }
        for (uint64_t i = 0; i < uint64_t(meshes) + births; ++i) {
            const bool surface = i < meshes;
            auto id = surface ? i : read_value<Id>();
            auto length = read_value<uint32_t>();
            auto n = read_value<uint32_t>(), t = read_value<uint32_t>();
            std::string name(length, ' ');
            std::cin.read(name.data(), length);
            name += "_" + std::to_string(id);
            std::vector<V3f> vertices(n);
            for (auto& v : vertices) v = point();
            std::vector<int32_t> indices(size_t(t)*3), sizes(t, 3);
            std::cin.read(reinterpret_cast<char*>(indices.data()), indices.size()*4);
            if (surface) {
                if (frame == 1)
                    surfaces.emplace_back(root, "Surface_" + name, sampling);
                surfaces.at(i).getSchema().set(OPolyMeshSchema::Sample(vertices, indices, sizes));
                continue;
            }
            auto start = archive.addTimeSampling(TimeSampling(dt, dt*frame));
            OXform x(root, name, start);
            OPolyMesh mesh(x, name+"Shape");
            mesh.getSchema().set(OPolyMeshSchema::Sample(vertices, indices, sizes));
            auto visibility = CreateVisibilityProperty(x, sampling);
            for (size_t j = 1; j < frame; ++j) visibility.set(kVisibilityHidden);
            active.emplace(id, Body{x, visibility, 0});
        }
        while (poses--) {
            auto& body = active.at(read_value<Id>());
            auto p = point(), v = point();
            Imath::Quatd q(read_value<float>(), V3d(v));
            auto matrix = q.normalized().toMatrix44();
            for (int i = 0; i < 3; ++i) matrix[3][i] = p[i];
            XformSample pose;
            pose.setMatrix(matrix);
            body.transform.getSchema().set(pose);
            body.visibility.set(kVisibilityDeferred);
            body.last = frame;
        }
        for (auto it = active.begin(); it != active.end();) {
            if (it->second.last == frame) ++it;
            else {
                it->second.visibility.set(kVisibilityHidden);
                it = active.erase(it);
            }
        }
        if (!count && !chips) continue;
        if (!chips) {
            chips = OPoints(root, "Chips", sampling);
            for (size_t j = 1; j < frame; ++j)
                chips.getSchema().set(OPointsSchema::Sample(P3fArraySample(nullptr, 0), UInt64ArraySample(nullptr, 0)));
        }
        std::vector<Id> ids(count);
        std::vector<V3f> positions(count);
        std::vector<float> widths(count);
        for (size_t i = 0; i < count; ++i) {
            ids[i] = read_value<Id>();
            positions[i] = point();
            widths[i] = read_value<float>();
        }
        OPointsSchema::Sample sample(positions, ids);
        sample.setWidths(OFloatGeomParam::Sample(widths, kVertexScope));
        chips.getSchema().set(sample);
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    _setmode(_fileno(stdin), _O_BINARY);
#else
int main(int argc, char** argv) {
#endif
    if (argc != 2) return 2;
    try {
#ifdef _WIN32
        auto path = std::filesystem::path(argv[1]).u8string();
        write_archive(reinterpret_cast<const char*>(path.c_str()));
#else
        write_archive(argv[1]);
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
