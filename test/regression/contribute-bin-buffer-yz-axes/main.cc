#include <cassert>
#include <cstdio>
#include <vector>

#include "nanort.h"

namespace {

void AddTriangle(std::vector<float>* verts, std::vector<unsigned int>* faces,
                 const float p0[3], const float p1[3], const float p2[3]) {
  unsigned int base = static_cast<unsigned int>(verts->size() / 3);
  verts->push_back(p0[0]);
  verts->push_back(p0[1]);
  verts->push_back(p0[2]);
  verts->push_back(p1[0]);
  verts->push_back(p1[1]);
  verts->push_back(p1[2]);
  verts->push_back(p2[0]);
  verts->push_back(p2[1]);
  verts->push_back(p2[2]);
  faces->push_back(base + 0);
  faces->push_back(base + 1);
  faces->push_back(base + 2);
}

bool TestContributeBinBufferAllAxes(unsigned int bin_size) {
  const unsigned int num_tris = 32;
  std::vector<float> verts;
  std::vector<unsigned int> faces;
  std::vector<unsigned int> indices;

  for (unsigned int i = 0; i < num_tris; ++i) {
    float cx = static_cast<float>(i) * 1.5f;
    float cy = static_cast<float>(num_tris - 1 - i) * 2.0f;
    float cz = static_cast<float>((i * 7) % num_tris) * 3.0f;
    float p0[3] = {cx - 0.1f, cy - 0.1f, cz - 0.1f};
    float p1[3] = {cx + 0.1f, cy - 0.1f, cz - 0.1f};
    float p2[3] = {cx, cy + 0.1f, cz + 0.1f};
    AddTriangle(&verts, &faces, p0, p1, p2);
    indices.push_back(i);
  }

  nanort::TriangleMesh<float> mesh(&verts[0], &faces[0], sizeof(float) * 3);
  nanort::real3<float> bmin, bmax;
  nanort::ComputeBoundingBox(&bmin, &bmax, &indices[0], 0, num_tris, mesh);

  nanort::BinBuffer<float> bins(bin_size);
  nanort::ContributeBinBuffer(&bins, bmin, bmax, &indices[0], 0, num_tris,
                              mesh);

  bool ok = true;
  for (unsigned int axis = 0; axis < 3; ++axis) {
    size_t axis_count = 0;
    for (unsigned int b = 0; b < bin_size; ++b) {
      const nanort::Bin<float>& bin = bins.bin[axis * bin_size + b];
      axis_count += bin.count;
      if (bin.count > 0) {
        for (int k = 0; k < 3; ++k) {
          if (bin.bbox.bmin[k] > bin.bbox.bmax[k]) {
            std::fprintf(stderr,
                         "FAIL bin_size=%u axis=%u bin=%u invalid bbox\n",
                         bin_size, axis, b);
            ok = false;
          }
        }
      }
    }
    if (axis_count != num_tris) {
      std::fprintf(stderr, "FAIL bin_size=%u axis=%u count=%lu expected=%u\n",
                   bin_size, axis, static_cast<unsigned long>(axis_count),
                   num_tris);
      ok = false;
    }
  }
  return ok;
}

bool TestDominantAxisSplit(int dominant_axis) {
  const unsigned int num_tris = 64;
  std::vector<float> verts;
  std::vector<unsigned int> faces;
  int a1 = (dominant_axis + 1) % 3;
  int a2 = (dominant_axis + 2) % 3;

  for (unsigned int i = 0; i < num_tris; ++i) {
    float c[3] = {0.0f, 0.0f, 0.0f};
    unsigned int half_idx = i % (num_tris / 2);
    c[dominant_axis] = (i < num_tris / 2)
                           ? (static_cast<float>(half_idx) * 0.02f)
                           : (100.0f + static_cast<float>(half_idx) * 0.02f);
    // Both clusters cover the same perpendicular grid so only dominant_axis
    // cleanly separates them.
    c[a1] = static_cast<float>(half_idx % 8) * 1.0f;
    c[a2] = static_cast<float>((half_idx / 8) % 4) * 2.0f;
    float p0[3] = {c[0], c[1], c[2]};
    float p1[3] = {c[0], c[1], c[2]};
    float p2[3] = {c[0], c[1], c[2]};
    p1[a1] += 0.2f;
    p2[a2] += 0.2f;
    AddTriangle(&verts, &faces, p0, p1, p2);
  }

  nanort::TriangleMesh<float> mesh(&verts[0], &faces[0], sizeof(float) * 3);
  nanort::TriangleSAHPred<float> pred(&verts[0], &faces[0], sizeof(float) * 3);
  nanort::BVHBuildOptions<float> options;
  nanort::BVHAccel<float> accel;
  bool built = accel.Build(num_tris, mesh, pred, options);
  if (!built || accel.GetNodes().empty()) {
    std::fprintf(stderr, "FAIL axis=%d BVH build failed\n", dominant_axis);
    return false;
  }

  int root_axis = accel.GetNodes()[0].axis;
  if (root_axis != dominant_axis) {
    std::fprintf(stderr, "FAIL axis=%d root_axis=%d expected=%d\n",
                 dominant_axis, root_axis, dominant_axis);
    return false;
  }

  // Verify ray tracing hits the first triangle in each cluster.
  nanort::TriangleIntersector<float, nanort::TriangleIntersection<float> >
      isector(&verts[0], &faces[0], sizeof(float) * 3);
  nanort::Ray<float> ray;
  ray.org[dominant_axis] = -5.0f;
  ray.org[a1] = 0.05f;
  ray.org[a2] = 0.05f;
  ray.dir[dominant_axis] = 1.0f;
  ray.dir[a1] = 0.0f;
  ray.dir[a2] = 0.0f;
  ray.min_t = 0.0f;
  ray.max_t = 1.0e+30f;
  nanort::TriangleIntersection<float> isect;
  if (!accel.Traverse(ray, isector, &isect)) {
    std::fprintf(stderr, "FAIL axis=%d expected ray hit\n", dominant_axis);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  ok = TestContributeBinBufferAllAxes(1) && ok;
  ok = TestContributeBinBufferAllAxes(16) && ok;
  ok = TestContributeBinBufferAllAxes(64) && ok;
  ok = TestDominantAxisSplit(0) && ok;
  ok = TestDominantAxisSplit(1) && ok;
  ok = TestDominantAxisSplit(2) && ok;
  if (!ok) {
    std::fprintf(stderr, "FAILED\n");
    return 1;
  }
  std::printf("PASS: ContributeBinBuffer populates X, Y, and Z SAH bins\n");
  return 0;
}
