// Reference harness for Utils/Simplify.swift: runs pyfqmr 0.5.0's Simplify.h (copy it next to this file) with
// upstream export_mesh's settings. Build without FMA contraction to get the bit-exact reference:
//   clang++ -std=c++17 -O2 -ffp-contract=off -w simplify_harness.cpp -o fqmr_nofma
//   ./fqmr_nofma in.bin out.bin <target_faces>
// in.bin: int32 nv, nf, then float32 vertices, int32 faces. out.bin: int32 nv, nf, float64 vertices, int32 faces.
// The pyfqmr arm64 wheel is built with FMA (-ffp-contract=on) and matches that build instead.
#include "Simplify.h"
#include <cstdio>
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); int nv, nf; fread(&nv, 4, 1, f); fread(&nf, 4, 1, f);
  std::vector<std::vector<double>> V(nv, std::vector<double>(3)); std::vector<std::vector<int>> F(nf, std::vector<int>(3));
  for (int i = 0; i < nv; i++) { float p[3]; fread(p, 4, 3, f); for (int j = 0; j < 3; j++) V[i][j] = p[j]; }
  for (int i = 0; i < nf; i++) { int t[3]; fread(t, 4, 3, f); for (int j = 0; j < 3; j++) F[i][j] = t[j]; }
  fclose(f);
  Simplify::setMeshFromExt(V, F);
  Simplify::simplify_mesh(atoi(argv[3]), 5, 5.0, NULL, 100, 1e-9, 3, false, 1e-3, true);
  auto ov = Simplify::getVertices(); auto of = Simplify::getFaces();
  FILE* o = fopen(argv[2], "wb"); int a = ov.size(), b = of.size(); fwrite(&a, 4, 1, o); fwrite(&b, 4, 1, o);
  for (auto& v : ov) fwrite(v.data(), 8, 3, o);
  for (auto& t : of) fwrite(t.data(), 4, 3, o);
  fclose(o); printf("%d vertices, %d faces\n", a, b);
}
