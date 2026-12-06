# Face detection and matching test fixtures

Small still frames extracted from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)
(`ES2002a`, `Closeup1`, `Closeup2`, and `Corner`; mirror:
`https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/video/`),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by the AMI Consortium.

- `ami_closeup_face.jpg` (352x288, ~10 KB): `ES2002a.Closeup1.avi`, speaker 1 closeup with one clearly visible face in the lower-right quadrant (`[0.599, 0.545, 0.766, 0.837]` normalized).
- `ami_closeup1_b.jpg` (352x288, ~10 KB): `ES2002a.Closeup1.avi` at `t=90s`, same speaker 1 as `ami_closeup_face.jpg` in a different pose/expression (same-person match fixture).
- `ami_closeup2_a.jpg` (352x288, ~7 KB): `ES2002a.Closeup2.avi` at `t=60s`, speaker 2 (different person from speaker 1).
- `ami_closeup2_b.jpg` (352x288, ~7 KB): `ES2002a.Closeup2.avi` at `t=100s`, same speaker 2 as `ami_closeup2_a.jpg` in a different pose/expression (same-person match fixture, distinct from speaker 1).
- `ami_corner_faces.jpg` (352x288, ~17 KB): `ES2002a.Corner.avi`, wide overhead meeting view with small distant faces.
