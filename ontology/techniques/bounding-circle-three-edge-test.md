# Circular bodies test the circumcircle first; entering from outside, check only 3 polygon edges around the entry angle (proven by theorem) (`bounding-circle-three-edge-test`)

- Category: `contact-collision`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: For circular objects test circumcircle intersection first; when entering from outside check only 3 polygon edges around the entry angle (proven by theorem)

## Cases

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/lib/algorithm/ray_cast2d_batch.py · _circle_crossings (module docstring 'Why three edges are enough')](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- Use in training: In ray-object intersection, filter most with a bounding circle test and limit exact tests to a few local edges.
- Pitfalls: passing exactly through a vertex is ambiguous → single path

