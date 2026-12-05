"""Real-world data branch: LILocBench -> the simulator's shard format.

The four modules are split along one line: `liloc` and `sample` never touch a
pixel, `frames` is the only thing that opens a file, and `generate_real` is the
driver. Keeping the algebra testable without images is what let R0-R2 settle the
format, the pose chain and the projection convention before any of this existed.
"""
