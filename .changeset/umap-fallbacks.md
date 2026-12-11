---
"@platforma-open/milaboratories.clonotype-space.workflow": minor
"@platforma-open/milaboratories.clonotype-space": minor
---

UMAP fallbacks: an out-of-memory run (an OOM kill or a Python MemoryError) runs again with 1.5x, then 2.25x the RAM. A GPU run (direct settings with GPU) that gets no GPU in time runs again on the CPU allocation, and one whose host runs out of memory runs on the CPU allocation with twice the RAM. SDK upgraded to workflow-tengo 7.5.0.
