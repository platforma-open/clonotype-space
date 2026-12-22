---
"@platforma-open/milaboratories.clonotype-space": patch
"@platforma-open/milaboratories.clonotype-space.workflow": patch
"@platforma-open/milaboratories.clonotype-space.model": patch
"@platforma-open/milaboratories.clonotype-space.ui": patch
"@platforma-open/milaboratories.clonotype-space.kind": patch
---

- UMAP on sequences asks for memory that covers many parallel workers and high neighbour counts, with no upper limit
- UMAP on embeddings accounts for file size, vector length and neighbour count so it can retain repeated vectors across batches
- Small bug fixes and improvements
