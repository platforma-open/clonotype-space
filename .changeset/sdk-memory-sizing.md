---
"@platforma-open/milaboratories.clonotype-space": patch
"@platforma-open/milaboratories.clonotype-space.workflow": patch
"@platforma-open/milaboratories.clonotype-space.model": patch
"@platforma-open/milaboratories.clonotype-space.ui": patch
"@platforma-open/milaboratories.clonotype-space.kind": patch
---

- UMAP on sequences asks for memory that covers many parallel workers and high neighbour counts, with no upper limit; UMAP on embeddings asks for memory that follows the embedding vector length, at least 8 GiB
- Small bug fixes and improvements
