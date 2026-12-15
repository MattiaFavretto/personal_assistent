# Brain v2+ Roadmap

> Scope note: None of the items below are implemented in v1. They are documented here as planned post-v1 milestones.

## 1. Hybrid Semantic Search (Embeddings + FTS5)
- Store chunk/document vector embeddings alongside `files_fts` (e.g., via `sqlite-vec` or a local embedding index) and fuse BM25 + cosine similarity scores using Reciprocal Rank Fusion while preserving topic/source scoping.

## 2. Direct Google Drive API Storage Backend
- Implement a `DriveAPIStorage` adapter conforming to `brain.fs.Storage` so server deployments do not require a local Google Drive desktop mirror, with incremental changes polling via the Drive Changes API.

## 3. Phone & Mobile Access
- Expose a responsive PWA view and mobile capture endpoint once Brain runs on an authenticated HTTPS server, enabling quick voice/text notes and mobile topic Q&A.

## 4. Enabling Additional Actions
- Activate and tune the stub actions currently disabled in `brain/actions/definitions/`:
  - `compare`: cross-source contrast and diff synthesis
  - `study`: active-recall flashcards and practice quizzes
  - `gaps`: curriculum and topic coverage gap analysis
  - `repo_review`: structured codebase audit with citations
  - `connect`: non-obvious link discovery across categories
  - `plan`: milestone scheduling grounded in deadlines/tasks
  - `free_reason`: unrestricted reasoning mode clearly labeled as outside-KB

## 5. Git Commit & Push Workflows
- Extend `brain.writes.git_ops` past the `repo_edit` extension point to support user-approved commit message generation, branch creation, and push workflows.

## 6. Handwriting OCR Quality Improvements
- Add page-level layout/equation detection, multi-pass transcription verification for dense math/diagrams, and configurable custom glossaries per academic topic to reduce symbol/terminology errors.
