# Third-Party Notices

Alexandria incorporates architectural patterns and adapted algorithms from the following
open-source work:

- **distill** (`https://github.com/Santhosraj/distill`), MIT License, Copyright (c) Santhosraj Arumugam.
  - Adapted concepts and patterns: wake/sleep separation, secret scrubbing patterns, prompt-injection
    tripwire patterns, heading-aware chunking, ACL intersection and pre-ranking filtering, relative
    similarity floor for RRF hybrid search, graceful structured-output fallback for local LLMs, and
    the read-and-flag agent MCP tool model.

- **mnemosyne (`mnemosy-ai`)** (`https://github.com/28naem-del/mnemosyne`), MIT License, Copyright (c) 2024-2026 Mnemosy Contributors.
  - Adapted concepts and patterns: unit-to-unit premise dependency cascade, ancestry-disjoint
    corroboration (`ancestry-disjoint-v1`), guarded 1-edit OSA fuzzy lexical fallback, native
    retrieval abstention reasons, whole-envelope token-budgeted `get_context`, retrieval `bisect`
    debugging, and the offline adversarial poisoning benchmark taxonomy.

Runtime Python dependencies are declared in `pyproject.toml` and governed by their respective
open-source licenses.
