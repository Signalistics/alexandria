# Third-Party Notices

Alexandria incorporates architectural patterns and adapted algorithms from the following
open-source work:

- **distill** (`https://github.com/Santhosraj/distill`), MIT License, Copyright (c) Santhosraj Arumugam.
  - Adapted concepts and patterns: wake/sleep separation, secret scrubbing patterns, prompt-injection
    tripwire patterns, heading-aware chunking, ACL intersection and pre-ranking filtering, relative
    similarity floor for RRF hybrid search, graceful structured-output fallback for local LLMs, and
    the read-and-flag agent MCP tool model.

Runtime Python dependencies are declared in `pyproject.toml` and governed by their respective
open-source licenses.
