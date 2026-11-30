---
paths:
  - "server/main.py"
  - "server/responses.py"
  - "server/config.py"
  - "server/*/routes.py"
  - "server/login/password.py"
  - "src/alphauniverse/dataset/dataset.py"
  - "src/alphauniverse/encoding/store.py"
  - "src/alphauniverse/predictions/store.py"
  - "src/alphauniverse/predictions/whole_mode.py"
  - "src/alphauniverse/search/pql.py"
  - "src/alphauniverse/text_search/text_search.py"
  - "src/alphauniverse/config.py"
  - "modal_app.py"
---

# Backend

- The server only reads and never generates/modifies artifacts.
- Anything a request would otherwise load first is loaded in `lifespan`, except the Hugging Face dataset, text search's WeMM-Embedding and vectors, and a galaxy's agreement matrix, which load on first use.
- Every endpoint has a typed response: a pydantic model for JSON, or a `responses=` entry naming the content type for binary bodies, so the generated client can type it.
- A deliberate error is an `HTTPException` with a message.
- A change to a route or response model regenerates `web/openapi.json`, makes the smallest web app change that keeps `bun run check` passing, all in the same pull request.
- Constants used by more than one library module live in `src/alphauniverse/config.py`; constants only the server uses, and the server's artifacts, live in `server/config.py`.
