# Contributing to AffectLens Studio

Contributions, bug reports, algorithm improvements, and prompt presets are welcome!

## Development Setup

```bash
# 1. Clone and bootstrap Python 3.12 + Node frontend
git clone https://github.com/KevinShen137/AffectLens.git
cd AffectLens
./scripts/setup.sh

# 2. Optional extras (41-AU Neural FACS + FunASR CAM++ Voiceprint / SER)
uv pip install --python .venv/bin/python -e ".[dev,neural-au,ser]"

# 3. Run backend + frontend with hot reload
./scripts/dev.sh
```

## Verification Before Opening a Pull Request

Please ensure both backend and frontend test suites and builds pass cleanly:

```bash
# Backend tests (no live external API keys required)
.venv/bin/pytest -q

# Frontend type-check, production build, and unit tests
cd frontend
npm run build
node --test tests/*.test.mjs
```

## Guidelines

- **Never commit real credentials, `.env`, `data/runtime_settings.json`, or personal video/session data.**
- Keep streaming video I/O frame-by-frame (`cv2.VideoCapture` seek/read) so large videos (1 GB+) never load fully into RAM.
- Follow the existing FastAPI Pydantic schema contracts in `backend/schemas.py` and mirrored TypeScript types in `frontend/src/types/analysis.ts`.
- Document any new scientific cues, AU mappings, or behavioral heuristics with clear references and probabilistic disclaimers.
