# CPU-only image, for reproducing the pipeline without a local Python setup.
# The GPU path is deliberately not baked in: this project was developed and run
# on a laptop, and a CUDA image here would imply testing that never happened.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so editing source does not invalidate the layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev]"

COPY tests ./tests
COPY configs ./configs
COPY Makefile ./

# The test suite needs no network and no downloaded structures, so this
# verifies the image at build time.
RUN python -m pytest tests/ -q

CMD ["python", "-m", "aidd.cli", "--help"]
