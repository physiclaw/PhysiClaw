.PHONY: test-bootstrap test test-cov test-all-cov test-fast test-encoding test-encoding-0 test-encoding-1 test-slow test-integration test-all testall test-ui mutate lint fmt typecheck loc help firmware esp32-check pcb-build pcb-check pcb-bundle bump build publish release release-check release-start release-status release-approve release-watch docs-deploy check-site-assets \
        manual video video-hd hw-help hw-parts hw-build hw-blender hw-video hw-check hw-step hw-print hw-manual hw-manual-pdf hw-sourcing hw-url hw-drawing hw-rebuild hw-preflight hw-prepare hw-verify hw-publish hw-release

PY ?= uv run
PYTHON ?= $(PY) python
CARGO ?= cargo

# Collecting tests imports CAD modules, so sync both dependency groups.
PYTEST = $(PY) --locked --group dev --group cad pytest
# Keep the source in pyproject.toml so relative paths merge across OS checkouts.
COVERAGE = --cov --cov-report=term-missing --cov-report=html --cov-branch

# External -f callers can override the script path. The hook stays relative to their
# working directory. Export paths as data to avoid shell interpolation.
DOCS_DEPLOY_SCRIPT ?= scripts/docs_deploy.py
export DOCS_DEPLOY_SCRIPT

# Only geometry commands need CAD dependencies.
HW     = $(PY) --locked --group cad python -m hardware
HW_DOC = $(PY) --locked python -m hardware

# Passed as data through the environment, never interpolated into a shell command.
export HW_VERSION

need-args = $(if $(strip $(ARGS)),,$(error usage: make $@ ARGS=$(1)))

# Release options are passed as data, never interpolated into shell commands.
export VERSION VERBOSE RUN_ID JSON

help:
	@echo "Targets:"
	@echo "  help                  - show this list (the default make target)"
	@echo "  test-bootstrap        - prepare the locked dev + CAD test environment"
	@echo "  test                  - fast unit suite (excludes slow + integration)"
	@echo "  test-cov              - fast suite with coverage report (term + html)"
	@echo "  test-all-cov          - all Python tests with subprocess and branch coverage"
	@echo "  test-fast             - alias for test"
	@echo "  test-encoding         - strict encoding regressions with UTF-8 mode off and on"
	@echo "  test-slow             - only @pytest.mark.slow"
	@echo "  test-integration      - only @pytest.mark.integration"
	@echo "  test-all              - all Python tests, including slow and integration"
	@echo "  testall               - alias for test-all"
	@echo "  test-ui               - JavaScript UI tests (Node.js 22+)"
	@echo "  mutate MOD=path       - mutmut on a path (e.g. MOD=src/physiclaw/agent/engine/validator.py)"
	@echo "  lint                  - ruff check + format check (repository Python files)"
	@echo "  fmt                   - ruff format (repository Python files)"
	@echo "  typecheck             - mypy on all Python sources and tests"
	@echo "  loc                   - Total = Code + Test + PCB + Text (NO_COLOR=1 for plain output)"
	@echo "  pcb-check             - run the PCB Python tests without KiCad"
	@echo "  pcb-build             - build PCW-MC-01 and PCW-MC-R5 (use --board in ARGS to select one)"
	@echo "  pcb-bundle            - verify and package both existing builds in release-bundle/pcb/"
	@echo "  firmware              - build Paw for both boards at firmware/esp32/target/paw.zip"
	@echo "  esp32-check           - format checks, Clippy, Rust tests and serial protocol tests"
	@echo "  bump [VERSION=X.Y.Z]   - increment a stable version's patch number by default."
	@echo "                          Set VERSION explicitly for major/minor/prereleases."
	@echo "                          Commits version + lockfile locally; push main before release."
	@echo "  build                 - uv build wheel + sdist for the version in pyproject.toml"
	@echo "  release-check         - check lockfile, upstream and exact-commit main CI; no tag/push."
	@echo "  release-start         - repeat preflight, push the version tag and start release CI."
	@echo "  release-status        - show release progress and the next action (read-only)."
	@echo "  release-approve       - approve PyPI publication after release checks pass."
	@echo "  release-watch         - follow CI to completion (read-only)."
	@echo "                          Uses this version + commit; RUN_ID=ID selects a specific run."
	@echo "                          Status/approval/watch require gh; JSON=1 for status/approval."
	@echo "  release, publish      - compatibility aliases for release-start."
	@echo "                          VERBOSE=1 shows command logs; NO_COLOR=1 disables color."
	@echo ""
	@$(MAKE) --no-print-directory hw-help

test-bootstrap:
	$(PYTEST) --version

test:
	$(PYTEST)

test-cov:
	$(PYTEST) $(COVERAGE)

test-all-cov:
	$(PYTEST) -m "" $(COVERAGE)

test-fast: test

# PEP 597 catches implicit encodings at runtime; PEP 686 recommends testing
# with UTF-8 mode disabled and enabled. Subprocess regressions forward the flags.
ENCODING_TESTS = tests/test_text_encoding.py tests/common/test_text.py tests/scripts/test_eval_context.py tests/scripts/test_loc.py tests/cli/test_session_debug.py tests/hardware/documents/sourcing/test_urls.py
test-encoding:
	$(MAKE) test-encoding-0
	$(MAKE) test-encoding-1

test-encoding-0 test-encoding-1:
	$(PYTHON) -X utf8=$(@:test-encoding-%=%) -X warn_default_encoding -W error::EncodingWarning -m pytest $(ENCODING_TESTS)

test-slow:
	$(PYTEST) -m slow

test-integration:
	$(PYTEST) -m integration

test-all:
	$(PYTEST) -m ""

testall: test-all

# Node.js 22 can report success for an empty test glob. Keep expansion in Node
# so the same recursive pattern works across shells.
UI_TEST_GLOB := tests/**/test_*_ui.cjs
test-ui:
	@node -e "if (!require('node:fs').globSync(process.argv[1]).length) throw Error('No UI test files found')" "$(UI_TEST_GLOB)"
	node --test "$(UI_TEST_GLOB)"

mutate:
	$(if $(strip $(MOD)),,$(error usage: make mutate MOD=src/physiclaw/<path>))
	$(PY) mutmut run --paths-to-mutate "$(MOD)"

lint:
	$(PY) ruff check .
	$(PY) ruff format --check .

fmt:
	$(PY) ruff format .

# Scope and settings live in [tool.mypy] in pyproject.toml.
typecheck:
	$(PY) --locked --group typecheck mypy --config-file pyproject.toml

# Standalone report; uv installs only the small counting / display dependencies.
loc:
	@$(PY) scripts/loc.py

# Standalone PEP 723 script; uv supplies the image build dependencies.
firmware:
	@$(PY) --script firmware/esp32/bundle.py

# Run with the host compiler. Only device builds need the Xtensa toolchain.
esp32-check:
	$(CARGO) fmt --manifest-path firmware/esp32/Cargo.toml --check
	$(CARGO) clippy --locked --manifest-path firmware/esp32/Cargo.toml --all-targets -- -D warnings
	$(CARGO) test --locked --manifest-path firmware/esp32/Cargo.toml
	$(PYTHON) -m pytest -q firmware/esp32/tests

pcb-check:
	$(PYTEST) -m "" tests/pcb

pcb-build:
	@$(PY) pcb/build.py $(ARGS)

pcb-bundle:
	@$(PY) --locked python -m pcb.bundle

# Keep release steps sequential under make -j. Use --no-project to check the tree
# before syncing dependencies. See RELEASING.md.
bump build publish release release-check release-start release-status release-approve release-watch:
	@$(PY) --no-project python scripts/release.py $@

# Hardware targets accept flags through ARGS, e.g. make hw-build ARGS="--bom".

hw-help:
	@echo "Hardware - run from the repository root:"
	@echo ""
	@echo "  Local work (no upload):"
	@echo "    make manual                         Build CAD -> manual HTML/PDFs -> sourcing HTML"
	@echo "    make hw-build [ARGS=--bom]           Build assembly STEP models and SVG illustrations"
	@echo "    make hw-check                       Check hardware source consistency"
	@echo "    make hw-url                         Review up to 3 Taobao/Tmall links and up to 3 AliExpress links"
	@echo "    make hw-prepare HW_VERSION=X.Y       Build and verify a local release bundle; reuse cache"
	@echo "    make hw-verify HW_VERSION=X.Y        Verify an existing bundle without rebuilding"
	@echo ""
	@echo "  Release (commit and push main first):"
	@echo "    make hw-release HW_VERSION=X.Y       Prepare -> verify -> publish -> deploy and check sites"
	@echo "    make hw-publish HW_VERSION=X.Y       Publish a prepared bundle -> deploy and check sites"
	@echo "    make hw-preflight HW_VERSION=X.Y     Check Git/GitHub readiness; no upload"
	@echo "    make docs-deploy [HW_VERSION=X.Y]    Trigger docs, wait for readiness, check both sites"
	@echo "    make check-site-assets [HW_VERSION=X.Y]  Check both sites without deploying"
	@echo "      DOCS_DEPLOY_SCRIPT=path overrides the driver location for external -f use"
	@echo ""
	@echo '  Build or edit one output (flags through ARGS="..."):'
	@echo "    make hw-step ARGS=belt_20_clamp      Build one assembly step and its cumulative parts list"
	@echo "    make hw-blender [ARGS=23]            Generate assembly scenes or use ARGS=--pictures for stills"
	@echo "    make hw-video [ARGS=01]              Render a chapter or the full film"
	@echo "    make video [ARGS=01]                 Render at 540p (alias for hw-video)"
	@echo "    make video-hd [ARGS=01]              Render at 1080p"
	@echo '      Both use high quality by default. Preview with ARGS="--quality low".'
	@echo "      Rerun the same command without --force to resume."
	@echo "      VERBOSE=1 shows Blender logs. NO_COLOR=1 disables color."
	@echo "    make hw-parts                       Export part STEPs"
	@echo "    make hw-print                       Package custom parts for 3D printing"
	@echo "    make hw-manual                      Build bilingual manual HTML"
	@echo "    make hw-manual-pdf                   Build bilingual manual HTML and PDFs"
	@echo "    make hw-sourcing                    Build bilingual sourcing guides"
	@echo "    make hw-drawing                     Build frame cut-and-drill drawings (HTML and PDF)"
	@echo ""
	@echo "  Force rebuild:"
	@echo "    make hw-rebuild [ARGS=--bom]         Same as hw-build; bypass CAD cache"
	@echo ""
	@echo "  Options: make hw-build ARGS=--help (also works for other build commands)"
	@echo "  Guide: hardware/README.md"

# Keep the document builds after CAD, even under make -j; stop on failure.
manual:
	@$(MAKE) --no-print-directory hw-build
	@$(MAKE) --no-print-directory hw-manual-pdf
	@$(MAKE) --no-print-directory hw-sourcing

hw-parts:
	@$(HW) parts $(ARGS)

hw-build:
	@$(HW) build $(ARGS)

hw-blender:
	@$(HW) blender $(ARGS)

video: hw-video

hw-video:
	@$(HW) blender --video $(ARGS)

video-hd:
	@$(HW) blender --video --resolution 1080p $(ARGS)

hw-check:
	@$(HW_DOC) check $(ARGS)

hw-step:
	$(call need-args,<procedure_stem>)
	@$(HW) step $(ARGS)

hw-print:
	@$(HW) print $(ARGS)

hw-manual:
	@$(HW_DOC) manual $(ARGS)

hw-manual-pdf:
	@$(HW_DOC) manual --pdf $(ARGS)

hw-sourcing:
	@$(HW_DOC) sourcing $(ARGS)

hw-url:
	@$(HW_DOC) url $(ARGS)

# The supplier drawing shares cut and drill dimensions with the assembly.
hw-drawing:
	@$(HW_DOC) drawing --pdf $(ARGS)

# Same assembly build and flags as hw-build, bypassing persistent cache reads.
hw-rebuild:
	@$(HW) build --no-cache $(ARGS)

# Keep each hardware release workflow in one recipe to preserve order under
# make -j. Only hw-release and hw-publish upload assets.
hw-preflight:
	@$(HW_DOC) release preflight $(ARGS)

hw-prepare:
	@$(HW) release prepare $(ARGS)

hw-verify:
	@$(HW_DOC) release verify $(ARGS)

hw-release:
	@$(HW) release deploy $(ARGS)

hw-publish:
	@$(HW_DOC) release publish $(ARGS)

# The docs build pulls assets from the latest hardware release. Keep the deploy hook
# secret because anyone with the URL can trigger a build.
docs-deploy:
	@$(PYTHON) -c "import os, runpy; runpy.run_path(os.environ['DOCS_DEPLOY_SCRIPT'], run_name='__main__')"

check-site-assets:
	@$(PYTHON) -c "import os, runpy, sys; sys.argv.append('--check-only'); runpy.run_path(os.environ['DOCS_DEPLOY_SCRIPT'], run_name='__main__')"
