# Hardware document sources

This directory builds the assembly manual, sourcing guide and frame
cut-and-drill drawings. Edit the sources here and regenerate the documents.
The surrounding website pages live in [docs/](../../docs/).

## Where to edit

Paths in this table are relative to this directory.

| What to change | Source |
| --- | --- |
| Parts to buy, quantities and specifications | [Purchasing BOM](bom/bom.json) |
| Suppliers, prices and ordering instructions | [Chinese edition](sourcing/vendors/cn.json) · [English edition](sourcing/vendors/global.json) |
| Optional tools and their suppliers | [Optional tools](sourcing/optional_tools.json) |
| Assembly instructions and chapter order | [Manual chapters](manual/content/), loaded in filename order |
| Manual layouts, validation and styles | [Page renderer](manual/build.py) · [page schema](manual/schema.py) · [stylesheet](assets/manual/styles.css) |
| How supplier data is read, matched and displayed | [File loading and saving](sourcing/loader.py) · [row matching](sourcing/rows.py) · [link handling](sourcing/links.py) · [HTML rendering](sourcing/build.py) |
| Sourcing guide appearance and checklist behavior | [Stylesheet](assets/sourcing/styles.css) · [checklist script](assets/sourcing/checklist.js) |
| Extrusion cut list, cross sections and sheet layout | [Cut list](drawing/extrusion_parts.py) · [profile outlines](drawing/profiles.py) · [drawing renderer](drawing/extrusion.py) |
| Dimensions shared with the CAD models | [Travel and rail lengths](../assembly/travel_ranges.py) · [extrusion profiles](../parts/standard/extrusion_spec.py) · [rail mounting holes](../parts/standard/mgn9h_spec.py) |
| Published HTML and drawing PDF filenames | [Document filenames](filenames.py) |
| Date on the manual cover and drawing footer | [MANUAL_VERSION](MANUAL_VERSION) |

Change the document date only when requested. Opening a sourcing guide with
a new date starts a fresh purchase checklist. Hardware releases use a
separate version number.

## How the purchasing list is shared

All three documents read the same bill of materials (BOM). Edit a part or its
quantity in [the purchasing BOM](bom/bom.json). Each vendor row uses the
same literal `part_id` as its BOM row. Dimension tokens such as
`{X_RAIL_LENGTH}` expand in specifications and supplier text. They remain
literal in part IDs.

The [manual's BOM chapter](manual/content/11_bom.json) includes the list
with `"rows_source": "bom"`. CAD can also generate a parts list for an
individual assembly step. Those lists describe what goes into each step.

## Build and check

Run these commands from the repository root. See the [hardware guide](../README.md)
for prerequisites and test commands.

| Command | Result |
| --- | --- |
| `make manual` | Build assembly models and illustrations, then the manuals (HTML and PDF) and sourcing guides (HTML). |
| `make hw-drawing` | Build frame cut-and-drill drawings in HTML and PDF. |
| `make hw-sourcing` | Rebuild the sourcing guides. Existing vendor files are left unchanged. If one is missing, a successful build of that edition creates it with one ID-only row per BOM part. |
| `make hw-sourcing ARGS=--scaffold` | After each edition renders, save its vendor rows in BOM order. Keep matching rows, add missing IDs and drop rows whose IDs are no longer in the BOM. |
| `make hw-check` | Check that procedures, figures, manual references, vendor rows and extrusion lengths agree. |

The English and Chinese editions are written under `hardware/output/` in
`manual/`, `sourcing/` and `drawing/`. Set `PHYSICLAW_HW_OUTPUT` to choose
another output root. Vendor JSON stays in the source tree, including files
created or rewritten by the sourcing build.

If the manual's illustrations are missing or out of date, regenerate them
with `make hw-build` first. Use a dedicated output directory for the manual.
Before writing a new edition, the builder removes `*.html` and `*.pdf`
from that directory and `*.svg` from its `assets/` subdirectory, even for
a single-language build. PDF builds use Chrome or Chromium by default. On
Windows, the manual can also use Edge with `make hw-manual-pdf ARGS="--browser edge"`.

### Manual pages

- Give each page a unique ID and use that ID in table-of-contents references.
  Include the shared purchasing table in one BOM page.
- For localized text, provide an `en` value. A missing, empty or null `zh`
  value falls back to English.
- Reference figures by SVG filename, without a directory. Include units on
  nonzero inline CSS lengths such as `width` and `margin`.
- When adding a layout or field, update both the page schema and the renderer.
  Manual builds and `make hw-check` reject duplicate JSON keys, unknown
  fields and incorrect field types. Inspect the rendered pages to check
  layout and pagination.

## Review supplier links

Run `make hw-url` to review up to three Taobao/Tmall links and three
AliExpress links. Each marketplace is ranked separately, starting with the
links shown least often in the past 30 days.

In an interactive terminal, press a key to open the next link or press `q`
or Esc to quit. **Every displayed link is recorded as checked**, even if
you quit before opening it. Piping the output records the same history
without opening browser tabs.

History defaults to `hardware/output/.url-checks.json` and follows
`PHYSICLAW_HW_OUTPUT`. Use `make hw-url ARGS=--verbose` to see full
specifications or `make hw-url ARGS="--state /path/to/history.json"` to
choose a different history file.
