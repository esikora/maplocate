# Fragment capture tool (validation cases)

A local web page for creating validation fragments together with their ground truth
(for blind tests of `maplocate`: `maplocate validate` and `score`, README-DEV.md). **Start it with**

```powershell
uv run maplocate capture          # serves http://127.0.0.1:8765/index.html and opens the browser
```

The local server is needed for two things:

- **OpenStreetMap tiles.** OSM's tile usage policy requires an HTTP Referer; a page opened
  as `file://` sends none, and OSM answers 403 "Access blocked".
- **Automatic registration of screenshots** (`POST /api/register`), which runs the
  `maplocate` matcher against the local tile cache.

Opening `index.html` directly still works for the other providers and for manual
registration; the page then shows a warning. Internet access is needed for the map tiles
and for Leaflet (unpkg).

## Mode 1: render from a provider

1. Choose a provider: Esri World Imagery, EOX Sentinel-2, OpenStreetMap, OpenTopoMap, a
   custom XYZ template (enter its licence and attribution too), or Bayern DOP/map. Bayern
   is for control cases only, because it is the same source as the reference tiles.
2. Pan the map so that the red cross marks the fragment center, or type coordinates.
3. Set the size (px), source zoom (fractional allowed), display scaling (device pixel
   ratio), rotation and mirroring. Optionally add the Esri labels overlay. The red frame
   shows the footprint.

   The info box shows the resulting **ground resolution (m/px)**, the **scale vs z15**
   and the extent. A colored **scale badge** says where that scale lies relative to the
   search's scale range (engine `hybrid`, today 0.6–1.6):
   - **in range** (green);
   - **edge** (amber): reached only by the ±0.1 refinement;
   - **finer / coarser ×f** (red): outside, with the zoom change that brings it inside,
     e.g. "zoom out 2 levels → 1.00".

   The server serves the range (`/api/matcher`). `MATCHER_SCALES` in `index.html` is the
   fallback for `file://`, and a test keeps it equal to the engine's. The same badge appears:
   - in screenshot mode as an **estimate** (dashed) as soon as a zoom is known, before
     registration, so a screenshot can be retaken at another zoom first;
   - after registration;
   - for the output fragment.

   The **source zoom is independent of the map widget's zoom.** The widget is only for
   navigating. Its current state is shown live above the zoom field ("map view: zoom … ·
   m per CSS px; this screen: … % → m per screen px") and as a scale bar on the map.
   **Use map view zoom + my screen** copies the widget zoom and this screen's display
   scaling into the fragment settings, so the fragment looks like a screenshot of what you
   see. **Keep in sync** does this on every zoom change, until you edit the zoom field
   by hand.
4. **Render fragment**, check the preview, fill in the metadata, then **Download** or
   **Add case to round**.

## Mode 2: register your own screenshot

For Google, Apple, Bing and other sources whose tiles must not be fetched directly:

1. Take the screenshot in the source application. Use a flat (2D) view; tilted 3D views
   have perspective and cannot be registered. Crop away the UI (search box, buttons) if
   possible.
2. Load it. The image is re-encoded as PNG, which drops EXIF/GPS metadata. Choose the
   **source**, and copy the **attribution text** visible on the screenshot.
3. Paste the **map link** of the view, if available:
   - Google `…/@lat,lon,16z` or `…,800m` (+ heading `…,90h`);
   - OSM `#map=z/lat/lon`;
   - Bing `cp=lat~lon&lvl=z`;
   - Apple `ll=lat,lon&z=…`;
   - or plain `lat, lon` (a decimal comma works).

   It sets the approximate position and, if present, the zoom and rotation hints. Without
   a link, type the coordinates or click the map once.
4. Set the display scaling of the screen you took it on. If the link gives no zoom, enter
   the zoom if you know it.
5. **Auto-register.** The local matcher searches the Bavarian reference tiles around the
   position:
   - with a zoom and rotation hint: ≈ 1–3 s;
   - without hints: ≈ 10 s or more;
   - "Mirrored: unknown" tries both orientations.

   It reports score and margin and warns when the result is uncertain.
6. **Verify** renders the reference map at the fitted pose; use the blend slider. Then tick
   **Overlay checked visually**. Saving without that asks for confirmation.
7. Fallback: **Manual point pairs**. Click a point on the screenshot, then the same point
   on the map, 3–6 times. Manual pairs replace an automatic result and report an RMS
   residual.
   - **Screenshot pane:** the mouse wheel zooms at the cursor, dragging pans, and a click
     without dragging sets the point. Use the **− / + / Fit / 1:1** buttons in the pane
     header.
   - **Markers:** each is an open ring with a crosshair, so the exact point stays visible.
   - **Map:** in this mode it shows a crosshair cursor. Dragging still pans. Map markers
     can be dragged to correct a point.
8. Optional **Output fragment**: rotate and/or mirror the registered screenshot to create a
   harder case. The ground truth is computed exactly. Rotations other than multiples of
   90° are cropped to the largest inscribed rectangle of the same aspect ratio.

## Output

**Add case to round** (the main button) downloads the case's files and adds the case to
the round list. **Download only** saves the files without adding the case. **Clear round
list** (red) only empties the browser's list; downloaded files are not affected.

**Buttons:** filled = the main action of a section; outlined = secondary; red = destructive.
**Attribution & licence** of the reference map is collapsed under the provider selection.

**Overlays field:**
- In render mode it follows the labels checkbox and is locked.
- In screenshot mode you set it. It resets to `none` for every newly loaded screenshot.

Per case (`<id>` is random, so the file name reveals nothing):

- `<id>.png` (or `.jpg`): the fragment. Give this to the tool.
- `<id>.gt.json`: the ground truth. **Keep it to yourself** until the predictions of the
  round are frozen.

The round list shows each case's scale, scale group and angle (on the 10° grid or free). A
**summary** above the export counts:
- the scale groups, angles, decoys, layers, sources, methods and overlays;
- the empty attributes (land cover, season, imagery date).

It is the check of the round's composition before the export.

**Correcting a round before its run:**
- `uv run maplocate gt correct <dir>\gt_<round>.json <case> --set season=summer --decoy no --source apple`
  changes attributes, never the pose;
- `uv run maplocate gt remove <dir>\gt_<round>.json <case> --reason "..."` drops an invalid case from the bundle
  and the manifest.

Both log the change in the bundle, rewrite the SHA-256 commitment, and refuse once the round has predictions. Then
**Import round** loads the corrected bundle back into the page, so a later export keeps the corrections.

Per round (**Export round**):

- `manifest_<round>.toml`: case ids, image names and layers. No ground truth; give this to
  the tool.
- `gt_<round>.json`: all ground-truth records of the round.
- `gt_<round>.sha256.txt`: the hash of the bundle, which can be shared beforehand as a
  commitment.

The round list is kept in this browser's local storage as a convenience. The downloaded
files are the actual record.

### Ground-truth record (`mapmatch-validation-gt/1`)

| Field | Meaning |
|---|---|
| `case_id`, `round`, `image`, `image_sha256`, `image_size` | Identify the image (the hash ties GT and image together) |
| `mode` | `render` or `screenshot` |
| `layer` | `by_dop` (aerial) or `by_amtl_karte` (map): which reference layer to search |
| `decoy` | true for fragments outside Bavaria; the correct answer is "not found" |
| `source` | name, provider, URL template, attribution, `same_source_as_reference`, imagery date |
| `license` | **list of licence entries, one per data source used**: the imagery, plus the labels overlay when it was on. Each has `applies_to`, `provider`, `attribution`, `name`, `url` (and `terms`/`item` where known) and `checked: false`. The licence data built into the tool is informational and must be verified by you. |
| `center`, `corners` (tl, tr, br, bl) | lat/lon of the image center and corners |
| `pose.angle_deg` | CCW rotation (OpenCV sense) that turns the north-up map into the image; same convention as maplocate's `Match.angle` |
| `pose.mirrored` | horizontal flip applied after the rotation |
| `pose.scale_z15` | Web-Mercator z15 pixels per image pixel; same as maplocate's `Match.scale` at zoom 15 |
| `pose.m_per_px` | ground resolution at the center |
| `capture` | **Render mode:** source zoom, display scaling, tile zoom, **`labels_overlay`** (true/false), failed tiles, format. **Screenshot mode:** original file name, capture notes, map link (raw and parsed), `output_transform`, and `registration`: `method` (`auto` or `manual`), `verified_visually`, the screenshot's own pose, plus the auto score, margin and search settings, or the manual point pairs and RMS residual |
| `attributes` | land cover, season, **`overlays`** (set to `labels` automatically when the labels overlay was rendered), notes |

## Notes

- Use the providers within their terms: light, interactive use with attribution. The tool
  loads only the tiles needed for one fragment. Automatic registration may download a
  few dozen missing reference tiles, paced at 0.25 s per request.
- **Ground truth from automatic registration depends on the matcher.** The record says
  which method was used, so that the validation can check for bias.
  Register hard cases manually rather than dropping them.
- Tests:
  - `node tools/fragment_capture/test_geometry.js` (also run by `pytest`):
    - pose math, composition of output transforms, map link parsing, scale groups and the zoom hint.
  - `tests/test_capture.py`: registration on a cut from the cache.
    It also checks that the page's built-in scale range (`MATCHER_SCALES`) equals the engine's (`/api/matcher`).
  - End to end (2026-11-08):
    - fragments rendered in headless Chrome were matched by `maplocate` with the exported
      pose;
    - `/api/register` recovered an Esri fragment (30°) from 800 m away within 2–6 m;
    - OSM tiles load via the local server.
  - UI behavior (overlays sync, zoom at the cursor, pan versus click, draggable markers) was
    checked with a scripted headless-browser test (2026-11-08, scratch only).
  - Auto-registration on real screenshots (2026-12-11):
    - it registered all 7 screenshots of two test rounds, to within 2–21 m;
    - a Google link's "m" value is no longer used as a scale hint (it was 2.4–5.9× off);
    - check the result with the overlay, and use manual point pairs when the margin is below 0.1.
- Test hook for automation:
  `index.html#auto&provider=esri&lat=..&lon=..&zoom=15&dpr=1&w=400&h=300&angle=30&mirror=0&labels=0`
  renders the fragment and writes `{gt, png}` into the hidden `#auto-out` element.
