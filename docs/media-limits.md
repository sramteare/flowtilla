# Media inputs: documented limits (P4.1)

What Flowtilla's request translation and vision path accept against Basalt v0.10.0's Python server (`serve/`). The full
case-by-case inventory behind this page lists 105 media cases: 77 matched Python as they stood, the others are ported or
listed here.

The rule: an input this port cannot carry is refused with a 400 that names it. It is never accepted and dropped.
Every refusal below is pinned by a test. In the Python-made goldens such a case is marked `rust_differs`, together with
the Rust text it must answer.

## Refused here, read by Python

| input | Python | Flowtilla | why |
| --- | --- | --- | --- |
| PDF document (Anthropic `document` base64, chat `file`, Responses `input_file`; by `application/pdf` or the `%PDF-` sniff) | text layer per page, plus the main image of sparse pages (`serve/api/documents.py::_read`) | 400 `document '<name>': PDF documents are not read by this server yet (text documents are)` | no PDF reader in the dependency set; adding one is the user's call |
| Word, PowerPoint or Excel document (`.docx`, `.pptx`, `.xlsx`, by media type or the zip's part names) | text (`serve/api/documents.py::_read_office`) | 400 `document '<name>': Word (.docx) documents are not read by this server yet (text documents are)` (or the PowerPoint/Excel label) | no zip or XML reader in the dependency set. The kind is found by scanning the bytes for the part names, not by opening the zip |
| document named by URL or path (Anthropic `source.type: "url"`, `file_url`) | fetched under the request's image-source policy (`serve/api/documents.py::_fetch`) | 400 `document '<name>': documents named by URL or path are not read by this server yet; send the file's bytes` | the translation runs before the route stamps the request's image policy; fetching here needs a design step |
| AVIF and HEIF images | decoded by Pillow (when its plugin is present) | 400 `the image could not be read: not a format this server decodes` (Python's own text for a format it cannot open) | no AVIF/HEIF decoder in the dependency set |
| `/v1/messages/count_tokens` with images or videos | runs the media checks, encodes the media and counts its tokens (`serve/handler_raw.py::_count_tokens`) | the same media refusals, then 400 `counting tokens for a request with images or videos is not supported by this server yet` | this route has no path to the encoder yet. A refusal replaces the short count it used to give |

A document error Python shares (bad base64, `file_id`, a media type not read, not UTF-8, `pages` on a text document) is
raised at the input item that holds it, as Python raises it. A port-only refusal from the table above is deferred, as
far as the Responses translation can, so that a later refusal Python would reach still wins.

## Smaller known differences

- Python's `repr()` escapes unassigned code points (`Cn`). The document errors' quoted names leave them raw: escaping
  them would need a Unicode table we do not carry. Every other non-printable character is escaped from a table that
  Python generates (`tools/p41_documents_fixtures.py`, `nonprintable_ranges`).
- `--media-cache` (in-engine embedding handles) is not wired. This affects performance only, not which inputs are
  accepted.
- After the fixed part of an image refusal (`the image could not be read (...)`), the decoder's own error text differs
  between Pillow and the `image` crate.
- JPEG decoders round differently: rotated JPEG pixels can differ slightly from Pillow's.

## Limits that match Python

- 32 MiB per image, 1 GiB of media per request, a 2 GiB waiting pool (409 when full), the 413 body limit.
- 64 MiB per document after base64.
- 64 Mi pixels per image: above Pillow's decompression-bomb threshold (178,956,970 pixels) the text is `the image is
  larger than 64 megapixels`; between the two limits it is `the image is <w>x<h> pixels; the limit is 64 megapixels`.
- No limit on the number of images per request, on either side.
- Video sampling: `fps` above 0 and at most 60, `max_frames` from 4 to 768.
- Grey PFM (`Pf`) is read. RGB PFM (`PF`) and PAM (`P7`) are refused as Pillow 12.3.0 refuses them.
- Audio parts are dropped silently in chat and Anthropic requests, as Python drops them. Responses `input_audio` is
  refused, as in Python.
