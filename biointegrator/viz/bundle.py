"""Bundle the web viewer into one self-contained HTML file that opens from disk.

Why this exists
---------------
The viewer is written as ES modules, and browsers refuse to ``import`` a module
over ``file://`` (the origin is opaque).  That is fine when the page is served -
``python serve.py`` does exactly that - but it means "double-click index.html" and
"open the file I was emailed" both fail, and it means the viewer is unusable
anywhere the user's browser cannot reach the machine that runs the server.  On a
locked-down or remote desktop that is not a hypothetical: the browser and the
process starting the server can be in different network namespaces, so
``127.0.0.1:8765`` is refused even though the server is listening.

So this tool produces ``web/biointegrator-viewer.html``: one file, no server, no
network, containing

* every module of the viewer, concatenated in dependency order and rewritten from
  ESM (``import`` / ``export``) into plain function declarations that return their
  exports;
* the sample models and the run index embedded as JSON;
* a bootstrap that answers ``fetch`` for those embedded paths and then starts the
  same application the served page starts.

How the rewrite works (and its one rule)
----------------------------------------
Each module becomes ``function __module_x() { ...; return { ...exports }; }`` and
every module object is stored in one registry object.  Import bindings become
``const name = __modules['./y.js'].name;`` executed inside the module body, which
preserves ESM's live-binding *read* semantics for the identifiers this code uses
(it never mutates an imported binding).  Aliases (``import { a as b }``) are
handled, and any unknown import form is a hard error rather than a silent
omission - a bundle that quietly drops an import is worse than no bundle.

The generated file is checked in, and ``web/tests/test_web_viewer.py`` refuses a
bundle that is stale relative to the sources, so the two cannot drift.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..logging_setup import configure_logging, get_logger

__all__ = [
    "BUNDLE_NAME",
    "BUNDLE_ENTRY_CALL",
    "build_bundle",
    "collect_data",
    "module_order",
    "rewrite_module",
    "main",
]

_log = get_logger(__name__)

#: File name of the generated single-file viewer.
BUNDLE_NAME = "biointegrator-viewer.html"

#: The statement that starts the application inside the bundle.  Kept as a
#: constant because the tests assert that a generated file contains it: a bundle
#: that defines every module and then never calls one is a blank page.
BUNDLE_ENTRY_CALL = "__bi_module('./boot.js').boot(document.getElementById('root'))"

#: Entry point of the application (everything else is reachable from it).
ENTRY_MODULE = "app/js/boot.js"

#: Directories whose JSON is embedded: ``{url prefix: directory}``.
EMBEDDED_DATA: dict[str, str] = {
    "models": "models",
    "runs": "runs",
}

_IMPORT_RE = re.compile(
    r"^[ \t]*import\s+(?P<clause>[^;]+?)\s+from\s+['\"](?P<spec>[^'\"]+)['\"]\s*;?[ \t]*$",
    re.MULTILINE,
)
_EXPORT_BLOCK_RE = re.compile(
    r"^[ \t]*export\s*\{(?P<names>[^}]*)\}\s*;?[ \t]*$",
    re.MULTILINE,
)
_EXPORT_DECL_RE = re.compile(r"^[ \t]*export\s+(?=(?:async\s+)?(?:function|class|const|let|var)\b)", re.MULTILINE)


class BundleError(RuntimeError):
    """Raised when a module cannot be rewritten into the bundle."""


def _read(path: Path) -> str:
    """Read a UTF-8 file, normalising line endings so output is byte-stable."""
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _imports(source: str, where: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Extract ``(specifier, [(imported, local), ...])`` for every static import.

    Only the two forms this codebase uses are accepted - a default import or a
    named list, with optional aliases.  Anything else raises, because a bundle
    that silently drops a binding fails at run time in a way that is hard to trace
    back to the bundler.
    """
    found: list[tuple[str, list[tuple[str, str]]]] = []
    for match in _IMPORT_RE.finditer(source):
        clause = match.group("clause").strip()
        spec = match.group("spec")
        if clause.startswith("{"):
            body = clause.strip("{} \t\n")
            pairs: list[tuple[str, str]] = []
            for item in body.split(","):
                item = item.strip()
                if not item:
                    continue
                if " as " in item:
                    imported, local = (part.strip() for part in item.split(" as ", 1))
                else:
                    imported = local = item
                if not re.fullmatch(r"[A-Za-z_$][\w$]*", imported) or not re.fullmatch(
                    r"[A-Za-z_$][\w$]*", local
                ):
                    raise BundleError(f"{where}: unsupported import binding {item!r}")
                pairs.append((imported, local))
            found.append((spec, pairs))
        elif re.fullmatch(r"[A-Za-z_$][\w$]*", clause):
            found.append((spec, [("default", clause)]))
        else:
            raise BundleError(f"{where}: unsupported import clause {clause!r}")
    return found


def _exports(source: str, where: str) -> list[tuple[str, str]]:
    """Extract ``(exported, local)`` pairs from a module's export statements."""
    pairs: list[tuple[str, str]] = []
    for match in _EXPORT_BLOCK_RE.finditer(source):
        for item in match.group("names").split(","):
            item = item.strip()
            if not item:
                continue
            if " as " in item:
                local, exported = (part.strip() for part in item.split(" as ", 1))
            else:
                local = exported = item
            pairs.append((exported, local))
    for match in _EXPORT_DECL_RE.finditer(source):
        rest = source[match.end():]
        name_match = re.match(r"(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", rest)
        if name_match:
            pairs.append((name_match.group(1), name_match.group(1)))
            continue
        name_match = re.match(r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)", rest)
        if not name_match:
            raise BundleError(f"{where}: cannot determine the name of an exported declaration")
        pairs.append((name_match.group(1), name_match.group(1)))
    return pairs


def rewrite_module(source: str, path: str, where: str) -> str:
    """Rewrite one ES module into a body that returns its exports.

    Parameters
    ----------
    source:
        Module text.
    path:
        Module path relative to the web root, used as its registry key.
    where:
        Human-readable location for error messages.

    Returns
    -------
    str
        JavaScript for ``function __module_<n>() { <body> return {...}; }``'s body,
        with imports replaced by registry lookups.
    """
    exports = _exports(source, where)
    if not exports:
        raise BundleError(f"{where}: module exports nothing (is it a module at all?)")

    body = _EXPORT_BLOCK_RE.sub("", source)
    body = _EXPORT_DECL_RE.sub("", body)

    def replace_import(match: re.Match[str]) -> str:
        clause = match.group("clause").strip()
        spec = match.group("spec")
        pairs = _imports(f"import {clause} from '{spec}';", where)[0][1]
        if any(imported == "default" for imported, _ in pairs):
            raise BundleError(f"{where}: default imports are not supported ({spec})")
        # Destructuring syntax is ``{ exported: local }`` - the *opposite* order from
        # the import statement it replaces.  Emitting ``{ local: exported }``
        # silently drops every alias (``import { boot as start }`` became
        # ``const { boot }``, i.e. a redeclaration of the local name), which is why
        # web/tests/test_web_viewer.py now pins an aliased import end to end.
        bindings = ", ".join(f"{imported}: {local}" for imported, local in pairs)
        return f"const {{ {bindings} }} = __bi_module('{spec}');"

    body = _IMPORT_RE.sub(replace_import, body)

    export_lines = ", ".join(f"{exported}: {local}" for exported, local in exports)
    return f"{body}\nreturn {{ {export_lines} }};\n"


def module_order(web_root: Path, entry: str = ENTRY_MODULE) -> list[str]:
    """Resolve the module graph from ``entry`` depth-first, dependencies first.

    Paths are returned with forward slashes and relative to ``web_root``, so the
    order is identical on Windows and POSIX (``Path`` would hand back
    ``app\\js\\engine.js`` on Windows, which silently breaks every comparison
    against a registry key - and did).
    """
    resolved: list[str] = []
    state: dict[str, str] = {}

    def visit(path: str, stack: list[str]) -> None:
        if state.get(path) == "done":
            return
        if state.get(path) == "visiting":
            cycle = " -> ".join([*stack, path])
            raise BundleError(f"circular module dependency: {cycle}")
        state[path] = "visiting"
        source = _read(web_root / path)
        for spec, _pairs in _imports(source, path):
            if not spec.startswith("."):
                raise BundleError(f"{path}: bare import {spec!r} is not supported")
            target = ((Path(path).parent / spec).as_posix()).lstrip("./")
            if not (web_root / target).is_file():
                raise BundleError(f"{path}: import {spec!r} does not resolve to a file")
            visit(target, [*stack, path])
        state[path] = "done"
        resolved.append(path)

    visit(entry.replace("\\", "/"), [])
    return resolved


def _key(path: str) -> str:
    """Registry key for a module path, matching how imports are written."""
    return f"./{Path(path.replace(chr(92), '/')).name}"


def collect_data(web_root: Path) -> dict[str, Any]:
    """Embed the model library and run index as a JSON payload.

    Only JSON is embedded: it is the viewer's read path, and it keeps the bundle
    a plain HTML file.  CSV result tables would double the size for a feature
    (the runs tab) that the embedded index already summarises.
    """
    payload: dict[str, Any] = {}
    for prefix, directory in EMBEDDED_DATA.items():
        root = web_root / directory
        if not root.is_dir():
            _log.warning("no %s/ directory to embed", directory)
            continue
        for path in sorted(root.rglob("*.json")):
            url = f"/{prefix}/{path.relative_to(root).as_posix()}"
            payload[url] = json.loads(_read(path))
            _log.debug("embedded %s (%d bytes)", url, path.stat().st_size)
    return payload


def build_bundle(
    web_root: Path | str,
    *,
    output: Path | str | None = None,
    title: str = "BioIntegrator V2 Viewer (offline)",
) -> Path:
    """Write the single-file viewer and return its path.

    Parameters
    ----------
    web_root:
        Directory holding ``app/``, ``models/`` and ``runs/``.
    output:
        Destination file; defaults to ``<web_root>/biointegrator-viewer.html``.
    title:
        HTML title of the generated page.

    Returns
    -------
    pathlib.Path
        The file that was written.
    """
    root = Path(web_root)
    entry = root / ENTRY_MODULE
    if not entry.is_file():
        raise BundleError(f"{entry} is missing; {root} does not look like the viewer root")

    order = module_order(root)
    keys = [_key(path) for path in order]
    if len(set(keys)) != len(keys):
        raise BundleError(
            "two modules share a base name, which the registry cannot tell apart: "
            + ", ".join(sorted(keys))
        )

    # Each module keeps its own scope.  ES modules do not share a namespace, and the
    # first version of this bundler merely concatenated them, which made boot.js's
    # ``export function boot`` collide with the bundle's own entry variable
    # ("Identifier 'boot' has already been declared").  Wrapping every module in a
    # function is what makes the concatenation safe for *every* top-level name, not
    # just the ones that happened to clash.
    modules: list[str] = []
    for path in order:
        source = rewrite_module(_read(root / path), path, path)
        modules.append(f"__bi_define('{_key(path)}', function () {{\n{source}}});\n")

    data = collect_data(root)
    html = _render_html(
        title=title,
        css=_read(root / "app" / "styles.css"),
        modules="\n".join(modules),
        keys=keys,
        data=data,
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    target = Path(output) if output is not None else root / BUNDLE_NAME
    target.write_text(html, encoding="utf-8")
    _log.info("wrote %s (%d modules, %d embedded files)", target, len(modules), len(data))
    return target


def _render_html(
    *,
    title: str,
    css: str,
    modules: str,
    keys: Sequence[str],
    data: dict[str, Any],
    generated_utc: str,
) -> str:
    """Assemble the HTML document around the bundled modules."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    key_list = ", ".join(json.dumps(key) for key in keys)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant" data-theme="dark">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{title}</title>
    <meta name="generator" content="biointegrator.viz.bundle at {generated_utc}" />
    <meta
      name="description"
      content="Offline single-file viewer for BioIntegrator V2 networks; the sample models are embedded, nothing is fetched."
    />
    <style>
{css}
    </style>
  </head>
  <body>
    <div id="root">
      <noscript>This viewer needs JavaScript. It runs entirely in the browser.</noscript>
    </div>
    <div id="boot-error" hidden></div>
    <script>
/* ===========================================================================
 * BioIntegrator V2 viewer - offline bundle.
 *
 * GENERATED FILE - do not edit.  It is assembled from web/app/js/*.js by
 *       python -m biointegrator.viz.bundle
 * and web/tests/test_web_viewer.py fails if it is out of date.
 *
 * It differs from the served page in exactly two ways: the modules are defined
 * here as functions instead of being imported (browsers refuse ES module imports
 * over file://), and the model library is embedded instead of fetched.
 * ===========================================================================*/
(function () {{
  'use strict';

  /* --- module registry ------------------------------------------------- */
  var __bi_modules = {{}};
  var __bi_defined = {{}};
  function __bi_define(key, factory) {{
    __bi_defined[key] = factory;
  }}
  function __bi_module(key) {{
    if (Object.prototype.hasOwnProperty.call(__bi_modules, key)) {{
      return __bi_modules[key];
    }}
    var factory = __bi_defined[key];
    if (!factory) {{
      var available = Object.keys(__bi_defined).join(', ');
      throw new Error('offline bundle has no module ' + key + ' (available: ' + available + ')');
    }}
    var exports = factory();
    __bi_modules[key] = exports;
    return exports;
  }}

  /* --- embedded data ---------------------------------------------------- */
  var __bi_data = {payload};
  var __bi_keys = [{key_list}];

  /* The application asks for root-relative URLs; on file:// there is no server to
   * answer them, and a real fetch would be blocked by CORS ("origin 'null'").  The
   * embedded copies are therefore served from memory instead - which means
   * *replacing* the global fetch, not merely defining a helper next to it (an
   * earlier version defined this function and never installed it, so the page
   * rendered but the model library stayed empty while the console filled with CORS
   * errors).  A path that is not embedded still 404s, which is what the library
   * panel already handles. */
  var __bi_real_fetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = function (url, options) {{
    var key = String(url).split('?')[0];
    if (Object.prototype.hasOwnProperty.call(__bi_data, key)) {{
      var body = JSON.stringify(__bi_data[key]);
      return Promise.resolve({{
        ok: true,
        status: 200,
        headers: {{ get: function () {{ return 'application/json'; }} }},
        text: function () {{ return Promise.resolve(body); }},
        json: function () {{ return Promise.resolve(__bi_data[key]); }}
      }});
    }}
    if (__bi_real_fetch && /^https?:/i.test(key)) {{
      return __bi_real_fetch(url, options);
    }}
    return Promise.resolve({{
      ok: false,
      status: 404,
      headers: {{ get: function () {{ return null; }} }},
      text: function () {{ return Promise.resolve(''); }},
      json: function () {{ return Promise.resolve({{}}); }}
    }});
  }};

  /* --- modules, in dependency order ------------------------------------- */
{modules}

  /* --- start ------------------------------------------------------------ */
  {BUNDLE_ENTRY_CALL};
}})();
    </script>
  </body>
</html>
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m biointegrator.viz.bundle``."""
    parser = argparse.ArgumentParser(
        prog="python -m biointegrator.viz.bundle",
        description=(
            "Assemble web/biointegrator-viewer.html: the whole viewer plus the sample "
            "models in one file that opens from disk with no server."
        ),
    )
    parser.add_argument(
        "--web-root",
        default=str(Path(__file__).resolve().parents[2] / "web"),
        help="Directory holding app/, models/ and runs/.",
    )
    parser.add_argument("-o", "--output", default=None, help="Output file.")
    parser.add_argument("--quiet", action="store_true", help="Only log warnings.")
    args = parser.parse_args(argv)
    configure_logging(level="WARNING" if args.quiet else "INFO")
    try:
        target = build_bundle(args.web_root, output=args.output)
    except BundleError as exc:
        _log.error("%s", exc)
        return 1
    sys.stdout.write(f"wrote {target}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
