"""Render a ComparisonResult to a self-contained HTML report, and optionally PDF.

HTML is built with pandas + stdlib only (no extra dependencies), so it always
works. PDF conversion uses `pdfkit` (a core dependency) and needs the
`wkhtmltopdf` system binary; it converts the same HTML document.
"""

from __future__ import annotations

import base64
from datetime import date
from html import escape
from importlib import metadata, resources
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import pandas as pd
import pdfkit

if TYPE_CHECKING:
    from theiavalidate.results import ComparisonResult

# Theiagen brand palette, matching the docs "light" color scheme (extra.css):
#   blue  #116eb7  primary
#   green #1da74a  accent
#   ink   #262626  body text
# Colors are hardcoded (no CSS variables) so wkhtmltopdf's old WebKit renders
# the PDF identically to the HTML.
_CSS = """
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: #262626; margin: 0; line-height: 1.5; font-size: 14px; }
.header { background: #116eb7; padding: 16px 32px;
          border-bottom: 2px solid #1da74a; }
.header img.logo { height: 38px; display: block; }
main { padding: 24px 32px 32px; }
h1 { font-size: 22px; line-height: 1.25; margin: 0 0 2px; color: #116eb7; }
.tables { font-size: 16px; font-weight: 600; color: #0d5a97; margin: 0 0 2px; }
.subtitle { color: #595959; margin: 0 0 18px; font-size: 13px; }
.labels { color: #595959; margin: 0 0 2px; font-size: 13px; }
.labels code { background: #eaf2f9; color: #0d5a97; padding: 0 4px; border-radius: 3px; }
.banner { display: inline-block; padding: 7px 16px; border-radius: 4px;
          font-weight: 700; font-size: 12px; letter-spacing: 0.05em;
          text-transform: uppercase; margin-bottom: 24px; }
.banner.pass { background: #d2f0dc; color: #14713a; border: 1px solid #1da74a; }
.banner.fail { background: #f8d7da; color: #721c24; border: 1px solid #dda2a8; }
h2 { font-size: 16px; color: #116eb7; border-bottom: 1px solid #1da74a;
     padding-bottom: 5px; margin: 30px 0 12px; }
.scroll { overflow-x: auto; margin-bottom: 10px; position: relative; }
table.tv-table { border-collapse: collapse; font-size: 12px; width: 100%; }
table.tv-table th, table.tv-table td { border: 1px solid #ececec; padding: 5px 10px;
                                       text-align: left; }
table.tv-table th { background: #eaf2f9; color: #0d5a97; font-weight: 600;
                    border-bottom: 1px solid #116eb7;
                    position: sticky; top: 0; z-index: 2; }
table.tv-table tr:nth-child(even) td { background: #f4f8fb; }

/* Summary: every column but the last shrinks to its content (width: 1% +
   nowrap is the standard "shrink-to-fit" trick for auto table layout) and the
   last column, notes, takes all remaining width. Columns resize by dragging the
   divider between them (see the injected resizer script) — a full-height grab
   strip, not the browser's per-cell corner grip, so no resize glyph appears in
   any row. Once dragged (tv-resized), cells wrap instead of overflowing. Resize
   is an interactive-only affordance; the PDF renders the columns as laid out. */
table.tv-summary th, table.tv-summary td { white-space: nowrap; width: 1%; }
/* Notes wrap within the window: a small min-width (a large one pushes the table
   past the viewport on narrow windows) and break-anywhere so an unbroken string
   such as a gs:// path wraps too. */
table.tv-summary tr > td:last-child, table.tv-summary th.tv-notes-h { width: auto; min-width: 150px;
                                     white-space: pre-wrap; overflow-wrap: anywhere;
                                     word-break: break-word; }
table.tv-summary.tv-resized th, table.tv-summary.tv-resized td {
    white-space: normal; overflow-wrap: anywhere; }
/* The first column holds the compared column name — bold it. */
table.tv-summary td:first-child { font-weight: 700; }
/* Two-row header: "populated in" spans the two per-table count columns. */
table.tv-summary th.tv-span { text-align: center; border-bottom: 1px solid #c9d9e8; }
table.tv-summary th { vertical-align: middle; }
table.tv-table td.num { text-align: right; }
/* Columns empty in both tables: nothing was compared, so greyed out, not green. */
table.tv-summary tr.tv-dim td, table.tv-summary tr.tv-dim:nth-child(even) td {
    color: #9a9a9a; background: #fafafa; }

/* Differences: a tidy 'one differing cell per row' table. Fixed layout keeps it
   to the page width — long values wrap in the two value columns rather than
   scrolling sideways — and the sample column is frozen so it stays visible if a
   row is wide enough to scroll. (Sticky is ignored by the PDF renderer, which is
   fine: the PDF just lays the table out statically.) */
table.tv-diff { table-layout: fixed; width: 100%; }
table.tv-diff th, table.tv-diff td { white-space: normal; word-break: break-word;
                                     vertical-align: top; }
table.tv-diff th { vertical-align: middle; }
table.tv-diff tr > *:nth-child(1) { width: 150px; }
table.tv-diff tr > *:nth-child(2) { width: 170px; color: #0d5a97; }
table.tv-diff tr > *:nth-child(3) { width: 90px; }
/* percent_diff: the last column has no resize handle, so it is sized to fit
   its header and sort arrow on one line. */
table.tv-diff tr > *:nth-child(6) { width: 110px; text-align: right; }
table.tv-diff th:nth-child(6) { white-space: nowrap; }
table.tv-diff tr > td:nth-child(1), table.tv-diff tr > th:nth-child(1) {
    position: sticky; left: 0; background: #eaf2f9; font-weight: 600; z-index: 1; }
table.tv-diff th:nth-child(1) { z-index: 3; }
/* One header row per differing column, repeating its summary count. */
table.tv-diff tr.tv-group td, table.tv-diff tr.tv-group:nth-child(even) td {
    position: static; background: #eaf2f9; color: #0d5a97; font-weight: 600;
    border-top: 2px solid #116eb7; }
table.tv-diff tr.tv-group td span { font-weight: 400; color: #595959; }
.tv-empty { color: #9a9a9a; font-style: italic; }
.tv-diff-note { margin: 0 0 8px; font-size: 12px; max-width: 900px; }
/* Striping restarts under each group row, white first, so the first row reads
   clearly against the blue group row. tv-alt is set server-side and re-set by
   the differences script after search/sort; the sticky first cell keeps its
   own color. */
table.tv-diff tr.tv-row > td:not(:first-child) { background: #ffffff; }
table.tv-diff tr.tv-row.tv-alt > td:not(:first-child) { background: #f4f8fb; }
/* Sort buttons fill the header cell; the arrow shows the current sort. */
table.tv-diff th button.tv-sort { all: unset; cursor: pointer; display: block; width: 100%; }
table.tv-diff th button.tv-sort:focus-visible { outline: 2px solid #116eb7; outline-offset: 2px; }
table.tv-diff th button.tv-sort::after { content: '\\2195'; color: #9fb7cc; margin-left: 6px; font-size: 11px; }
table.tv-diff th[aria-sort='ascending'] button.tv-sort::after { content: '\\25B2'; color: #116eb7; }
table.tv-diff th[aria-sort='descending'] button.tv-sort::after { content: '\\25BC'; color: #116eb7; }
.tv-tools { margin: 0 0 8px; font-size: 13px; }
.tv-tools input { font: inherit; font-size: 13px; padding: 3px 8px; width: 300px; max-width: 100%;
                  border: 1px solid #c9d4de; border-radius: 4px; }
.tv-tools input:focus { outline: 2px solid #116eb7; outline-offset: -1px; }
.tv-tools button { font: inherit; font-size: 13px; font-weight: 600; color: #ffffff;
                   background: #116eb7; border: 0; border-radius: 4px; padding: 4px 12px;
                   margin: 0 8px; cursor: pointer; }
.tv-tools button:hover { background: #0d5a97; }
.tv-tools .hint { color: #595959; font-size: 12px; }
/* Warnings: samples empty in every compared column. */
.warn { max-width: 900px; border: 1px solid #e9c46a; border-left: 4px solid #d39e00;
        background: #fff8e1; border-radius: 4px; padding: 10px 14px; }
.warn p { margin: 0 0 6px; }
.warn ul { margin: 0; padding-left: 20px; }
/* Prose is capped for readability; wide tables above are not. */
.exclusives { max-width: 900px; }
.exclusives p { margin: 6px 0; }
.exclusives .label { color: #0d5a97; font-weight: 600; }
ul.legend { font-size: 13px; color: #333; padding-left: 20px; max-width: 900px;
            line-height: 1.7; }
.muted { color: #6b6b6b; }
.footer { margin-top: 32px; padding-top: 14px; border-top: 1px solid #e0e1e1;
          color: #6b6b6b; font-size: 11px; }
.footer img.symbol { height: 22px; vertical-align: middle; margin-right: 8px; }

/* Column resizer: a thin full-height strip sitting on each column boundary,
   added by the injected script. Drag from anywhere down the column, not just
   the header — and no per-cell resize grip is shown. */
.col-resizer { position: absolute; top: 0; width: 9px; margin-left: -5px;
               cursor: col-resize; z-index: 5; user-select: none; }
.col-resizer::before { content: ''; position: absolute; left: 4px; top: 0;
                       bottom: 0; width: 1px; background: transparent; }
.col-resizer:hover::before, .col-resizer.dragging::before { background: #116eb7; }
body.col-resizing { cursor: col-resize; user-select: none; }

/* Reviewer notes: editable in the browser; "Save reviewed copy" downloads the
   report with the typed notes baked in. The PDF gets a static blank column. */
table.tv-summary td.tv-notes:focus { outline: 2px solid #116eb7; outline-offset: -2px;
                                     background: #ffffff; }
.notes-bar { margin: 0 0 8px; font-size: 12px; color: #595959; }

/* Human review panels under the PASSED / DIFFERENCES FOUND banner. The tool's
   banner says whether the tables matched; these record whether a reviewer and
   then a supervisor accept the result. data-status (set by the notes script)
   tints each block. inline-block rather than flex/grid so wkhtmltopdf's old
   WebKit lays the PDF out the same way. */
.review { max-width: 1100px; margin: -12px 0 8px; font-size: 13px; }
.review-block { display: inline-block; vertical-align: top; width: 49%;
                box-sizing: border-box; margin: 0 2% 0 0; padding: 10px 14px;
                border: 1px solid #c9d9e8; border-left: 4px solid #8a8a8a;
                border-radius: 4px; background: #f7f9fb; }
.review-block:last-child { margin-right: 0; }
@media (max-width: 760px) { .review-block { width: 100%; margin: 0 0 8px; } }
.review-block[data-status='accepted'] { border-left-color: #1da74a; background: #eef8f1; }
.review-block[data-status='rejected'] { border-left-color: #c0392b; background: #fbeeee; }
.review .block-title { margin: 0 0 8px; font-weight: 700; color: #116eb7; }
.review .row { margin: 0 0 6px; }
/* "Reviewed by" holds one or several names: a textarea that fills the rest of
   the row and grows with its content (sized by the notes script), and, once
   locked, text that wraps. flex is fine here: the PDF only shows blank lines. */
.review .row.grow { display: flex; align-items: flex-start; }
.review .row.grow .label { flex: none; padding-top: 3px; }
.review textarea.tv-grow { flex: 1; min-width: 0; resize: none; overflow: hidden;
                           font: inherit; padding: 2px 4px; border: 1px solid #c9d4de;
                           border-radius: 3px; background: #ffffff; }
.review .row.grow .value { flex: 1; min-width: 0; white-space: pre-wrap;
                           overflow-wrap: anywhere; padding-top: 3px; }
.review .label { display: inline-block; width: 105px; color: #0d5a97; font-weight: 600; }
.review select, .review input { font: inherit; padding: 2px 4px;
                                border: 1px solid #c9d4de; border-radius: 3px;
                                background: #ffffff; }
.review .comments { min-height: 3em; padding: 4px 6px; background: #ffffff;
                    border: 1px solid #d5dde5; border-radius: 3px;
                    white-space: pre-wrap; }
.review .comments:empty::before { content: attr(data-placeholder); color: #9a9a9a; }
.review .comments:focus, .review input:focus, .review select:focus,
.review textarea:focus {
    outline: 2px solid #116eb7; outline-offset: -1px; }
.review .value { display: inline-block; min-width: 220px; }
.review-block.waiting { opacity: 0.55; }
.review-block.waiting .comments:empty::before { content: ''; }
.review .waiting-note { margin: -4px 0 8px; font-size: 12px; font-style: italic;
                        color: #595959; }
.review .blank { display: inline-block; width: 220px; border-bottom: 1px solid #262626; }
.review-actions { margin: 0 0 24px; }
.review-actions button { font: inherit; font-size: 13px; font-weight: 600;
                         color: #ffffff; background: #116eb7; border: 0;
                         border-radius: 4px; padding: 4px 12px; margin-right: 8px;
                         cursor: pointer; }
.review-actions button:hover { background: #0d5a97; }
.review-actions .hint { color: #595959; font-size: 12px; }
"""


# Dependency-free column resizer. CSS `resize` only grabs an element's
# bottom-right corner and paints a grip glyph on every element it's set on, so
# "drag from the middle of the column" would need the property on data cells too
# — a grip in every row. Instead we lay a full-height grab strip on each column
# boundary. Widths are locked (via a <colgroup>) lazily on the first drag, so the
# initial layout — and the PDF, whose renderer ignores this script — is untouched.
_RESIZE_JS = """
(function () {
  function setup(table) {
    var wrap = table.parentNode;
    if (!wrap || !table.tHead) return;
    // Handles sit on the edges of a row with one cell per column. The
    // summary's two-row header has no such row (its cells span rows and
    // columns), so fall back to the first body row.
    var ncols = 0, first = table.tHead.rows[0].cells;
    for (var i = 0; i < first.length; i++) ncols += first[i].colSpan;
    var head = null;
    var candidates = [].slice.call(table.tHead.rows)
      .concat(table.tBodies.length ? [].slice.call(table.tBodies[0].rows) : []);
    for (var i = 0; i < candidates.length && !head; i++) {
      if (candidates[i].cells.length === ncols) head = candidates[i];
    }
    if (!head) return;
    var cells = head.cells, handles = [], cols = null;

    function locked() { return cols !== null; }
    function lock() {
      if (locked()) return;
      var group = document.createElement('colgroup'), total = 0;
      for (var i = 0; i < cells.length; i++) {
        var w = cells[i].getBoundingClientRect().width;
        var col = document.createElement('col');
        col.style.width = w + 'px';
        group.appendChild(col);
        total += w;
      }
      table.insertBefore(group, table.firstChild);
      table.style.tableLayout = 'fixed';
      table.classList.add('tv-resized');
      table.style.width = total + 'px';
      cols = group.children;
    }
    function place() {
      var base = wrap.getBoundingClientRect().left - wrap.scrollLeft;
      for (var i = 0; i < handles.length; i++) {
        handles[i].style.left = (cells[i].getBoundingClientRect().right - base) + 'px';
        handles[i].style.height = table.offsetHeight + 'px';
      }
    }
    function start(idx, handle, downX) {
      lock();
      var startW = cols[idx].getBoundingClientRect().width;
      handle.classList.add('dragging');
      document.body.classList.add('col-resizing');
      function move(ev) {
        cols[idx].style.width = Math.max(40, startW + ev.clientX - downX) + 'px';
        var total = 0;
        for (var i = 0; i < cols.length; i++) total += parseFloat(cols[i].style.width);
        table.style.width = total + 'px';
        place();
      }
      function up() {
        handle.classList.remove('dragging');
        document.body.classList.remove('col-resizing');
        document.removeEventListener('mousemove', move);
        document.removeEventListener('mouseup', up);
      }
      document.addEventListener('mousemove', move);
      document.addEventListener('mouseup', up);
    }
    // One divider per internal boundary; none on the last column's right edge
    // (that's the table edge, not a boundary — and a handle there would poke a
    // few px past the content and add a stray horizontal scrollbar).
    for (var i = 0; i < cells.length - 1; i++) {
      (function (idx) {
        var handle = document.createElement('div');
        handle.className = 'col-resizer';
        handle.addEventListener('mousedown', function (e) {
          e.preventDefault();
          start(idx, handle, e.clientX);
        });
        wrap.appendChild(handle);
        handles.push(handle);
      })(i);
    }
    place();
    window.addEventListener('resize', place);
    wrap.addEventListener('scroll', place);
  }
  var tables = document.querySelectorAll('table.tv-table');
  for (var i = 0; i < tables.length; i++) setup(tables[i]);
})();
"""


# Save a copy of the page with the review panels and typed notes in it. A
# browser can't write back to the file it opened, so this downloads a new .html
# instead. Typed form values (<input>, <select>) live in the DOM, not in
# attributes, so outerHTML would drop them: they're copied onto the clone's
# attributes first. Resizer handles, locked column widths and the tv-resized
# class are runtime-only (the resizer script re-adds them on reopen), so the
# clone is reset.
_NOTES_JS = """
(function () {
  var dirty = false;
  function editable(el) {
    return el && el.closest && el.closest('.review, td.tv-notes');
  }
  document.addEventListener('input', function (e) { if (editable(e.target)) dirty = true; });
  document.addEventListener('change', function (e) { if (editable(e.target)) dirty = true; });
  window.addEventListener('beforeunload', function (e) {
    if (dirty) { e.preventDefault(); e.returnValue = ''; }
  });

  // Grow "Reviewed by" to fit its text, on typing and on opening a saved copy.
  function fit(t) { t.style.height = 'auto'; t.style.height = t.scrollHeight + 'px'; }
  var grows = document.querySelectorAll('textarea.tv-grow');
  for (var i = 0; i < grows.length; i++) {
    fit(grows[i]);
    grows[i].addEventListener('input', function () { fit(this); });
  }
  window.addEventListener('resize', function () {
    for (var i = 0; i < grows.length; i++) fit(grows[i]);
  });

  var statuses = document.querySelectorAll('.review select.tv-status');
  for (var i = 0; i < statuses.length; i++) {
    statuses[i].addEventListener('change', function () {
      this.closest('.review-block').setAttribute('data-status', this.value);
    });
  }

  // Swap a block's form controls (in the clone) for plain text.
  function lockBlock(block) {
    var fields = block.querySelectorAll('input, select, textarea');
    for (var i = 0; i < fields.length; i++) {
      var f = fields[i], text;
      if (f.tagName === 'SELECT') {
        var opt = f.querySelector('option[selected]') || f.options[0];
        text = opt.textContent;
      } else if (f.tagName === 'TEXTAREA') {
        text = f.textContent || '\u2014';
      } else {
        text = f.getAttribute('value') || '\u2014';
      }
      var span = document.createElement('span');
      span.className = 'value';
      span.textContent = text;
      f.parentNode.replaceChild(span, f);
    }
    var c = block.querySelector('.comments');
    if (c) { c.removeAttribute('contenteditable'); c.removeAttribute('data-placeholder'); }
  }

  var btn = document.getElementById('tv-save-notes');
  if (!btn) return;
  btn.addEventListener('click', function () {
    // the saved copy opens with every difference shown, in the default order
    if (window.tvDiffReset) window.tvDiffReset();
    var root = document.documentElement.cloneNode(true);

    var live = document.querySelectorAll('.review input, .review select, .review textarea');
    var copy = root.querySelectorAll('.review input, .review select, .review textarea');
    for (var i = 0; i < live.length; i++) {
      if (live[i].tagName === 'SELECT') {
        var opts = copy[i].options;
        for (var j = 0; j < opts.length; j++) {
          if (j === live[i].selectedIndex) opts[j].setAttribute('selected', '');
          else opts[j].removeAttribute('selected');
        }
      } else if (live[i].tagName === 'TEXTAREA') {
        copy[i].textContent = live[i].value;  // a textarea's value is its text
        copy[i].removeAttribute('style');     // fit() re-sizes it on open
      } else {
        copy[i].setAttribute('value', live[i].value);
      }
    }

    var junk = root.querySelectorAll('.col-resizer, table.tv-table > colgroup');
    for (var i = 0; i < junk.length; i++) junk[i].parentNode.removeChild(junk[i]);
    var tables = root.querySelectorAll('table.tv-table');
    for (var i = 0; i < tables.length; i++) {
      tables[i].removeAttribute('style');
      tables[i].classList.remove('tv-resized');
    }
    root.querySelector('body').classList.remove('col-resizing');

    // Lock what's been signed off. A block whose status is Accepted/Rejected
    // becomes read-only text; the notes lock with the reviewer's sign-off.
    // While either block is still pending the copy stays editable for the next
    // person (reviewer saves, supervisor opens that copy and signs). Once both
    // are signed, the save button and this script are dropped entirely.
    var blocks = root.querySelectorAll('.review-block');
    var liveBlocks = document.querySelectorAll('.review-block');
    var signed = 0, signedRoles = {};
    for (var b = 0; b < blocks.length; b++) {
      var sel = liveBlocks[b].querySelector('select.tv-status');
      if (sel && sel.value === 'pending') continue;
      signed++;
      signedRoles[blocks[b].getAttribute('data-role')] = true;
      if (!sel) continue;  // already locked in an earlier save
      lockBlock(blocks[b]);
      if (blocks[b].getAttribute('data-role') === 'reviewer') {
        // reviewer signed: the saved copy opens with the supervisor unlocked
        var wait = root.querySelectorAll('.review-block.waiting');
        for (var w = 0; w < wait.length; w++) {
          wait[w].classList.remove('waiting');
          var n = wait[w].querySelector('.waiting-note');
          if (n) n.parentNode.removeChild(n);
          var ctl = wait[w].querySelectorAll('[disabled]');
          for (var i = 0; i < ctl.length; i++) ctl[i].removeAttribute('disabled');
          var c = wait[w].querySelector('.comments');
          if (c) c.setAttribute('contenteditable', 'true');
        }
        var notes = root.querySelectorAll('td.tv-notes');
        for (var i = 0; i < notes.length; i++) notes[i].removeAttribute('contenteditable');
        var bar = root.querySelector('.notes-bar');
        if (bar) bar.parentNode.removeChild(bar);
      }
    }
    if (signed === blocks.length) {
      var gone = root.querySelectorAll('.review-actions, #tv-notes-js');
      for (var i = 0; i < gone.length; i++) gone[i].parentNode.removeChild(gone[i]);
    }

    var html = '<!DOCTYPE html>\\n' + root.outerHTML;
    var name = decodeURIComponent(location.pathname.split('/').pop() || 'report.html');
    var a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([html], {type: 'text/html'}));
    // Suffix names the review state; any earlier state suffix is replaced, so
    // names don't stack across saves.
    var suffix = signedRoles.reviewer && signedRoles.supervisor ? '_reviewed'
               : signedRoles.reviewer ? '_pending_supervisor'
               : '_pending';
    var stem = name.replace(/\\.html?$/i, '')
                   .replace(/_(reviewed|pending_supervisor|pending)$/i, '');
    a.download = stem + suffix + '.html';
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    dirty = false;
  });
})();
"""


# Search and sort for the differences table. Search hides rows whose sample,
# column or values don't contain the text; sort reorders rows by a column
# (ascending, descending, then back to the default grouped order). The column
# group rows only make sense in that grouped order, so they hide under any other
# sort. Rows are moved and hidden in place, never rebuilt, so the notes script
# can reset the view (window.tvDiffReset) before saving a copy.
_DIFF_JS = """
(function () {
  var table = document.querySelector('table.tv-diff');
  var q = document.getElementById('tv-diff-q');
  if (!table || !q || !table.tBodies.length) return;
  var tbody = table.tBodies[0];
  var count = document.getElementById('tv-diff-count');
  var ths = table.tHead.rows[0].cells;
  var rows = [], groups = {}, totals = {};
  for (var i = 0; i < tbody.rows.length; i++) {
    var tr = tbody.rows[i], col = tr.getAttribute('data-col');
    if (tr.classList.contains('tv-group')) { groups[col] = tr; continue; }
    var text = [];
    for (var j = 0; j < tr.cells.length; j++) {
      if (!tr.cells[j].hasAttribute('data-empty')) text.push(tr.cells[j].textContent);
    }
    rows.push({tr: tr, i: rows.length, col: col, text: text.join('\\n').toLowerCase()});
    totals[col] = (totals[col] || 0) + 1;
  }
  var sortK = null, sortD = 1;

  function val(r, k) {
    var c = r.tr.cells[k];
    if (c.hasAttribute('data-empty') || c.textContent === '') return null;
    var v = c.getAttribute('data-v');
    return v !== null ? parseFloat(v) : c.textContent;
  }
  // empty values sort last in either direction; ties keep the default order
  function cmp(a, b) {
    var x = val(a, sortK), y = val(b, sortK);
    if (x === null || y === null) {
      if (x === y) return a.i - b.i;
      return x === null ? 1 : -1;
    }
    var r = typeof x === 'number' ? x - y
          : String(x).localeCompare(String(y), undefined, {numeric: true});
    return r * sortD || a.i - b.i;
  }

  function draw() {
    var needle = q.value.trim().toLowerCase();
    var order = rows.slice();
    if (sortK !== null) order.sort(cmp);
    var grouped = sortK === null || sortK === 1;
    var shown = {}, n = 0, last = null, stripe = 0;
    for (var c in groups) groups[c].style.display = 'none';
    for (var i = 0; i < order.length; i++) {
      var r = order[i];
      var ok = !needle || r.text.indexOf(needle) !== -1;
      r.tr.style.display = ok ? '' : 'none';
      if (ok) { n++; shown[r.col] = (shown[r.col] || 0) + 1; }
    }
    for (var i = 0; i < order.length; i++) {
      var r = order[i];
      if (grouped && r.col !== last && groups[r.col]) {
        last = r.col;
        var g = groups[r.col];
        tbody.appendChild(g);
        if (shown[r.col]) g.style.display = '';
        stripe = 0;
        var s = g.querySelector('.tv-shown');
        if (s) s.textContent = shown[r.col] < totals[r.col]
          ? ' \u00b7 ' + shown[r.col] + ' shown' : '';
      }
      tbody.appendChild(r.tr);
      if (r.tr.style.display !== 'none') r.tr.classList.toggle('tv-alt', stripe++ % 2 === 1);
    }
    for (var k = 0; k < ths.length; k++) {
      if (k === sortK) ths[k].setAttribute('aria-sort', sortD > 0 ? 'ascending' : 'descending');
      else ths[k].removeAttribute('aria-sort');
    }
    if (count) count.textContent = n + ' of ' + rows.length + ' differences';
    // the table's height changed: re-fit the column resizer handles
    window.dispatchEvent(new Event('resize'));
  }

  table.tHead.addEventListener('click', function (e) {
    var b = e.target.closest('button.tv-sort');
    if (!b) return;
    var k = parseInt(b.parentNode.getAttribute('data-k'), 10);
    if (sortK !== k) { sortK = k; sortD = 1; }
    else if (sortD > 0) sortD = -1;
    else sortK = null;
    draw();
  });
  q.addEventListener('input', draw);
  window.tvDiffReset = function () { q.value = ''; sortK = null; draw(); };
  var reset = document.getElementById('tv-diff-reset');
  if (reset) reset.addEventListener('click', window.tvDiffReset);
  draw();
})();
"""


def _asset_data_uri(name: str) -> str:
    """Base64-embed a packaged image so the report stays self-contained."""
    data = (resources.files("theiavalidate") / "assets" / name).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def render(
    result: "ComparisonResult",
    outdir: str,
    *,
    prefix: str = "theiavalidate",
    html: bool = True,
    pdf: bool = False,
    title: Optional[str] = None,
) -> list[Path]:
    """Write the report. Returns the paths written (html and/or pdf)."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if html:
        path = out / f"{prefix}_report.html"
        path.write_text(_document(result, title=title), encoding="utf-8")
        written.append(path)
    if pdf:
        # no save bar or notes script in the PDF; the notes column stays blank
        # there for reviewers who annotate on paper
        written.append(
            _write_pdf(
                _document(result, interactive=False, title=title),
                out / f"{prefix}_report.pdf",
            )
        )
    return written


def _version() -> str:
    try:
        return metadata.version("theiavalidate")
    except metadata.PackageNotFoundError:  # running from a source tree, not installed
        return "unknown"


def _document(
    result: "ComparisonResult",
    *,
    interactive: bool = True,
    title: Optional[str] = None,
) -> str:
    tables = f"{result.left_name} vs {result.right_name}"
    # A user title (e.g. the workflow compared) leads; the table names sit
    # under it. Without one, the table names are the heading, as before.
    heading = (
        f"<h1>{_esc(title)}</h1><p class='tables'>{_esc(tables)}</p>"
        if title
        else f"<h1>{_esc(tables)}</h1>"
    )
    if (result.left_label, result.right_label) != (result.left_name, result.right_name):
        heading += (
            f"<p class='labels'>Shown below as <code>{_esc(result.left_label)}</code>"
            f" and <code>{_esc(result.right_label)}</code>.</p>"
        )
    today = date.today().isoformat()
    symbol = _asset_data_uri("theiagen-symbol.png")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{_esc(title or tables)}</title>"
        f"<link rel='icon' type='image/png' href='{symbol}'>"
        f"<style>{_CSS}</style></head><body>"
        "<div class='header'>"
        f"<img class='logo' src='{_asset_data_uri('theiagen-logo-white.png')}'"
        " alt='Theiagen Genomics'></div>"
        "<main>"
        f"{heading}"
        f"<p class='subtitle'>Validation report — {today}</p>"
        f"{_banner(result.passed)}"
        f"{_review_panel(interactive)}"
        f"{_summary_section(result, interactive=interactive)}"
        f"{_differences_section(result, interactive=interactive)}"
        f"{_exclusives_section(result)}"
        f"{_warnings_section(result)}"
        f"{_legend()}"
        "<p class='footer'>"
        f"<img class='symbol' src='{symbol}' alt=''>"
        f"Generated by TheiaValidate™ v{_esc(_version())} on {today}"
        " · Theiagen Genomics</p>"
        "</main>"
        f"<script>{_RESIZE_JS}</script>"
        f"{f'<script id=\'tv-diff-js\'>{_DIFF_JS}</script>' if interactive else ''}"
        f"{f'<script id=\'tv-notes-js\'>{_NOTES_JS}</script>' if interactive else ''}"
        "</body></html>"
    )


def _banner(passed: bool) -> str:
    cls, text = ("pass", "PASSED") if passed else ("fail", "DIFFERENCES FOUND")
    return f"<div class='banner {cls}'>{text}</div>"


_REVIEW_STATUSES = [
    ("pending", "Pending review"),
    ("accepted", "Accepted"),
    ("rejected", "Rejected"),
]


def _review_block(
    role: str, title: str, interactive: bool, *, waiting: bool = False
) -> str:
    """One sign-off block: status, reviewed by, review date, comments.
    Editable in the HTML; blank lines to fill in by hand in the PDF.
    `waiting` renders the block disabled until the notes script unlocks it in a
    saved copy (used for the supervisor, who signs after the reviewer)."""
    if not interactive:
        blank = "<span class='blank'>&nbsp;</span>"
        return (
            f"<div class='review-block'><p class='block-title'>{title}</p>"
            f"<p class='row'><span class='label'>Status:</span>{blank}</p>"
            f"<p class='row'><span class='label'>Reviewed by:</span>{blank}</p>"
            f"<p class='row'><span class='label'>Review date:</span>{blank}</p>"
            "<p class='row'><span class='label'>Comments:</span></p>"
            "<div class='comments'></div></div>"
        )
    options = "".join(f"<option value='{v}'>{t}</option>" for v, t in _REVIEW_STATUSES)
    off = " disabled" if waiting else ""
    cls = "review-block waiting" if waiting else "review-block"
    note = (
        "<p class='waiting-note'>Available once the reviewer(s) have signed and "
        "saved this report.</p>"
        if waiting
        else ""
    )
    return (
        f"<div class='{cls}' data-role='{role}' data-status='pending'>"
        f"<p class='block-title'>{title}</p>{note}"
        f"<p class='row'><label class='label' for='tv-{role}-status'>Status:</label>"
        f"<select id='tv-{role}-status' class='tv-status'{off}>{options}</select></p>"
        f"<p class='row grow'><label class='label' for='tv-{role}-by'>Reviewed by:</label>"
        f"<textarea id='tv-{role}-by' class='tv-grow' rows='1'{off}></textarea></p>"
        f"<p class='row'><label class='label' for='tv-{role}-date'>Review date:</label>"
        f"<input type='date' id='tv-{role}-date'{off}></p>"
        f"<div class='comments' contenteditable='{'false' if waiting else 'true'}'"
        f" data-placeholder='{title} comments'></div>"
        "</div>"
    )


def _review_panel(interactive: bool) -> str:
    """Reviewer and supervisor sign-off blocks, side by side, plus the save
    button (HTML only)."""
    blocks = (
        "<div class='review'>"
        f"{_review_block('reviewer', 'Reviewer(s)', interactive)}"
        f"{_review_block('supervisor', 'Supervisor review', interactive, waiting=True)}"
        "</div>"
    )
    if not interactive:
        return blocks + "<div class='review-actions'></div>"
    return (
        blocks + "<div class='review-actions'>"
        "<button type='button' id='tv-save-notes'>Save reviewed copy</button>"
        "<span class='hint'>Downloads a new copy with the reviews and notes "
        "filled in.</span></div>"
    )


# n_differences heat scale. Green is reserved strictly for zero, so *any* nonzero
# count is immediately distinguishable. Differences ramp yellow -> red by the
# share of populated rows that differ (2 of 37 is near yellow, 2 of 4 halfway),
# not by rank against other columns. Columns where every populated row
# differs get a distinct "critical" color, flagging them for priority review.
# Columns empty in both tables are greyed out instead (nothing to compare).
_HEAT_GREEN = (198, 239, 206)
_HEAT_YELLOW = (255, 235, 156)
_HEAT_RED = (255, 199, 206)
_HEAT_CRITICAL_BG = "#461274"
_HEAT_CRITICAL_FG = "#ffffff"
_DIM_BG = "#fafafa"


def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _diff_cell_style(n_diff: int, n_populated: int) -> str:
    """Inline style for an n_differences cell, per the heat scale above.
    `n_populated` is the rows populated in either table."""
    if n_populated > 0 and n_diff == n_populated:
        return (
            f"background-color: {_HEAT_CRITICAL_BG}; "
            f"color: {_HEAT_CRITICAL_FG}; font-weight: 700;"
        )
    if n_diff <= 0:
        rgb = _HEAT_GREEN
    else:
        rgb = _lerp(_HEAT_YELLOW, _HEAT_RED, n_diff / n_populated)
    return f"background-color: rgb{rgb}; color: #1a1a1a;"


def _summary_section(result: "ComparisonResult", *, interactive: bool = True) -> str:
    summary = result.summary_df()
    if summary.empty:
        return "<h2>Summary</h2><p class='muted'>No columns compared.</p>"

    # Built by hand rather than with to_html: the two-row header ("populated
    # in" over the two table labels) and per-cell heat styles are simpler here.
    head = (
        "<thead><tr><th rowspan='2'>column</th><th rowspan='2'>method</th>"
        "<th class='tv-span' colspan='2'>populated in</th>"
        "<th rowspan='2'>n_differences</th>"
        "<th rowspan='2' class='tv-notes-h'>notes</th></tr>"
        f"<tr><th>{_esc(result.left_label)}</th><th>{_esc(result.right_label)}</th>"
        "</tr></thead>"
    )
    editable = " contenteditable='true'" if interactive else ""
    notes = f"<td class='tv-notes'{editable}></td>"
    rows = []
    for name, row in summary.iterrows():
        n_diff, n_either = int(row["n_differences"]), int(row["n_populated_either"])
        if n_either == 0:
            rows.append(
                f"<tr class='tv-dim'><td>{_esc(name)}</td><td>{_esc(row['method'])}</td>"
                "<td class='num'>0</td><td class='num'>0</td>"
                f"<td>empty in both</td>{notes}</tr>"
            )
            continue
        style = _diff_cell_style(n_diff, n_either)
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{_esc(row['method'])}</td>"
            f"<td class='num'>{int(row['n_populated_left'])}</td>"
            f"<td class='num'>{int(row['n_populated_right'])}</td>"
            f"<td class='num' style=\"{style}\">{n_diff}</td>"
            f"{notes}</tr>"
        )
    html = (
        "<table class='tv-table tv-summary'>"
        f"{head}<tbody>{''.join(rows)}</tbody></table>"
    )
    context = (
        f"<p class='muted'><b>{result.n_rows} samples</b> in both tables. "
        "Populated counts are cells with a value; cells empty in both tables "
        "pass and are not counted.</p>"
    )
    bar = (
        "<p class='notes-bar'>Click a <b>notes</b> cell to type; save with "
        "<b>Save reviewed copy</b> at the top of the report.</p>"
        if interactive
        else ""
    )
    return f"<h2>Summary</h2>{context}{bar}{_table(html)}{_heat_legend()}"


def _heat_legend() -> str:
    swatch = (
        "<span style='display:inline-block;width:11px;height:11px;"
        "vertical-align:middle;border:1px solid #ccc;margin:0 3px 0 8px;"
        "background:{bg}'></span>"
    )
    return (
        "<p class='muted' style='margin-top:2px'>"
        "<b>n_differences</b> shading:"
        f"{swatch.format(bg='rgb%s' % (_HEAT_GREEN,))}none"
        f"{swatch.format(bg='rgb%s' % (_HEAT_YELLOW,))}some"
        f"{swatch.format(bg='rgb%s' % (_HEAT_RED,))}most"
        f"{swatch.format(bg=_HEAT_CRITICAL_BG)}every populated row differs"
        f"{swatch.format(bg=_DIM_BG)}empty in both"
        "</p>"
    )


def _is_null(value) -> bool:
    return pd.api.types.is_scalar(value) and pd.isna(value)


def _differences_section(
    result: "ComparisonResult", *, interactive: bool = True
) -> str:
    diffs = result.differences_long_df()
    if diffs.empty:
        return "<h2>Differences</h2><p class='muted'>No differences found.</p>"

    has_pct = "percent_diff" in diffs.columns
    # "samplename" rather than the key column's own name, which for Terra
    # exports is a long, table-specific entity id
    heads = ["samplename", "column", "method", result.left_label, result.right_label]
    if has_pct:
        heads.append("percent_diff")
    if interactive:
        head = "".join(
            f"<th data-k='{k}'><button type='button' class='tv-sort'>{_esc(h)}"
            "</button></th>"
            for k, h in enumerate(heads)
        )
    else:
        head = "".join(f"<th>{_esc(h)}</th>" for h in heads)

    def value_cell(value) -> str:
        if _is_null(value):
            return "<td data-empty='1'><span class='tv-empty'>empty</span></td>"
        return f"<td>{_esc(value)}</td>"

    rows, last, stripe = [], None, 0
    for values in diffs.itertuples(index=False, name=None):
        key, name, method, left, right = values[:5]
        col = _esc(name)
        if name != last:
            # group row: the column's summary count, repeated where its rows start
            last, stripe = name, 0
            c = result.columns[name]
            rows.append(
                f"<tr class='tv-group' data-col='{col}'><td colspan='{len(heads)}'>"
                f"{col} <span>\u00b7 {c.n_differences} of "
                f"{c.n_populated_either} populated rows differ "
                f"({_esc(result.left_label)}: {c.n_populated_left}, "
                f"{_esc(result.right_label)}: {c.n_populated_right})"
                "<span class='tv-shown'></span></span></td></tr>"
            )
        cells = (
            f"<td>{_esc(key)}</td><td>{col}</td><td>{_esc(method)}</td>"
            f"{value_cell(left)}{value_cell(right)}"
        )
        if has_pct:
            pct = values[5]
            cells += (
                "<td class='num'></td>"
                if _is_null(pct)
                else f"<td class='num' data-v='{float(pct)!r}'>{float(pct):g}</td>"
            )
        alt = " tv-alt" if stripe % 2 else ""
        stripe += 1
        rows.append(f"<tr class='tv-row{alt}' data-col='{col}'>{cells}</tr>")

    table = (
        "<table class='tv-table tv-diff'>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    tools = (
        "<div class='tv-tools'>"
        "<input type='search' id='tv-diff-q' placeholder='Search sample, column or value'"
        " aria-label='Search differences'>"
        "<button type='button' id='tv-diff-reset'>Reset</button>"
        "<span class='hint' id='tv-diff-count'></span>"
        "<span class='hint'> \u00b7 click a header to sort</span></div>"
        if interactive
        else ""
    )
    note = (
        "<p class='muted tv-diff-note'><span class='tv-empty'>empty</span> means "
        "the table has no value. Set columns (such as gene lists) show only the "
        "items one table has that the other lacks.<br>Full values are in the "
        "<code>_differences_raw.tsv</code> output.</p>"
    )
    return f"<h2>Differences</h2>{note}{tools}{_table(table)}"


def _warnings_section(result: "ComparisonResult") -> str:
    empty = result.all_empty_rows
    if not empty:
        return "<h2>Warnings</h2><p class='muted'>No warnings.</p>"
    left, right = _esc(result.left_label), _esc(result.right_label)
    reasons = {
        "left": f"empty in {left}; its {right} values are listed as differences",
        "right": f"empty in {right}; its {left} values are listed as differences",
        "both": "empty in both tables; every comparison for this sample passes "
        "because both sides are empty",
    }
    items = "".join(
        f"<li><b>{_esc(key)}</b>: {reasons[where]}</li>" for key, where in empty.items()
    )
    n = len(empty)
    lead = f"{n} sample is" if n == 1 else f"{n} samples are"
    return (
        "<h2>Warnings</h2><div class='warn'>"
        f"<p><b>{lead} empty in every compared column</b> in at least one table. "
        "This usually means the sample failed in that run.</p>"
        f"<ul>{items}</ul></div>"
    )


def _exclusives_section(result: "ComparisonResult") -> str:
    left, right = result.left_name, result.right_name
    missing = (
        ", ".join(
            f"{_esc(col)} ({_esc(where)})"
            for col, where in result.missing_columns.items()
        )
        or "<span class='muted'>none</span>"
    )
    return (
        "<h2>Excluded from comparison</h2><div class='exclusives'>"
        f"<p><span class='label'>Configured columns missing:</span> {missing}</p>"
        f"<p><span class='label'>Rows only in {_esc(left)}:</span> "
        f"{_items(result.rows_only_left)}</p>"
        f"<p><span class='label'>Rows only in {_esc(right)}:</span> "
        f"{_items(result.rows_only_right)}</p>"
        f"<p><span class='label'>Columns only in {_esc(left)} "
        f"(not compared):</span> {_items(result.columns_only_left)}</p>"
        f"<p><span class='label'>Columns only in {_esc(right)} "
        f"(not compared):</span> {_items(result.columns_only_right)}</p>"
        "</div>"
    )


def _legend() -> str:
    return (
        "<h2>Methods</h2><ul class='legend'>"
        "<li><b>exact</b> — values (or sets/lists) must be equal</li>"
        "<li><b>ignore</b> — column skipped (always passes)</li>"
        "<li><b>percent_diff</b> — within a fractional tolerance of each other</li>"
        "<li><b>range</b> — within an absolute tolerance (days, for dates)</li>"
        "<li><b>file_exact</b> — referenced files are byte-identical (md5)</li>"
        "<li><b>any_of(...)</b> — passes if <i>any</i> listed method passes (OR)</li>"
        "<li><b>all_of(...)</b> — passes only if <i>every</i> listed method passes (AND)</li>"
        "</ul>"
    )


def _table(inner: str) -> str:
    return f"<div class='scroll'>{inner}</div>"


def _items(values) -> str:
    if not len(values):
        return "<span class='muted'>none</span>"
    return ", ".join(_esc(str(v)) for v in values)


def _esc(text: str) -> str:
    return escape(str(text))


def _write_pdf(document: str, path: Path) -> Path:

    options = {
        "page-size": "Letter",
        "orientation": "Landscape",
        "encoding": "UTF-8",
        "margin-top": "0.25in",
        "margin-right": "0.25in",
        "margin-bottom": "0.25in",
        "margin-left": "0.25in",
    }
    pdfkit.from_string(document, str(path), options=options)
    return path
