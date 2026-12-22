// Clause web client. Talks to the API on the same origin; no build step.
// Everything that comes from the API is inserted as text or escaped first.

const API = "/api";
const HISTORY_TURNS = 12;
const LIBRARY_PAGE = 20;
const SOURCES_SHOWN = 8;
const NEW_TYPES = [
  "act", "regulation", "directive", "framework", "guideline", "guidance", "policy",
  "code", "circular", "exposure_draft", "press_release",
];

const TYPE_LABELS = {
  act: "Act", regulation: "Regulation", directive: "Directive", framework: "Framework",
  guideline: "Guideline", guidance: "Guidance", policy: "Policy", code: "Code",
  circular: "Circular", exposure_draft: "Exposure draft", press_release: "Press release",
  news: "News", report: "Report", list: "List", faq: "FAQ", web_page: "Web page",
};
const STATUS_LABELS = {
  superseded: "Superseded",
  exposure_draft: "Exposure draft",
  delisted: "No longer listed",
};

const $ = (selector, root = document) => root.querySelector(selector);

// ------------------------------------------------------------------ helpers
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function parseDate(iso) {
  if (!iso) return null;
  const date = new Date(iso.length === 10 ? `${iso}T00:00:00Z` : iso);
  return Number.isNaN(date.getTime()) ? null : date;
}
const shortDate = new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric", timeZone: "UTC" });
const longDate = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const fmtShort = (iso) => { const d = parseDate(iso); return d ? shortDate.format(d).toUpperCase() : "UNDATED"; };
const fmtLong = (iso) => { const d = parseDate(iso); return d ? longDate.format(d) : "Undated"; };
const typeLabel = (type) => TYPE_LABELS[type] || (type ? type.replace(/_/g, " ") : "Document");
const fmtCount = (n) => new Intl.NumberFormat("en-GB").format(n);

function relativeTime(iso) {
  const date = parseDate(iso);
  if (!date) return "";
  const minutes = Math.round((Date.now() - date.getTime()) / 60000);
  if (minutes < 2) return "just now";
  if (minutes < 60) return `${minutes} minutes ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 48) return `${hours} hour${hours === 1 ? "" : "s"} ago`;
  return `on ${fmtLong(iso)}`;
}

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    ...options,
    headers: { Accept: "application/json", ...(options.body ? { "Content-Type": "application/json" } : {}), ...options.headers },
  });
  if (!response.ok) throw new ApiError(response.status, await errorMessage(response));
  return response.json();
}

async function errorMessage(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch { /* not JSON */ }
  if (response.status === 429) return "Too many questions in a short time. Please wait a moment.";
  if (response.status === 503) return "The service is starting up. Try again in a minute.";
  return "Something went wrong. Please try again.";
}

function statusBadge(status) {
  return STATUS_LABELS[status] ? h("span", { class: `badge badge-${status}`, text: STATUS_LABELS[status] }) : null;
}

// --------------------------------------------------------- answer rendering
function inline(text, known) {
  return escapeHtml(text)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(S\d+)\]/g, (match, marker) => known.has(marker)
      ? `<button type="button" class="cite" data-marker="${marker}" aria-label="Source ${marker.slice(1)}">${marker.slice(1)}</button>`
      : "");
}

/** A small, safe subset of Markdown: paragraphs, lists, quotes, headings, bold, citations. */
function renderAnswer(source, known) {
  const out = [];
  let para = [];
  let list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${i}</li>`).join("")}</${list.tag}>`); list = null; };

  for (const raw of source.replace(/\r/g, "").split("\n")) {
    const line = raw.trim();
    let m;
    if (!line) { flushPara(); flushList(); continue; }
    if ((m = line.match(/^[-*•]\s+(.*)$/)) || (m = line.match(/^\d+[.)]\s+(.*)$/))) {
      const tag = /^\d/.test(line) ? "ol" : "ul";
      flushPara();
      if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push(inline(m[1], known));
      continue;
    }
    flushList();
    if ((m = line.match(/^#{1,6}\s+(.*)$/))) { flushPara(); out.push(`<h4>${inline(m[1], known)}</h4>`); continue; }
    if ((m = line.match(/^>\s?(.*)$/))) { flushPara(); out.push(`<blockquote>${inline(m[1], known)}</blockquote>`); continue; }
    para.push(inline(line, known));
  }
  flushPara();
  flushList();
  return out.join("");
}

// -------------------------------------------------------------- conversation
const state = { history: [], scope: null, controller: null, turnCount: 0 };

function searchEverything() {
  const both = document.querySelector('input[name="issuer"][value=""]');
  if (both) both.checked = true;
  clearScope();
}

function currentFilters() {
  const filters = {};
  const issuer = document.querySelector('input[name="issuer"]:checked')?.value;
  if (issuer) filters.issuers = [issuer];
  if (state.scope) filters.document_ids = [state.scope.id];
  return Object.keys(filters).length ? filters : null;
}

function setBusy(busy) {
  for (const button of document.querySelectorAll(".ask-btn")) button.disabled = busy;
}

function sourceMeta(source) {
  const doc = source.document;
  const parts = [doc.issuer, typeLabel(doc.doc_type), fmtLong(doc.published_date)];
  if (doc.reference) parts.push(`Ref ${doc.reference}`);
  if (source.pages) parts.push(source.pages);
  return parts.join(" · ");
}

function renderSources(turn, sources) {
  const list = $(".sources-list", turn.node);
  list.replaceChildren();
  turn.known = new Set(sources.map((s) => s.marker));
  if (!sources.length) {
    list.append(h("p", { class: "source-meta", text: "No matching passages were found." }));
    return;
  }
  for (const source of sources) {
    const doc = source.document;
    const item = h("details", { class: "source", id: `t${turn.id}-${source.marker}`, dataset: { marker: source.marker } },
      h("summary", {},
        h("span", { class: "source-n", text: source.marker.slice(1) }),
        h("span", { class: "source-head" },
          h("span", { class: "source-title" }, doc.title, statusBadge(doc.status)),
          h("span", { class: "source-meta", text: sourceMeta(source) }),
          source.section ? h("span", { class: "source-meta", text: source.section }) : null,
          doc.status_note ? h("span", { class: "source-meta", text: doc.status_note }) : null,
        ),
      ),
      h("div", { class: "source-text", text: source.text }),
      h("div", { class: "source-actions" },
        doc.url ? h("a", { href: doc.url, target: "_blank", rel: "noopener noreferrer", text: "Official publication ↗" }) : null,
        h("button", { type: "button", text: "Document details", onclick: () => openDocument(doc.id) }),
        h("button", { type: "button", text: "Ask within this document", onclick: () => setScope(doc) }),
      ),
    );
    list.append(item);
  }
  arrangeSources(turn, new Set());
}

/** Show the cited passages, or the best matches while there are none, and fold the rest away. */
function arrangeSources(turn, cited) {
  const list = $(".sources-list", turn.node);
  const items = [...list.querySelectorAll(".source")];
  const shown = cited.size ? items.filter((i) => cited.has(i.dataset.marker)) : items.slice(0, SOURCES_SHOWN);
  const rest = items.filter((i) => !shown.includes(i));
  list.replaceChildren(...shown);
  if (rest.length) {
    list.append(h("details", { class: "sources-more" },
      h("summary", { text: `${rest.length} more ${rest.length === 1 ? "passage" : "passages"} read for this question` }), rest));
  }
}

function showSource(turn, marker) {
  const item = document.getElementById(`t${turn.id}-${marker}`);
  if (!item) return;
  item.closest(".sources-more")?.setAttribute("open", "");
  item.open = true;
  item.scrollIntoView({ behavior: "smooth", block: "center" });
  item.classList.remove("flash");
  void item.offsetWidth; // restart the highlight
  item.classList.add("flash");
}

function createTurn(question) {
  const id = ++state.turnCount;
  const node = h("article", { class: "turn", "aria-labelledby": `q${id}` },
    h("h2", { class: "turn-question", id: `q${id}`, text: question }),
    h("div", { class: "turn-body" },
      h("div", { class: "answer card card-shadow-stone" },
        h("p", { class: "answer-status working", text: "Searching the CBN and NDPC publications" }),
        h("div", { class: "answer-text", "aria-live": "polite" }),
      ),
      h("section", { class: "sources", "aria-label": "Sources" },
        h("h3", { class: "sources-title", text: "Sources" }),
        h("div", { class: "sources-list" }, h("p", { class: "source-meta", text: "Searching…" })),
      ),
    ),
  );
  const turn = { id, node, question, known: new Set(), raw: "" };
  node.addEventListener("click", (event) => {
    const cite = event.target.closest("button.cite");
    if (cite) showSource(turn, cite.dataset.marker);
  });
  $("#turns").append(node);
  return turn;
}

function setStatus(turn, text, working = false) {
  const status = $(".answer-status", turn.node);
  status.textContent = text;
  status.classList.toggle("working", working);
  status.hidden = !text;
}

function showError(turn, message) {
  setStatus(turn, "");
  $(".answer", turn.node).append(h("p", { class: "answer-error", role: "alert", text: message }));
}

function finishTurn(turn, result) {
  const answer = $(".answer", turn.node);
  const text = $(".answer-text", turn.node);
  setStatus(turn, "");
  if (result.error) {
    text.replaceChildren();
    showError(turn, result.error);
  } else {
    text.innerHTML = renderAnswer(result.answer, turn.known);
    answer.classList.toggle("answer-refusal", Boolean(result.refusal));
    if (result.refusal && turn.searched) text.replaceChildren(...narrowSearchNote(turn));
    if (!result.refusal && $("#service-notice").dataset.kind === "generation") showNotice("");
  }
  if (turn.known.size) arrangeSources(turn, new Set(result.cited || []));
  if (!result.error && !result.refusal) {
    state.history.push({ role: "user", content: turn.question }, { role: "assistant", content: result.answer });
    state.history = state.history.slice(-HISTORY_TURNS);
  }
  answer.append(h("div", { class: "answer-foot" },
    h("span", { text: result.disclaimer || "Information, not legal advice." }),
    result.error ? null : feedbackButtons(turn, result),
  ));
}

/** Say which part of the library was searched, and offer the rest of it. */
function narrowSearchNote(turn) {
  return [
    h("p", {}, "No answer was found in ", h("strong", { text: turn.searched }), ", which is all this question searched."),
    h("p", {}, h("button", {
      type: "button", class: "widen-btn", text: "Search the whole library",
      onclick: () => { searchEverything(); ask(turn.question); },
    })),
  ];
}

function feedbackButtons(turn, result) {
  const wrap = h("span", { class: "feedback" }, h("span", { text: "Helpful?" }));
  for (const [rating, label] of [["up", "Yes"], ["down", "No"]]) {
    wrap.append(h("button", {
      type: "button", "aria-pressed": "false", text: label,
      onclick: async (event) => {
        for (const b of wrap.querySelectorAll("button")) { b.disabled = true; b.setAttribute("aria-pressed", "false"); }
        event.currentTarget.setAttribute("aria-pressed", "true");
        try {
          await api("/feedback", {
            method: "POST",
            body: JSON.stringify({
              question: turn.question, answer: result.answer.slice(0, 20000), rating,
              sources: (result.sources || []).map((s) => s.chunk_id).slice(0, 50),
              meta: { provider: result.meta?.provider, model: result.meta?.model },
            }),
          });
          wrap.firstChild.textContent = "Thanks for the feedback.";
        } catch {
          wrap.firstChild.textContent = "Feedback could not be sent.";
        }
      },
    }));
  }
  return wrap;
}

async function* readEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, index);
      buffer = buffer.slice(index + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) yield { event, data: JSON.parse(data.join("\n")) };
    }
  }
}

async function ask(question) {
  question = question.trim();
  if (!question) return;
  state.controller?.abort(); // a new question replaces one still being answered
  const controller = new AbortController();
  state.controller = controller;
  $("#thread").hidden = false;
  const turn = createTurn(question);
  const filters = currentFilters();
  if (state.scope) turn.searched = `\u201c${state.scope.title}\u201d`;
  else if (filters) turn.searched = `${filters.issuers.join(" and ")} publications`;
  turn.node.scrollIntoView({ behavior: "smooth", block: "start" });
  setBusy(true);
  let finished = false;
  let frame = 0;
  const paint = () => {
    frame = 0;
    $(".answer-text", turn.node).innerHTML = renderAnswer(turn.raw, turn.known);
  };

  try {
    const response = await fetch(`${API}/ask`, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question, history: state.history, filters, stream: true }),
    });
    if (!response.ok) {
      renderSources(turn, []);
      showError(turn, await errorMessage(response));
      return;
    }
    for await (const { event, data } of readEvents(response)) {
      if (event === "sources") {
        renderSources(turn, data.sources);
        setStatus(turn, "Writing the answer", true);
      } else if (event === "delta") {
        turn.raw += data.text;
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (event === "restart") {
        turn.raw = ""; // the answer broke off and is being written again
      } else if (event === "done") {
        if (frame) cancelAnimationFrame(frame);
        finished = true;
        finishTurn(turn, data);
      } else if (event === "error") {
        finished = true;
        showError(turn, data.message || "Something went wrong while writing the answer.");
      }
    }
    if (!finished) showError(turn, "The answer was interrupted. Please ask again.");
  } catch (error) {
    if (error.name !== "AbortError") showError(turn, "The service could not be reached. Check your connection and try again.");
  } finally {
    if (state.controller === controller) {
      state.controller = null;
      setBusy(false);
    }
  }
}

function setScope(doc) {
  state.scope = { id: doc.id, title: doc.title };
  $("#ask-scope-title").textContent = doc.title;
  $("#ask-scope").hidden = false;
  $("#doc-dialog").open && $("#doc-dialog").close();
  focusAsk();
}

function clearScope() {
  state.scope = null;
  $("#ask-scope").hidden = true;
}

function focusAsk() {
  const input = $("#thread").hidden ? $("#question") : $("#followup");
  input.scrollIntoView({ behavior: "smooth", block: "center" });
  input.focus({ preventScroll: true });
}

function newConversation() {
  state.controller?.abort();
  state.history = [];
  $("#turns").replaceChildren();
  $("#thread").hidden = true;
  $("#question").value = "";
  $("#ask").scrollIntoView({ behavior: "smooth" });
  $("#question").focus({ preventScroll: true });
}

// ------------------------------------------------------------ document view
async function openDocument(id) {
  const dialog = $("#doc-dialog");
  const body = $("#doc-body");
  body.replaceChildren(h("p", { class: "doc-kicker", text: "Loading…" }));
  if (!dialog.open) dialog.showModal();
  const url = new URL(location.href);
  url.searchParams.set("doc", id);
  history.replaceState(null, "", url);
  let doc;
  try {
    doc = await api(`/documents/${encodeURIComponent(id)}`);
  } catch (error) {
    body.replaceChildren(h("p", { class: "doc-status", text: error.status === 404 ? "This document is no longer in the library." : error.message }));
    return;
  }
  const facts = [
    ["Published", fmtLong(doc.published_date)],
    ["Reference", doc.reference],
    ["Category", doc.category],
    ["Pages", doc.n_pages ? fmtCount(doc.n_pages) : ""],
    ["Indexed", doc.indexed_at ? fmtLong(doc.indexed_at) : ""],
  ].filter(([, value]) => value);
  const statusText = {
    superseded: "This document has been replaced.",
    exposure_draft: "This is an exposure draft, published for comment. It is not yet binding.",
    delisted: "The regulator no longer lists this document on its website.",
  }[doc.status] || (doc.status_note ? "Part of this document has changed." : "");

  body.replaceChildren(...[
    h("p", { class: "doc-kicker", text: `${doc.issuer} · ${typeLabel(doc.doc_type)}` }),
    h("h2", { class: "doc-title", id: "doc-title", text: doc.title }),
    statusText ? h("p", { class: "doc-status" },
      `${statusText} `, doc.status_note || "",
      doc.replaced_by ? h("span", {}, " ", h("button", { type: "button", text: "Open the newer document", onclick: () => openDocument(doc.replaced_by.id) })) : null,
    ) : null,
    h("dl", { class: "doc-facts" }, facts.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })])),
    h("div", { class: "doc-actions" },
      doc.url ? h("a", { class: "btn btn-red", href: doc.url, target: "_blank", rel: "noopener noreferrer", text: "Open the official publication ↗" }) : null,
      h("button", { type: "button", class: "btn btn-ghost", text: "Ask about this document", onclick: () => setScope(doc) }),
    ),
    doc.replaces?.length ? h("div", {},
      h("h3", { class: "doc-section-title", text: "Replaces" }),
      h("ul", { class: "doc-related" }, doc.replaces.map((older) => h("li", {},
        h("button", { type: "button", text: `${older.title} (${fmtLong(older.published_date)})`, onclick: () => openDocument(older.id) }),
      ))),
    ) : null,
    doc.outline?.length ? h("div", {},
      h("h3", { class: "doc-section-title", text: "Contents" }),
      h("ol", { class: "doc-outline" }, doc.outline.slice(0, 40).map((entry) => h("li", {},
        entry.section, entry.page ? h("span", { text: ` · p. ${entry.page}` }) : null,
      ))),
    ) : null,
  ].filter(Boolean));
}

function closeDocument() {
  const url = new URL(location.href);
  url.searchParams.delete("doc");
  history.replaceState(null, "", url);
}

// --------------------------------------------------------------- doc rows
function docRow(doc) {
  return h("li", {},
    h("button", { type: "button", class: "row", onclick: () => openDocument(doc.id) },
      h("span", { class: "row-date", text: fmtShort(doc.published_date) }),
      h("span", { class: "row-issuer", text: doc.issuer }),
      h("span", { class: "row-title" }, doc.title, doc.status === doc.doc_type ? null : statusBadge(doc.status)),
      h("span", { class: "row-type", text: typeLabel(doc.doc_type) }),
    ),
  );
}

async function loadNew() {
  const list = $("#new-list");
  const params = new URLSearchParams({ sort: "newest", page_size: "8" });
  for (const type of NEW_TYPES) params.append("doc_type", type);
  try {
    const page = await api(`/documents?${params}`);
    list.replaceChildren(...(page.items.length ? page.items.map(docRow) : [h("li", { class: "rows-empty", text: "No publications yet. The library is still being built." })]));
  } catch (error) {
    list.replaceChildren(h("li", { class: "rows-empty", text: error.message }));
  }
}

// --------------------------------------------------------------- library
const library = { page: 1, total: 0, timer: 0, request: 0 };

function libraryParams(page) {
  const params = new URLSearchParams({ sort: $("#lib-sort").value, page: String(page), page_size: String(LIBRARY_PAGE) });
  const q = $("#lib-q").value.trim();
  if (q) params.set("q", q);
  if ($("#lib-issuer").value) params.set("issuer", $("#lib-issuer").value);
  const type = $("#lib-type").value;
  if (type === "instruments") for (const t of NEW_TYPES) params.append("doc_type", t);
  else if (type) params.set("doc_type", type);
  if ($("#lib-status").value) params.set("status", $("#lib-status").value);
  return params;
}

async function loadLibrary(append = false) {
  const list = $("#library-list");
  const more = $("#library-more");
  const request = ++library.request;
  library.page = append ? library.page + 1 : 1;
  more.disabled = true;
  try {
    const page = await api(`/documents?${libraryParams(library.page)}`);
    if (request !== library.request) return; // a newer search replaced this one
    library.total = page.total;
    const rows = page.items.map(docRow);
    if (append) list.append(...rows);
    else list.replaceChildren(...(rows.length ? rows : [h("li", { class: "rows-empty", text: "No documents match these filters." })]));
    const shown = list.querySelectorAll(".row").length;
    $("#library-count").textContent = `${fmtCount(shown)} of ${fmtCount(page.total)} documents`;
    more.hidden = shown >= page.total;
  } catch (error) {
    if (request === library.request) list.replaceChildren(h("li", { class: "rows-empty", text: error.message }));
  } finally {
    more.disabled = false;
  }
}

// ------------------------------------------------------------------ meta
function showNotice(message, kind = "") {
  const notice = $("#service-notice");
  notice.textContent = message;
  notice.dataset.kind = kind;
  notice.hidden = !message;
}

async function loadMeta() {
  try {
    const meta = await api("/meta");
    const byIssuer = meta.documents?.by_issuer || {};
    if (byIssuer.CBN) $("#stat-cbn").textContent = fmtCount(byIssuer.CBN);
    if (byIssuer.NDPC) $("#stat-ndpc").textContent = fmtCount(byIssuer.NDPC);
    if (meta.sync_interval_hours) $("#stat-interval").textContent = `${meta.sync_interval_hours} HRS`;
    const interval = meta.sync_interval_hours ? `every ${meta.sync_interval_hours} hours` : "automatically";
    $("#new-note").textContent = `Checked against cbn.gov.ng and ndpc.gov.ng ${interval}. New rules are searchable as soon as they land.`;

    const typeSelect = $("#lib-type");
    const types = Object.entries(meta.document_types || {}).sort((a, b) => b[1] - a[1]);
    for (const [type, count] of types) typeSelect.append(h("option", { value: type, text: `${typeLabel(type)} (${fmtCount(count)})` }));

    const footer = [];
    const checked = Object.entries(meta.last_checked || {}).sort();
    for (const [issuer, at] of checked) footer.push(`${issuer} last checked ${relativeTime(at)}`);
    if (meta.passages) footer.push(`${fmtCount(meta.passages)} passages indexed`);
    footer.push("Sources: cbn.gov.ng · ndpc.gov.ng");
    $("#footer-meta").textContent = footer.join(" · ");

    let message = "";
    let kind = "";
    if (!meta.index?.ready) message = "The library is loading. Questions will be answered in a moment.";
    else if (meta.generation && !meta.generation.available) {
      kind = "generation";
      message = "Written answers are switched off for the moment. Each question will still list the official passages that match it.";
    }
    const staleAfter = Math.max(48, 4 * (meta.sync_interval_hours || 6)) * 3600 * 1000;
    const stale = checked.filter(([, at]) => Date.now() - new Date(at) > staleAfter);
    if (!message && stale.length) {
      message = `${stale.map(([issuer, at]) => `The ${issuer} website was last reached ${relativeTime(at)}`).join(". ")}. Newer publications may be missing.`;
    }
    showNotice(message, kind);
  } catch {
    showNotice("The service is starting up. Some information may be missing for a minute.");
  }
}

// ------------------------------------------------------------------ wiring
function init() {
  $("#ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("#question");
    const question = input.value;
    if (!question.trim()) return;
    state.history = [];
    $("#turns").replaceChildren();
    input.value = "";
    ask(question);
  });
  $("#followup-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("#followup");
    const question = input.value;
    input.value = "";
    ask(question);
  });
  $("#new-conversation").addEventListener("click", newConversation);
  $("#ask-scope-clear").addEventListener("click", clearScope);
  for (const chip of document.querySelectorAll("#examples .chip")) {
    chip.addEventListener("click", () => {
      state.history = [];
      $("#turns").replaceChildren();
      searchEverything(); // the examples span both regulators
      ask(chip.dataset.question);
    });
  }
  for (const link of document.querySelectorAll("[data-focus-ask]")) {
    link.addEventListener("click", (event) => { event.preventDefault(); focusAsk(); });
  }

  $("#doc-close").addEventListener("click", () => $("#doc-dialog").close());
  $("#doc-dialog").addEventListener("close", closeDocument);
  $("#doc-dialog").addEventListener("click", (event) => {
    if (event.target === event.currentTarget) event.currentTarget.close(); // backdrop
  });

  $("#library-form").addEventListener("submit", (event) => { event.preventDefault(); loadLibrary(); });
  $("#lib-q").addEventListener("input", () => {
    clearTimeout(library.timer);
    library.timer = setTimeout(() => loadLibrary(), 300);
  });
  for (const id of ["#lib-issuer", "#lib-type", "#lib-status", "#lib-sort"]) {
    $(id).addEventListener("change", () => loadLibrary());
  }
  $("#library-more").addEventListener("click", () => loadLibrary(true));

  loadMeta();
  loadNew();
  loadLibrary();

  const shared = new URL(location.href).searchParams.get("doc");
  if (shared) openDocument(shared);
}

init();
