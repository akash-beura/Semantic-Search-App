const $ = (selector) => document.querySelector(selector);

function setStatus(element, message, isError = false) {
  element.textContent = message;
  element.classList.toggle("error", isError);
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    // FastAPI sends a string for HTTPException and a list for validation errors
    const detail = Array.isArray(body.detail)
      ? body.detail.map((item) => item.msg).join(", ")
      : body.detail;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

// Disables the button while the request runs and reports failures
function onSubmit(form, status, pending, action) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector("button");
    button.disabled = true;
    setStatus(status, typeof pending === "function" ? pending() : pending);
    try {
      await action();
    } catch (error) {
      setStatus(status, error.message, true);
    } finally {
      button.disabled = false;
    }
  });
}

// Document text is untrusted, so it is only ever set with textContent
function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function renderResult(result) {
  const item = document.createElement("li");
  const page = result.page_number ? `Page ${result.page_number} · ` : "";

  const title = document.createElement("div");
  title.append(
    element("h3", result.filename),
    element("p", `${page}Chunk ${result.chunk_index}`, "meta"),
  );

  const meter = document.createElement("meter");
  meter.max = 1;
  meter.value = result.cosine_similarity;
  const score = element("div", `Similarity ${result.cosine_similarity.toFixed(3)}`, "score");
  score.append(meter);

  const head = element("div", "", "result-head");
  head.append(title, score);

  const content = element("p", result.content, "content clamped");
  const more = element("button", "Show more", "link");
  more.type = "button";
  more.addEventListener("click", () => {
    const clamped = content.classList.toggle("clamped");
    more.textContent = clamped ? "Show more" : "Show less";
  });

  item.append(head, content, more, documentButton(result.document_id));
  return item;
}

// Short passages fit without a toggle. Needs the items to be on the page.
function hideUnneededToggles() {
  for (const content of document.querySelectorAll(".content")) {
    content.nextElementSibling.hidden = content.scrollHeight <= content.clientHeight;
  }
}

const fileInput = $("#file");
const fileName = $("#file-name");
const emptyFileLabel = fileName.textContent;
fileInput.addEventListener("change", () => {
  fileName.textContent = fileInput.files[0]?.name ?? emptyFileLabel;
});
$("#upload-form").addEventListener("reset", () => {
  fileName.textContent = emptyFileLabel;
});
for (const [type, active] of [["dragenter", true], ["dragleave", false], ["drop", false]]) {
  fileInput.addEventListener(type, () => fileInput.parentElement.classList.toggle("dragging", active));
}

const uploadStatus = $("#upload-status");
onSubmit($("#upload-form"), uploadStatus, "Uploading and embedding…", async () => {
  const data = new FormData();
  data.append("file", $("#file").files[0]);
  const body = await request("/documents/upload", { method: "POST", body: data });
  setStatus(uploadStatus, `Uploaded ${body.filename} (${body.total_chunks} chunks). Document ID: ${body.stored_filename.split(".")[0]}`);
  $("#upload-form").reset();
});

// Narrows the next search to one document
function documentButton(documentId) {
  const button = element("button", "Search only this document", "link");
  button.type = "button";
  button.addEventListener("click", () => {
    $("#document-id").value = documentId;
    $("#query").focus();
  });
  return button;
}

function statsLine(stats) {
  return element("p", `${stats.included_chunks} of ${stats.retrieved_chunks} chunks · ${stats.context_tokens} of ${stats.token_budget} tokens (${stats.budget_utilization}%) · ${stats.skipped_token_budget} over budget · ${stats.skipped_empty_chunks} empty`, "meta");
}

function copyButton(label, text) {
  const button = element("button", label, "link");
  button.type = "button";
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  });
  return button;
}

// Numbered to match the [Chunk N] labels in the context sent to the model
function renderSources(sources) {
  return sources.map((source, index) => {
    const entry = document.createElement("li");
    const page = source.page_number ? ` · page ${source.page_number}` : "";
    entry.append(
      element("h3", `[Chunk ${index + 1}] ${source.filename}`),
      element("p", `Similarity ${source.cosine_similarity.toFixed(3)}${page} · chunk ${source.chunk_index}`, "meta"),
      documentButton(source.document_id),
    );
    return entry;
  });
}

function renderContext(body) {
  const item = document.createElement("li");
  item.append(
    element("h3", "Context"),
    statsLine(body.stats),
    element("p", body.context || "Nothing to include.", "content"),
  );
  if (body.context) item.append(copyButton("Copy context", body.context));
  return [item, ...renderSources(body.sources)];
}

function renderAnswer(body) {
  const item = document.createElement("li");
  item.append(element("h3", "Answer"), statsLine(body.stats));
  if (body.generation_skipped) {
    item.append(element("p", "No usable context was retrieved, so the model was not called.", "meta"));
  }
  item.append(element("p", body.answer, "content"), copyButton("Copy answer", body.answer));
  return [item, ...renderSources(body.sources)];
}

const selectedMode = () => $('input[name="mode"]:checked').value;

// Fields outside the selected mode are hidden, and disabled so they are not validated
function showModeFields() {
  for (const field of document.querySelectorAll("[data-modes]")) {
    const active = field.dataset.modes.split(" ").includes(selectedMode());
    field.hidden = !active;
    field.querySelector("input").disabled = !active;
  }
}

for (const radio of document.querySelectorAll('input[name="mode"]')) {
  radio.addEventListener("change", () => {
    showModeFields();
    $("#results").replaceChildren();
    setStatus(searchStatus, "");
  });
}
// The browser may restore a previously selected mode on reload
showModeFields();

const searchStatus = $("#search-status");
const searchPending = () => selectedMode() === "answer" ? "Generating answer… this can take a while." : "Searching…";
onSubmit($("#search-form"), searchStatus, searchPending, async () => {
  $("#results").replaceChildren();
  const mode = selectedMode();
  const payload = {
    query: $("#query").value,
    top_k: Number($("#top-k").value),
    document_id: $("#document-id").value.trim() || null,
    page_number: Number($("#page-number").value) || null,
    source: $("#source").value.trim() || null,
  };
  if (mode !== "search") payload.token_budget = Number($("#token-budget").value);
  if (mode === "answer") {
    payload.temperature = Number($("#temperature").value);
    payload.top_p = Number($("#top-p").value);
    payload.generation_top_k = Number($("#generation-top-k").value);
  }

  const url = { search: "/documents/search", rag: "/rag/retrieve", answer: "/rag/answer" }[mode];
  const body = await request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  // The mode was switched while waiting, so this response is no longer wanted
  if (mode !== selectedMode()) return;

  if (mode === "search") {
    $("#results").replaceChildren(...body.results.map(renderResult));
    hideUnneededToggles();
    setStatus(searchStatus, body.total_results ? `${body.total_results} result(s)` : "No matching passages.");
  } else {
    $("#results").replaceChildren(...(mode === "rag" ? renderContext(body) : renderAnswer(body)));
    setStatus(searchStatus, `${body.sources.length} source(s)`);
  }
});
