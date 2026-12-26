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
    setStatus(status, pending);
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

function renderContext(body) {
  const stats = body.stats;
  const item = document.createElement("li");
  const copy = element("button", "Copy context", "link");
  copy.type = "button";
  copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(body.context);
    copy.textContent = "Copied";
  });
  item.append(
    element("h3", "Context"),
    element("p", `${stats.included_chunks} of ${stats.retrieved_chunks} chunks · ${stats.context_tokens} of ${stats.token_budget} tokens (${stats.budget_utilization}%) · ${stats.skipped_token_budget} over budget · ${stats.skipped_empty_chunks} empty`, "meta"),
    element("p", body.context || "Nothing to include.", "content"),
  );
  if (body.context) item.append(copy);

  const sources = body.sources.map((source, index) => {
    const entry = document.createElement("li");
    const page = source.page_number ? ` · page ${source.page_number}` : "";
    entry.append(
      element("h3", `[Chunk ${index + 1}] ${source.filename}`),
      element("p", `Similarity ${source.cosine_similarity.toFixed(3)}${page} · chunk ${source.chunk_index}`, "meta"),
      documentButton(source.document_id),
    );
    return entry;
  });
  return [item, ...sources];
}

const isRag = () => $('input[name="mode"]:checked').value === "rag";

// The token budget only applies to RAG retrieval
for (const radio of document.querySelectorAll('input[name="mode"]')) {
  radio.addEventListener("change", () => {
    $("#budget-field").hidden = !isRag();
    $("#token-budget").disabled = !isRag();
    $("#results").replaceChildren();
    setStatus(searchStatus, "");
  });
}

const searchStatus = $("#search-status");
onSubmit($("#search-form"), searchStatus, "Searching…", async () => {
  $("#results").replaceChildren();
  const rag = isRag();
  const payload = {
    query: $("#query").value,
    top_k: Number($("#top-k").value),
    document_id: $("#document-id").value.trim() || null,
    page_number: Number($("#page-number").value) || null,
    source: $("#source").value.trim() || null,
  };
  if (rag) payload.token_budget = Number($("#token-budget").value);

  const body = await request(rag ? "/rag/retrieve" : "/documents/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (rag) {
    $("#results").replaceChildren(...renderContext(body));
    setStatus(searchStatus, `${body.total_chunks} source(s)`);
  } else {
    $("#results").replaceChildren(...body.results.map(renderResult));
    hideUnneededToggles();
    setStatus(searchStatus, body.total_results ? `${body.total_results} result(s)` : "No matching passages.");
  }
});
