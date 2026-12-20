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
  const page = result.page_number ? ` · page ${result.page_number}` : "";
  item.append(
    element("h3", result.filename),
    element("p", `Similarity ${result.cosine_similarity.toFixed(3)}${page} · chunk ${result.chunk_index}`, "meta"),
    element("p", result.content),
  );
  return item;
}

const uploadStatus = $("#upload-status");
onSubmit($("#upload-form"), uploadStatus, "Uploading and embedding…", async () => {
  const data = new FormData();
  data.append("file", $("#file").files[0]);
  const body = await request("/documents/upload", { method: "POST", body: data });
  setStatus(uploadStatus, `Uploaded ${body.filename} (${body.total_chunks} chunks).`);
  $("#upload-form").reset();
});

const searchStatus = $("#search-status");
onSubmit($("#search-form"), searchStatus, "Searching…", async () => {
  $("#results").replaceChildren();
  const body = await request("/documents/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: $("#query").value,
      top_k: Number($("#top-k").value),
      page_number: Number($("#page-number").value) || null,
      source: $("#source").value.trim() || null,
    }),
  });
  $("#results").replaceChildren(...body.results.map(renderResult));
  setStatus(searchStatus, body.total_results ? `${body.total_results} result(s)` : "No matching passages.");
});
