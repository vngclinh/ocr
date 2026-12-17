"use strict";
const $ = id => document.getElementById(id);
const state = {pages: [], visible: [], index: null, page: null, result: null, report: null,
  pageSeq: 0, listSeq: 0, runSeq: 0, disabled: new Set(), pinned: null};
const colors = {gt: "#2563eb", check: "#b45309", missed: "#ef7a16", line: "#16a34a", word: "#7c3aed", bad: "#dc2626", proxy: "#64748b"};
const legend = [["gt", "GT từ", colors.gt], ["check", "GT check", colors.check],
  ["missed", "GT bỏ sót", colors.missed], ["line", "OCR dòng/vùng", colors.line],
  ["word", "OCR từ khớp", colors.word], ["bad", "OCR từ chưa khớp/sai text", colors.bad], ["proxy", "GT dòng ghép", colors.proxy]];
const fmt = value => value == null ? "—" : (100 * value).toFixed(1) + "%";
const number = value => value == null ? "—" : Number(value).toLocaleString("vi-VN");
function showError(error) { $("error").hidden = !error; $("error").textContent = error ? String(error.message || error) : ""; }
function action(fn) { return (...args) => Promise.resolve().then(() => fn(...args)).catch(showError); }
async function api(path, params = {}) {
  const response = await fetch(path + "?" + new URLSearchParams(params));
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}
function row(table, key, value) {
  const tr = document.createElement("tr");
  for (const text of [key, value == null ? "—" : String(value)]) {
    const td = document.createElement("td"); td.textContent = text; tr.append(td);
  }
  table.append(tr);
}
function tableOf(entries) {
  const table = document.createElement("table"); entries.forEach(([key, value]) => row(table, key, value)); return table;
}
function runRow(index) { return state.report?.pages?.find(p => p.dataset === $("dataset").value && p.index === index); }
function hasErrors(rec) {
  if (!rec) return false;
  if (rec.status !== "ok") return true;
  const ev = rec.evaluation;
  if (ev?.excluded) return false;
  const m = ev?.word?.metrics || ev?.word_coverage_by_lines?.metrics;
  return m && ((ev.word ? m.tp : m.gt_covered) < m.gt || (ev.word?.end_to_end?.tp ?? m.tp) < m.pred);
}
function updateRunStats() {
  const summary = state.report?.datasets?.[$("dataset").value];
  if (!summary) { $("global").textContent = ""; return; }
  const metrics = summary.metrics;
  $("global").textContent = `${summary.ok}/${summary.pages} đã chạy · ${summary.missing_image} thiếu ảnh · ${summary.error} lỗi` +
    (metrics.word ? ` · Word F1 ${fmt(metrics.word.f1)}` : metrics.word_coverage_by_lines ? ` · Độ phủ từ ${fmt(metrics.word_coverage_by_lines.gt_coverage_recall)}` : "") +
    (metrics.recognition ? ` · CER ${fmt(metrics.recognition.cer)}` : "");
}
function renderList() {
  const query = $("pageSearch").value.trim().toLocaleLowerCase();
  const filter = $("pageFilter").value;
  state.visible = state.pages.filter(p => (!query || p.image.toLocaleLowerCase().includes(query)) &&
    (filter === "all" || filter === "missing" && !p.image_exists || filter === "empty" && !p.n_words ||
      filter === "check" && (p.n_check || p.n_suspect) || filter === "processed" && runRow(p.index)?.status === "ok" ||
      filter === "errors" && hasErrors(runRow(p.index))));
  const fragment = document.createDocumentFragment();
  for (const page of state.visible) {
    const button = document.createElement("button"); button.type = "button";
    button.className = "page" + (page.index === state.index ? " selected" : ""); button.dataset.index = page.index;
    const name = document.createElement("span"); name.className = "name"; name.textContent = page.image;
    const meta = document.createElement("span"); meta.className = "meta";
    const record = runRow(page.index);
    meta.textContent = `${number(page.n_words)} từ` + (!page.image_exists ? " · Thiếu PNG" : "") +
      (page.n_check ? ` · ${page.n_check} check` : "") + (page.n_suspect ? ` · ${page.n_suspect} suspect` : "") +
      (record ? ` · ${record.status === "ok" ? "OCR ✓" : record.status}` : "");
    button.append(name, meta); button.addEventListener("click", action(() => selectPage(page.index))); fragment.append(button);
  }
  $("pages").replaceChildren(fragment);
  $("listStats").textContent = `${state.visible.length}/${state.pages.length} trang · ${state.pages.filter(p => !p.image_exists).length} thiếu ảnh`;
  updatePosition();
}
function updatePosition() {
  const at = state.visible.findIndex(p => p.index === state.index);
  $("position").textContent = at < 0 ? "—" : `${at + 1}/${state.visible.length}`;
  $("prev").disabled = at <= 0; $("next").disabled = at < 0 || at >= state.visible.length - 1;
  document.querySelectorAll(".page").forEach(el => el.classList.toggle("selected", Number(el.dataset.index) === state.index));
}
async function loadRuns() {
  const seq = ++state.runSeq;
  const old = $("run").value;
  const runs = await api("/api/runs");
  if (seq !== state.runSeq) return;
  $("run").replaceChildren(new Option("Chỉ ground truth", ""));
  for (const run of runs) $("run").add(new Option(`${run.id} · ${run.config.mode}${run.complete ? "" : " · đang chạy/dở"}`, run.id));
  if (runs.some(r => r.id === old)) $("run").value = old;
  await loadReport();
}
async function loadReport() {
  const run = $("run").value;
  state.report = null;
  if (run) {
    const report = await api("/api/run", {run});
    if ($( "run").value !== run) return;
    state.report = report;
  }
  updateRunStats(); renderList();
  if (state.index != null) await selectPage(state.index);
}
async function loadDataset() {
  const seq = ++state.listSeq;
  ++state.pageSeq; state.page = null; state.result = null; state.index = null;
  $("frame").hidden = true; $("notice").hidden = true; $("error").hidden = true;
  $("pageTitle").textContent = "Đang lập chỉ mục / tải danh sách…";
  const pages = await api("/api/pages", {dataset: $("dataset").value});
  if (seq !== state.listSeq) return;
  state.pages = pages; renderList(); updateRunStats();
  if (state.visible.length) await selectPage(state.visible[0].index);
}
async function selectPage(index) {
  const seq = ++state.pageSeq;
  const dataset = $("dataset").value;
  const run = $("run").value;
  state.index = index; state.page = null; state.result = null;
  $("tip").hidden = true; $("frame").hidden = true; $("notice").hidden = true; clearPin(); updatePosition();
  $("pageTitle").textContent = "Đang tải trang…";
  showError(null);
  const payload = await api("/api/page", {dataset, index, run});
  if (seq !== state.pageSeq) return;
  state.page = payload.page; state.result = payload.result;
  const p = state.page;
  $("pageTitle").textContent = p.image;
  $("pageMeta").textContent = `${p.width} × ${p.height} px · ${p.dpi || 300} dpi · ${number(p.words.length)} từ · ${p.document}`;
  $("frame").hidden = false; $("image").hidden = !p.image_exists;
  $("frame").style.aspectRatio = `${p.width} / ${p.height}`;
  if (p.image_exists) $("image").src = "/image?" + new URLSearchParams({dataset, index});
  else $("image").removeAttribute("src");
  const notices = [];
  if (!p.image_exists) notices.push("Thiếu ảnh PNG. Box GT vẫn hiển thị trên nền trắng; trang này không tham gia benchmark.");
  if (!p.words.length) notices.push("GT rỗng: có thể là trang trắng hoặc scan chưa có text layer. Mặc định loại khỏi điểm đánh giá.");
  if (run && !state.result) notices.push("Trang chưa có kết quả trong lần chạy đã chọn.");
  if (state.result?.status === "error") notices.push(state.result.error);
  if (state.result?.prediction?.word_grouping_warnings?.length) notices.push("Một số dòng không ghép được token theo whitespace; giữ box native và ghi cảnh báo trong JSON.");
  if (state.result?.stale) notices.push("GT hoặc ảnh đã thay đổi sau lần chạy; chỉ số đã lưu có thể không còn khớp. Hãy chạy vào thư mục kết quả mới.");
  $("notice").hidden = !notices.length; $("notice").textContent = notices.join(" ");
  renderMetrics(); renderBoxes(); renderTranscript();
  const selected = $("pages").querySelector(".selected");
  selected?.scrollIntoView({block: "nearest"});
}
function renderMetrics() {
  const p = state.page, r = state.result;
  const entries = [["GT từ", number(p.words.length)], ["text_check / suspect", `${p.words.filter(w => w.check.length).length} / ${p.words.filter(w => w.suspect).length}`]];
  if (r) {
    entries.push(["Trạng thái", r.status], ["Thời gian pipeline", `${r.time_ms} ms`], ["OCR dòng / từ", `${r.pred_lines} / ${r.pred_words}`]);
    const ev = r.evaluation;
    if (ev?.excluded) entries.push(["Đánh giá", "Loại: GT rỗng"]);
    else if (ev) {
      entries.push(["Độ phủ từ bởi dòng", fmt(ev.word_coverage_by_lines?.metrics.gt_coverage_recall)],
        ["Dòng ghép · F1", fmt(ev.line_proxy?.metrics.f1)]);
      if (ev.word) entries.push(["Word precision", fmt(ev.word.metrics.precision)], ["Word recall", fmt(ev.word.metrics.recall)],
        ["Word F1", fmt(ev.word.metrics.f1)], ["Word text + box F1", fmt(ev.word.end_to_end.f1)]);
      if (ev.recognition) entries.push(["CER (ghép theo vị trí)", fmt(ev.recognition.cer)], ["WER (ghép theo vị trí)", fmt(ev.recognition.wer)]);
    }
  }
  $("metrics").replaceChildren(tableOf(entries));
}
function lineProxies(words) {
  const groups = new Map();
  words.forEach((w, i) => {
    const key = `b${w.block ?? "unknown-" + i}-l${w.line ?? i}`;
    if (!groups.has(key)) groups.set(key, []); groups.get(key).push(w);
  });
  return Array.from(groups, ([key, group]) => ({line_id: key, text: group.sort((a,b) => a.order-b.order).map(w => w.text).join(" "),
    bbox: [Math.min(...group.map(w => w.bbox[0])), Math.min(...group.map(w => w.bbox[1])), Math.max(...group.map(w => w.bbox[2])), Math.max(...group.map(w => w.bbox[3]))]}));
}
function renderBoxes() {
  const p = state.page; if (!p) return;
  const root = $("overlay"); root.replaceChildren(); state.pinned = null;
  root.setAttribute("viewBox", `0 0 ${p.width} ${p.height}`);
  root.classList.toggle("ghost", !$("showBoxes").checked);
  const ev = state.result?.evaluation;
  const pred = state.result?.status === "ok" ? state.result.prediction : null;
  const term = $("wordSearch").value.trim().toLocaleLowerCase();
  const ordMap = new Map((ev?.gt_orders || []).map((order, i) => [order, i]));
  const wordMatches = new Map((ev?.word?.matches || []).map(m => [m.gt, m]));
  const predMatches = new Map((ev?.word?.matches || []).map(m => [m.pred, m]));
  function shape(item, kind, colorKey, extra = {}) {
    if (state.disabled.has(colorKey) || term && !(item.text || "").toLocaleLowerCase().includes(term)) return;
    const box = item.bbox;
    const poly = item.poly || [[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]]];
    const el = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    el.setAttribute("points", poly.map(point => point.join(",")).join(" "));
    el.setAttribute("class", `box ${kind}`); el.style.setProperty("--c", colors[colorKey]);
    const object = {...item, ...extra, kind};
    el.addEventListener("mouseenter", event => showTip(object, event));
    el.addEventListener("mousemove", moveTip); el.addEventListener("mouseleave", () => $("tip").hidden = true);
    el.addEventListener("click", () => pin(object, el)); root.append(el);
  }
  if ($("gtLines").checked) lineProxies(p.words).forEach(line => shape(line, "gtLine", "proxy"));
  if ($("predLines").checked) pred?.lines.forEach(line => shape(line, "predLine", "line"));
  if ($("gt").checked) p.words.forEach(word => {
    if ($("suspect").checked && !word.suspect && !word.check.length) return;
    const gi = ordMap.get(word.order), match = wordMatches.get(gi);
    const covered = ev?.word_coverage_by_lines?.gt_coverage?.[gi];
    const strict = $("predWords").checked && ev?.word;
    const missed = gi != null && (strict ? !match : covered != null && covered < (ev?.word_coverage_by_lines?.metrics.coverage_threshold || .5));
    shape(word, "gtWord", missed ? "missed" : word.check.length ? "check" : "gt", {
      coverage: covered, matched_text: match ? pred.words[match.pred].text : undefined,
      iou: match?.iou, status: missed ? "Bỏ sót" : gi != null ? "Đã đối chiếu" : "Ground truth"});
  });
  if ($("predWords").checked) pred?.words.forEach((word, i) => {
    const match = predMatches.get(i);
    const reference = match ? p.words.find(w => w.order === ev.gt_orders[match.gt]) : null;
    shape(word, "predWord", ev?.word && (!match || !match.text_exact) ? "bad" : "word", {
      matched_text: reference?.text, iou: match?.iou, text_exact: match?.text_exact,
      status: match ? match.text_exact ? "Khớp box + text" : "Khớp box, khác text" : ev?.word ? "Chưa khớp GT" : "Chưa đánh giá"});
  });
}
function describe(obj) {
  return `${obj.text || "(vùng detection)"}\n${obj.kind} · ${obj.status || ""}` +
    (obj.score != null ? ` · score ${Number(obj.score).toFixed(3)}` : "") +
    (obj.bbox ? `\n[${obj.bbox.map(v => Number(v).toFixed(1)).join(", ")}]` : "");
}
function showTip(obj, event) { $("tip").textContent = describe(obj); $("tip").hidden = false; moveTip(event); }
function moveTip(event) {
  const tip = $("tip"); if (tip.hidden) return;
  tip.style.left = Math.max(6, Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(6, Math.min(event.clientY + 14, innerHeight - tip.offsetHeight - 8)) + "px";
}
function clearPin() { state.pinned?.classList.remove("pinned"); state.pinned = null; $("info").textContent = "Rê chuột để xem từ; bấm để ghim thông tin. Esc để bỏ chọn."; }
function pin(obj, el) {
  state.pinned?.classList.remove("pinned"); state.pinned = el; el.classList.add("pinned");
  const word = document.createElement("div"); word.className = "word"; word.textContent = obj.text || "(vùng detection)";
  const entries = [["Lớp", obj.kind], ["Trạng thái", obj.status], ["Label", obj.label], ["Bbox px", obj.bbox?.map(v => Number(v).toFixed(1)).join(", ")]];
  for (const key of ["order", "block", "line", "line_id", "angle", "raw_angle", "suspect", "merged", "digit_seq", "cjk_touched", "parent_line", "score", "score_kind", "box_source", "iou", "text_exact", "matched_text"]) {
    if (obj[key] != null) entries.push([key, obj[key]]);
  }
  if (obj.bbox_pt) entries.push(["Bbox PDF pt", obj.bbox_pt.join(", ")]);
  if (obj.check?.length) entries.push(["Lý do check", obj.check.join(", ")]);
  if (obj.coverage != null) entries.push(["Độ phủ bởi dòng", fmt(obj.coverage)]);
  $("info").replaceChildren(word, tableOf(entries));
}
function renderTranscript() {
  if (!state.page) return;
  const lines = $("transcriptMode").value === "gt" ? lineProxies(state.page.words) : state.result?.prediction?.lines || [];
  $("transcript").textContent = lines.map(line => line.text).join("\n");
}
function step(delta) {
  const at = state.visible.findIndex(page => page.index === state.index), next = at + delta;
  if (next >= 0 && next < state.visible.length) return selectPage(state.visible[next].index);
}
legend.forEach(([key, label, color]) => {
  const button = document.createElement("button"); button.className = "chip"; button.style.setProperty("--c", color);
  const dot = document.createElement("i"); button.append(dot, document.createTextNode(label));
  button.addEventListener("click", () => { state.disabled.has(key) ? state.disabled.delete(key) : state.disabled.add(key); button.classList.toggle("off", state.disabled.has(key)); renderBoxes(); });
  $("legend").append(button);
});
$("dataset").addEventListener("change", action(loadDataset)); $("run").addEventListener("change", action(loadReport));
$("refresh").addEventListener("click", action(async () => { await loadRuns(); await loadDataset(); }));
for (const id of ["pageSearch", "pageFilter"]) $(id).addEventListener("input", renderList);
for (const id of ["gt", "gtLines", "predLines", "predWords", "showBoxes", "suspect"]) $(id).addEventListener("change", () => { clearPin(); renderBoxes(); });
$("wordSearch").addEventListener("input", renderBoxes); $("transcriptMode").addEventListener("change", renderTranscript);
$("zoom").addEventListener("input", () => { $("frame").style.width = $("zoom").value + "%"; $("zoomValue").textContent = $("zoom").value + "%"; });
$("prev").addEventListener("click", action(() => step(-1))); $("next").addEventListener("click", action(() => step(1)));
$("image").addEventListener("error", () => showError("Không tải được ảnh. Kiểm tra đường dẫn và file PNG, rồi bấm Làm mới."));
window.addEventListener("keydown", action(event => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (event.key === "Escape") clearPin();
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); return step(event.key === "ArrowLeft" ? -1 : 1); }
}));
action(async () => {
  const data = await api("/api/datasets");
  for (const name of data.datasets) $("dataset").add(new Option(name, name));
  await loadDataset(); await loadRuns();
})();
