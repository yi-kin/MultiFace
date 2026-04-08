const healthBadge = document.getElementById("health-badge");
const form = document.getElementById("infer-form");
const runBtn = document.getElementById("run-btn");
const formMsg = document.getElementById("form-msg");
const imageFileInput = document.getElementById("image_file");
const maskThresholdModeSelect = document.getElementById("mask_threshold_mode");
const maskThresholdQuantileInput = document.getElementById("mask_threshold_quantile");
const gtSelect = document.getElementById("gt_annotation_json");
const profileSelect = document.getElementById("dataset_profile");
const autoApplyProfileCheckbox = document.getElementById("auto_apply_profile_defaults");

const kpiLabel = document.getElementById("kpi-label");
const kpiScore = document.getElementById("kpi-score");
const kpiFaces = document.getElementById("kpi-faces");
const kpiSeg = document.getElementById("kpi-seg");

const imgVis = document.getElementById("img-vis");
const imgStage3 = document.getElementById("img-stage3");
const imgGt = document.getElementById("img-gt");
const imgCompare = document.getElementById("img-compare");

const evidenceList = document.getElementById("evidence-list");
const reasoning = document.getElementById("reasoning");
const facesBody = document.getElementById("faces-body");

let serverOptions = null;

function num(id) {
  return Number(document.getElementById(id).value);
}

function txt(id) {
  return document.getElementById(id).value.trim();
}

function checked(id) {
  return document.getElementById(id).checked;
}

function setInputValue(id, value) {
  const el = document.getElementById(id);
  if (!el || value === undefined || value === null) {
    return;
  }
  el.value = String(value);
}

function setInputChecked(id, value) {
  const el = document.getElementById(id);
  if (!el || value === undefined || value === null) {
    return;
  }
  el.checked = Boolean(value);
}

function inferProfileFromPath(path) {
  const v = String(path || "").toLowerCase();
  if (v.includes("ffiw")) {
    return "ffiw";
  }
  if (v.includes("openforensics") || v.includes("openforensic")) {
    return "openforensics";
  }
  return "";
}

function applyProfileDefaults(profileName) {
  if (!serverOptions || !serverOptions.profile_defaults) {
    return;
  }
  const defaults = serverOptions.profile_defaults[profileName] || {};
  setInputValue("det_threshold", defaults.det_threshold);
  setInputValue("min_face_size", defaults.min_face_size);
  setInputValue("max_faces", defaults.max_faces);
  setInputValue("mask_gate_fake_prob_threshold", defaults.mask_gate_fake_prob_threshold);
  setInputValue("mask_threshold_mode", defaults.mask_threshold_mode);
  setInputValue("mask_threshold_quantile", defaults.mask_threshold_quantile);
  setInputValue("full_mask_threshold", defaults.full_mask_threshold);
  setInputValue("image_fake_prob_threshold", defaults.image_fake_prob_threshold);
  setInputChecked("gate_mask_by_fake_prob", defaults.gate_mask_by_fake_prob);
  setInputChecked("compare_include_gt_mask", defaults.compare_include_gt_mask);
  syncMaskThresholdModeUi();
}

function applyProfileDefaultsFromSelection() {
  if (!checked("auto_apply_profile_defaults")) {
    return;
  }
  let profile = txt("dataset_profile");
  if (profile === "auto") {
    profile = inferProfileFromPath(txt("gt_annotation_json")) || "openforensics";
  }
  applyProfileDefaults(profile);
}

function syncMaskThresholdModeUi() {
  const isQuantile = txt("mask_threshold_mode") === "quantile";
  maskThresholdQuantileInput.disabled = !isQuantile;
  maskThresholdQuantileInput.style.opacity = isQuantile ? "1" : "0.6";
}

function setSelectOptions(selectId, options, preferredValue) {
  const select = document.getElementById(selectId);
  select.innerHTML = "";

  if (!Array.isArray(options) || options.length === 0) {
    const op = document.createElement("option");
    op.value = preferredValue || "";
    op.textContent = preferredValue || "(无可用项)";
    select.appendChild(op);
    return;
  }

  for (const item of options) {
    const op = document.createElement("option");
    op.value = String(item);
    op.textContent = String(item);
    if (String(item) === String(preferredValue || "")) {
      op.selected = true;
    }
    select.appendChild(op);
  }

  if (preferredValue && !options.includes(preferredValue)) {
    const op = document.createElement("option");
    op.value = String(preferredValue);
    op.textContent = String(preferredValue);
    op.selected = true;
    select.appendChild(op);
  }
}

async function loadServerOptions() {
  const res = await fetch("/api/options");
  if (!res.ok) {
    throw new Error("无法获取服务器文件列表");
  }

  const data = await res.json();
  const defaults = data.defaults || {};
  serverOptions = data;

  setSelectOptions("config", data.configs || [], defaults.config);
  setSelectOptions("gt_annotation_json", data.gt_annotation_jsons || [], defaults.gt_annotation_json);
  setSelectOptions("dataset_profile", data.dataset_profiles || ["auto", "openforensics", "ffiw"], defaults.dataset_profile || "auto");
  setSelectOptions("stage1_checkpoint", data.stage1_checkpoints || [], defaults.stage1_checkpoint);
  setSelectOptions("stage3_checkpoint", data.stage3_checkpoints || [], defaults.stage3_checkpoint);
  setSelectOptions("device", data.devices || [], defaults.device);

  setInputValue("max_new_tokens", defaults.max_new_tokens);
  setInputValue("det_threshold", defaults.det_threshold);
  setInputValue("min_face_size", defaults.min_face_size);
  setInputValue("max_faces", defaults.max_faces);
  setInputValue("mask_threshold_mode", defaults.mask_threshold_mode);
  setInputValue("mask_threshold_quantile", defaults.mask_threshold_quantile);
  setInputValue("full_mask_threshold", defaults.full_mask_threshold);
  setInputValue("mask_gate_fake_prob_threshold", defaults.mask_gate_fake_prob_threshold);
  setInputValue("image_fake_prob_threshold", defaults.image_fake_prob_threshold);
  setInputChecked("gate_mask_by_fake_prob", defaults.gate_mask_by_fake_prob);
  setInputChecked("compare_include_gt_mask", defaults.compare_include_gt_mask);
  setInputChecked("auto_apply_profile_defaults", true);
  syncMaskThresholdModeUi();
  applyProfileDefaultsFromSelection();
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) {
      throw new Error("bad health response");
    }
    const data = await res.json();
    healthBadge.textContent = `服务在线: ${data.status}`;
    healthBadge.style.background = "#065f46";
  } catch (e) {
    healthBadge.textContent = "服务离线";
    healthBadge.style.background = "#991b1b";
  }
}

function resetImages() {
  [imgVis, imgStage3, imgGt, imgCompare].forEach((el) => {
    el.removeAttribute("src");
  });
}

function setImageIfExists(el, url) {
  if (url) {
    el.src = `${url}?t=${Date.now()}`;
  } else {
    el.removeAttribute("src");
  }
}

function renderFaces(faces) {
  facesBody.innerHTML = "";
  if (!Array.isArray(faces) || faces.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = "<td colspan='6'>未检测到人脸或无结果</td>";
    facesBody.appendChild(tr);
    return;
  }

  for (const f of faces) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${f.face_index}</td>
      <td>${f.stage1_pred_label}</td>
      <td>${Number(f.stage1_fake_prob || 0).toFixed(4)}</td>
      <td>${Number(f.stage1_real_prob || 0).toFixed(4)}</td>
      <td>${(f.bbox_xyxy || []).join(", ")}</td>
      <td>${f.mask_kept ? "yes" : "no"}</td>
    `;
    facesBody.appendChild(tr);
  }
}

function renderEvidence(lines) {
  evidenceList.innerHTML = "";
  if (!Array.isArray(lines) || lines.length === 0) {
    const li = document.createElement("li");
    li.textContent = "无证据文本";
    evidenceList.appendChild(li);
    return;
  }
  for (const line of lines) {
    const li = document.createElement("li");
    li.textContent = String(line);
    evidenceList.appendChild(li);
  }
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  formMsg.textContent = "正在推理，请稍候（Stage3 可能耗时较长）...";
  runBtn.disabled = true;

  if (!imageFileInput.files || imageFileInput.files.length === 0) {
    formMsg.textContent = "请先上传一张图片";
    runBtn.disabled = false;
    return;
  }

  const imageFile = imageFileInput.files[0];

  const formData = new FormData();
  formData.append("image", imageFile);
  formData.append("config", txt("config"));
  formData.append("dataset_profile", txt("dataset_profile"));
  // Frontend already applies profile defaults into form fields.
  // Keep backend script-side auto-override disabled so manual edits are respected.
  formData.append("auto_apply_profile_defaults", "false");
  formData.append("stage1_checkpoint", txt("stage1_checkpoint"));
  formData.append("stage3_checkpoint", txt("stage3_checkpoint"));
  formData.append("gt_annotation_json", txt("gt_annotation_json"));
  formData.append("device", txt("device"));
  formData.append("max_new_tokens", String(num("max_new_tokens")));
  formData.append("det_threshold", String(num("det_threshold")));
  formData.append("min_face_size", String(num("min_face_size")));
  formData.append("mask_threshold_mode", txt("mask_threshold_mode"));
  formData.append("mask_threshold_quantile", String(num("mask_threshold_quantile")));
  formData.append("full_mask_threshold", String(num("full_mask_threshold")));
  formData.append("mask_gate_fake_prob_threshold", String(num("mask_gate_fake_prob_threshold")));
  formData.append("image_fake_prob_threshold", String(num("image_fake_prob_threshold")));
  formData.append("gate_mask_by_fake_prob", String(checked("gate_mask_by_fake_prob")));
  formData.append("compare_include_gt_mask", String(checked("compare_include_gt_mask")));

  try {
    const res = await fetch("/api/infer", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "推理失败");
    }

    const result = data.result || {};
    kpiLabel.textContent = result.image_pred_label || "-";
    kpiLabel.style.color = result.image_pred_label === "FAKE" ? "#dc2626" : "#059669";

    kpiScore.textContent = Number(result.image_fake_score || 0).toFixed(4);
    kpiFaces.textContent = String(result.num_faces ?? "-");
    kpiSeg.textContent = result.stage3_seg_hit ? "YES" : "NO";

    resetImages();
    setImageIfExists(imgVis, result.vis_path_clear_url || result.vis_path_url);
    setImageIfExists(imgStage3, result.stage3_full_mask_path_url);
    setImageIfExists(imgGt, result.gt_full_mask_path_url);
    setImageIfExists(imgCompare, result.compare_path_url);

    renderEvidence(result.evidence_lines || []);
    reasoning.textContent = result.stage3_reasoning_text || "(空)";
    renderFaces(result.faces || []);

    formMsg.textContent = `完成，run_id: ${data.run_id}`;
  } catch (e) {
    formMsg.textContent = `失败: ${e.message}`;
  } finally {
    runBtn.disabled = false;
  }
});

Promise.all([checkHealth(), loadServerOptions()]).catch((e) => {
  formMsg.textContent = `初始化失败: ${e.message}`;
});

maskThresholdModeSelect.addEventListener("change", syncMaskThresholdModeUi);
gtSelect.addEventListener("change", applyProfileDefaultsFromSelection);
profileSelect.addEventListener("change", applyProfileDefaultsFromSelection);
autoApplyProfileCheckbox.addEventListener("change", applyProfileDefaultsFromSelection);
syncMaskThresholdModeUi();
