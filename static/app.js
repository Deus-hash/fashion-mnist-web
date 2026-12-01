(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  let currentFile = null;
  let previewUrl = null;
  let requestId = 0;

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const invertSelect = document.getElementById("invert-select");
  const fitSelect = document.getElementById("fit-select");
  const errorBox = document.getElementById("error-box");

  const resultCard = document.getElementById("result-card");
  const predTitle = document.getElementById("pred-title");
  const predMeta = document.getElementById("pred-meta");
  const predPercent = document.getElementById("pred-percent");
  const origImg = document.getElementById("orig-img");
  const origInfo = document.getElementById("orig-info");
  const tensorImg = document.getElementById("tensor-img");
  const prepInfo = document.getElementById("prep-info");
  const probsList = document.getElementById("probs-list");

  function showError(text) {
    errorBox.textContent = text;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.hidden = true;
  }

  function renderResult(data, imageUrl) {
    const pred = data.predicted_class;
    predTitle.textContent = `${pred.ru} (${pred.en})`;
    predMeta.textContent = `Файл: ${data.filename} • Класс #${pred.id} • Время: ${data.inference_ms.toFixed(1)} мс`;
    predPercent.textContent = `${pred.percent.toFixed(1)}%`;

    origImg.src = imageUrl;
    origInfo.textContent = `${data.preprocessing.original_size[0]}×${data.preprocessing.original_size[1]} px`;

    tensorImg.src = data.preprocessing.preview_data_url;
    prepInfo.textContent = data.preprocessing.invert_applied ? "Инверсия применена" : "Без инверсии";

    probsList.replaceChildren();
    data.probabilities.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = `prob-row${idx === 0 ? " is-top" : ""}`;

      const name = document.createElement("div");
      name.className = "prob-name";
      name.textContent = `${item.ru} (${item.en})`;

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${item.percent}%`;
      track.appendChild(fill);

      const val = document.createElement("div");
      val.className = "prob-val";
      val.textContent = `${item.percent.toFixed(1)}%`;

      row.append(name, track, val);
      probsList.appendChild(row);
    });

    resultCard.hidden = false;
  }

  async function uploadAndPredict(file) {
    clearError();
    if (!file) return;
    if (file.size > MAX_BYTES) {
      showError("Файл превышает 10 МБ.");
      return;
    }

    currentFile = file;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    const seq = ++requestId;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("invert_mode", invertSelect.value);
    formData.append("fit_mode", fitSelect.value);

    try {
      const resp = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await resp.json();
      if (seq !== requestId) return;

      if (!resp.ok) {
        showError(data.detail || "Не удалось распознать изображение.");
        return;
      }
      renderResult(data, previewUrl);
    } catch {
      if (seq === requestId) showError("Ошибка подключения к серверу.");
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.[0]) uploadAndPredict(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadAndPredict(file);
  });

  document.addEventListener("paste", (e) => {
    for (const item of e.clipboardData?.items || []) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) uploadAndPredict(new File([blob], "clipboard.png", { type: blob.type }));
        break;
      }
    }
  });

  invertSelect.addEventListener("change", () => {
    if (currentFile) uploadAndPredict(currentFile);
  });

  fitSelect.addEventListener("change", () => {
    if (currentFile) uploadAndPredict(currentFile);
  });
})();
