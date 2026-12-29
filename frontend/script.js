const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const browseButton = document.getElementById("browseButton");
const analyzeButton = document.getElementById("analyzeButton");
const buttonText = document.getElementById("buttonText");
const modelSelect = document.getElementById("modelSelect");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewWrap = document.getElementById("previewWrap");
const imagePreview = document.getElementById("imagePreview");
const fileName = document.getElementById("fileName");
const errorMessage = document.getElementById("errorMessage");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const resultState = document.getElementById("resultState");

let selectedFile = null;
let previewUrl = null;

browseButton.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});
dropZone.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  fileInput.click();
});
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) setSelectedFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
  });
});
dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (file) setSelectedFile(file);
});

document.getElementById("removeButton").addEventListener("click", (event) => {
  event.stopPropagation();
  clearSelectedFile();
});
document.getElementById("resetButton").addEventListener("click", resetResult);
analyzeButton.addEventListener("click", analyzeImage);

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.classList.remove("hidden");
}
function clearError() {
  errorMessage.textContent = "";
  errorMessage.classList.add("hidden");
}
function setSelectedFile(file) {
  clearError();
  if (!file.type.startsWith("image/")) {
    showError("Please select a valid image file.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError("The image is larger than 10 MB. Please choose a smaller file.");
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  fileName.textContent = file.name;
  uploadPrompt.classList.add("hidden");
  previewWrap.classList.remove("hidden");
  analyzeButton.disabled = false;
  resetResult();
}
function clearSelectedFile() {
  selectedFile = null;
  fileInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  imagePreview.removeAttribute("src");
  previewWrap.classList.add("hidden");
  uploadPrompt.classList.remove("hidden");
  analyzeButton.disabled = true;
  resetResult();
  clearError();
}
function resetResult() {
  emptyState.classList.remove("hidden");
  loadingState.classList.add("hidden");
  resultState.classList.add("hidden");
  analyzeButton.disabled = !selectedFile;
  buttonText.textContent = "Analyze image";
  clearError();
}

async function analyzeImage() {
  if (!selectedFile) return;
  clearError();
  emptyState.classList.add("hidden");
  resultState.classList.add("hidden");
  loadingState.classList.remove("hidden");
  analyzeButton.disabled = true;
  buttonText.textContent = "Analyzing...";

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const model = modelSelect.value;
    const response = await fetch(`/predict?model_name=${encodeURIComponent(model)}`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "The server could not process this image.");
    }
    displayResult(data);
  } catch (error) {
    loadingState.classList.add("hidden");
    emptyState.classList.remove("hidden");
    showError(error.message || "Could not connect to the backend. Is the FastAPI server running?");
  } finally {
    analyzeButton.disabled = !selectedFile;
    buttonText.textContent = "Analyze image";
  }
}

function displayResult(data) {
  loadingState.classList.add("hidden");
  emptyState.classList.add("hidden");
  resultState.classList.remove("hidden");

  const isCrack = data.prediction === "Crack";
  document.getElementById("resultIcon").textContent = isCrack ? "!" : "✓";
  document.getElementById("resultIcon").classList.toggle("warning", isCrack);
  document.getElementById("predictionText").textContent =
    isCrack ? "Crack detected" : "No crack detected";
  document.getElementById("confidenceText").textContent = `${data.confidence}%`;
  document.getElementById("confidenceBar").style.width = `${data.confidence}%`;
  document.getElementById("noCrackProbability").textContent =
    `${data.probabilities["No Crack"]}%`;
  document.getElementById("crackProbability").textContent =
    `${data.probabilities["Crack"]}%`;
  document.getElementById("modelUsed").textContent =
    data.model === "custom_cnn" ? "Custom CNN" : "MobileNetV2";
}
